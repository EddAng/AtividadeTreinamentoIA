"""Testes automatizados para o Classificador de Qualidade de Maçãs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from src.app import AppConfig, AppleQualityApp, parse_args
from src.classifier import (
    AppleQualityClassifier,
    ClassScore,
    PredictionResult,
    PredictionSmoother,
    get_center_crop_box,
    load_labels,
    preprocess_frame,
)
from src.config import (
    COLOR_BAD,
    COLOR_GOOD,
    COLOR_UNCERTAIN,
    IMAGE_SIZE,
    LABELS_PATH,
    MODEL_PATH,
)
from src.ui import (
    format_classification_title,
    render_permission_screen,
    render_quality_panel,
    render_realtime_overlay,
    render_status_screen,
    resolve_label_color,
)


class LabelsAndPreprocessingTests(unittest.TestCase):
    """Valida leitura dinâmica de rótulos e pipeline de pré-processamento."""

    def test_load_labels_reads_project_labels_dynamically(self) -> None:
        labels = load_labels(LABELS_PATH)
        self.assertEqual(labels, ["Boa", "Ruim"])

    def test_load_labels_sorts_by_numeric_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_file = Path(tmpdir) / "labels.txt"
            labels_file.write_text("1 Ruim\n\n0 Boa\n", encoding="utf-8")
            self.assertEqual(load_labels(labels_file), ["Boa", "Ruim"])

    def test_load_labels_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_labels(Path("/caminho/inexistente/labels.txt"))

    def test_center_crop_box_landscape_and_portrait(self) -> None:
        self.assertEqual(get_center_crop_box(640, 480), (80, 0, 560, 480))
        self.assertEqual(get_center_crop_box(480, 640), (0, 80, 480, 560))

    def test_preprocess_frame_bgr_to_rgb_crop_resize_and_normalize(self) -> None:
        # Frame BGR 480x640: centro preenchido com azul puro em BGR = (255, 0, 0)
        # Após BGR->RGB deve virar (0, 0, 255) -> normalizado (-1.0, -1.0, +1.0)
        frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        frame_bgr[:, 80:560] = (255, 0, 0)  # B=255, G=0, R=0 no recorte central
        frame_bgr[:, :80] = (0, 255, 0)     # Bordas laterais devem ser recortadas
        frame_bgr[:, 560:] = (0, 0, 255)

        tensor = preprocess_frame(frame_bgr, target_size=IMAGE_SIZE)

        self.assertEqual(tensor.shape, (1, 224, 224, 3))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertAlmostEqual(float(tensor[0, 112, 112, 0]), -1.0, places=3)  # R
        self.assertAlmostEqual(float(tensor[0, 112, 112, 1]), -1.0, places=3)  # G
        self.assertAlmostEqual(float(tensor[0, 112, 112, 2]), 1.0, places=3)   # B
        self.assertGreaterEqual(float(tensor.min()), -1.0)
        self.assertLessEqual(float(tensor.max()), 1.0)


class SmoothingAndClassifierTests(unittest.TestCase):
    """Valida suavização por média móvel e inferência com modelo real."""

    def test_prediction_smoother_moving_average(self) -> None:
        smoother = PredictionSmoother(window_size=3)
        r1 = smoother.update(np.array([1.0, 0.0], dtype=np.float32))
        r2 = smoother.update(np.array([0.4, 0.6], dtype=np.float32))
        r3 = smoother.update(np.array([0.4, 0.6], dtype=np.float32))
        r4 = smoother.update(np.array([0.1, 0.9], dtype=np.float32))

        np.testing.assert_allclose(r1, [1.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(r2, [0.7, 0.3], atol=1e-5)
        np.testing.assert_allclose(r3, [0.6, 0.4], atol=1e-5)
        np.testing.assert_allclose(r4, [0.3, 0.7], atol=1e-5)

    def test_classifier_uses_direct_call_and_confidence_threshold(self) -> None:
        fake_model = MagicMock()
        fake_model.return_value = np.array([[0.52, 0.48]], dtype=np.float32)

        classifier = AppleQualityClassifier(
            model=fake_model,
            labels=("Boa", "Ruim"),
            smoothing_window=2,
            confidence_threshold=0.55,
        )
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        result = classifier.predict_frame(frame)
        fake_model.assert_called_once()
        _, kwargs = fake_model.call_args
        self.assertEqual(kwargs, {"training": False})
        self.assertEqual(result.label, "Boa")
        self.assertFalse(result.is_confident)

        fake_model.return_value = np.array([[0.96, 0.04]], dtype=np.float32)
        result_2 = classifier.predict_frame(frame)
        self.assertTrue(result_2.is_confident)
        self.assertAlmostEqual(result_2.confidence, 0.74, places=3)

    def test_real_keras_model_loads_and_predicts(self) -> None:
        classifier = AppleQualityClassifier(
            model_path=MODEL_PATH,
            labels_path=LABELS_PATH,
            smoothing_window=6,
            confidence_threshold=0.55,
        )
        self.assertEqual(classifier.labels, ("Boa", "Ruim"))

        synthetic_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        result = classifier.predict_frame(synthetic_frame)

        self.assertIn(result.label, classifier.labels)
        self.assertEqual(len(result.scores), 2)
        total_prob = sum(score.probability for score in result.scores)
        self.assertAlmostEqual(total_prob, 1.0, places=3)
        self.assertGreaterEqual(result.confidence, 0.0)
        self.assertLessEqual(result.confidence, 1.0)


class UITests(unittest.TestCase):
    """Valida renderização da tela de permissão e do painel lateral inferior."""

    def test_color_and_title_formatting(self) -> None:
        self.assertEqual(resolve_label_color("Boa", True), COLOR_GOOD)
        self.assertEqual(resolve_label_color("Ruim", True), COLOR_BAD)
        self.assertEqual(resolve_label_color("Boa", False), COLOR_UNCERTAIN)
        self.assertEqual(format_classification_title("Boa", True), "Maçã Boa")
        self.assertEqual(format_classification_title("Ruim", True), "Maçã Ruim")
        self.assertEqual(
            format_classification_title("Boa", False),
            "Aguardando maçã / Incerto",
        )

    def test_permission_screen_and_button_hitboxes(self) -> None:
        image, layout = render_permission_screen(hovered_button="allow")
        self.assertEqual(image.shape, (470, 760, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertTrue(
            layout.allow_button.contains(
                (layout.allow_button.x1 + layout.allow_button.x2) // 2,
                (layout.allow_button.y1 + layout.allow_button.y2) // 2,
            )
        )
        self.assertFalse(
            layout.allow_button.contains(
                layout.deny_button.x1 + 5,
                layout.deny_button.y1 + 5,
            )
        )

    def test_status_screen_renders(self) -> None:
        image = render_status_screen("Carregando...", "Aguarde")
        self.assertEqual(image.shape, (470, 760, 3))

    def test_quality_panel_and_realtime_overlay(self) -> None:
        prediction = PredictionResult(
            label="Boa",
            confidence=0.942,
            is_confident=True,
            scores=(
                ClassScore(label="Boa", probability=0.942),
                ClassScore(label="Ruim", probability=0.058),
            ),
            raw_scores=(
                ClassScore(label="Boa", probability=0.95),
                ClassScore(label="Ruim", probability=0.05),
            ),
        )
        panel = render_quality_panel(prediction, panel_width=280)
        self.assertEqual(panel.mode, "RGBA")
        self.assertEqual(panel.size[0], 280)

        for width, height in ((640, 480), (1280, 720)):
            frame = np.full((height, width, 3), 40, dtype=np.uint8)
            original_copy = frame.copy()
            crop_box = get_center_crop_box(width, height)
            rendered = render_realtime_overlay(frame, prediction, crop_box)

            self.assertEqual(rendered.shape, frame.shape)
            self.assertEqual(rendered.dtype, np.uint8)
            np.testing.assert_array_equal(frame, original_copy)
            # Garante que o canto inferior direito recebeu o painel renderizado
            bottom_right_diff = np.abs(
                rendered[height - 120 : height - 20, width - 220 : width - 20].astype(int)
                - frame[height - 120 : height - 20, width - 220 : width - 20].astype(int)
            ).mean()
            self.assertGreater(bottom_right_diff, 1.0)


class AppFlowTests(unittest.TestCase):
    """Valida o fluxo obrigatório de permissão, abertura e encerramento seguro."""

    def test_parse_args_defaults_and_custom(self) -> None:
        cfg = parse_args(["--camera", "2", "--smoothing", "10", "--threshold", "0.7"])
        self.assertEqual(cfg.camera_index, 2)
        self.assertEqual(cfg.smoothing_window, 10)
        self.assertAlmostEqual(cfg.confidence_threshold, 0.7)

    def test_refusing_permission_does_not_open_camera_or_load_model(self) -> None:
        capture_factory = MagicMock()
        classifier_factory = MagicMock()

        app = AppleQualityApp(
            config=AppConfig(),
            permission_prompt=lambda _title: False,
            capture_factory=capture_factory,
            classifier_factory=classifier_factory,
        )
        with patch("src.app.cv2.destroyAllWindows") as mock_destroy:
            exit_code = app.run()

        self.assertEqual(exit_code, 0)
        capture_factory.assert_not_called()
        classifier_factory.assert_not_called()
        mock_destroy.assert_called_once()

    def test_allowing_permission_runs_loop_and_releases_camera(self) -> None:
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        fake_cap = MagicMock()
        fake_cap.isOpened.return_value = True
        fake_cap.read.return_value = (True, fake_frame)

        fake_classifier = MagicMock()
        fake_classifier.predict_frame.return_value = PredictionResult(
            label="Ruim",
            confidence=0.88,
            is_confident=True,
            scores=(
                ClassScore(label="Boa", probability=0.12),
                ClassScore(label="Ruim", probability=0.88),
            ),
            raw_scores=(
                ClassScore(label="Boa", probability=0.12),
                ClassScore(label="Ruim", probability=0.88),
            ),
        )

        app = AppleQualityApp(
            config=AppConfig(camera_index=1),
            permission_prompt=lambda _title: True,
            capture_factory=lambda idx: fake_cap if idx == 1 else MagicMock(),
            classifier_factory=lambda **_kwargs: fake_classifier,
        )

        with (
            patch("src.app.cv2.setMouseCallback"),
            patch("src.app.cv2.imshow"),
            patch("src.app.cv2.waitKey", side_effect=[1, 1, ord("q")]),
            patch("src.app.cv2.getWindowProperty", return_value=1.0),
            patch("src.app.cv2.destroyAllWindows") as mock_destroy,
        ):
            exit_code = app.run()

        self.assertEqual(exit_code, 0)
        fake_classifier.predict_frame.assert_called()
        fake_cap.release.assert_called_once()
        mock_destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
