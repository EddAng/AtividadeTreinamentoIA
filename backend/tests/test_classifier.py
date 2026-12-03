"""Testes unitários e de integração para pré-processamento, rótulos e inferência."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from app.config import get_labels_path, get_model_path, get_tomate_model_path
from app.services.classifier import (
    FruitQualityClassifier,
    PredictionSmoother,
    get_center_crop_box,
    load_labels,
    map_prediction_status,
    preprocess_image_bytes,
    preprocess_pil_image,
)


class FakeSequenceModel:
    """Modelo falso que retorna probabilidades predefinidas em sequência."""

    def __init__(self, outputs: list[list[float]]) -> None:
        self._outputs = [np.asarray([item], dtype=np.float32) for item in outputs]
        self._index = 0
        self.calls: list[tuple[tuple[int, ...], bool]] = []

    def __call__(self, tensor: np.ndarray, training: bool = False) -> np.ndarray:
        self.calls.append((tuple(tensor.shape), training))
        output = self._outputs[min(self._index, len(self._outputs) - 1)]
        self._index += 1
        return output


def _encode_image(image: Image.Image, fmt: str = "JPEG") -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return buffer.getvalue()


def test_load_labels_indexed_and_sorted(tmp_path: Path) -> None:
    labels_file = tmp_path / "labels.txt"
    labels_file.write_text("1 Ruim\n0 Boa\n\n", encoding="utf-8")

    assert load_labels(labels_file) == ["Boa", "Ruim"]


def test_load_labels_plain_lines(tmp_path: Path) -> None:
    labels_file = tmp_path / "labels.txt"
    labels_file.write_text("Boa\nRuim\n", encoding="utf-8")

    assert load_labels(labels_file) == ["Boa", "Ruim"]


def test_load_labels_missing_or_empty(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_labels(tmp_path / "inexistente.txt")

    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_labels(empty_file)


def test_get_center_crop_box_dimensions() -> None:
    assert get_center_crop_box(400, 200) == (100, 0, 300, 200)
    assert get_center_crop_box(200, 400) == (0, 100, 200, 300)
    assert get_center_crop_box(224, 224) == (0, 0, 224, 224)

    with pytest.raises(ValueError):
        get_center_crop_box(0, 224)


def test_preprocess_center_crop_rgb_and_normalization() -> None:
    # Imagem 400x200 em RGBA: bordas pretas, quadrado central 200x200 branco.
    img = Image.new("RGBA", (400, 200), (0, 0, 0, 255))
    center_white = Image.new("RGBA", (200, 200), (255, 255, 255, 255))
    img.paste(center_white, (100, 0))

    tensor = preprocess_pil_image(img)
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert np.allclose(tensor, 1.0, atol=1e-5)

    # Imagem preta via bytes PNG deve mapear para -1.0.
    black_bytes = _encode_image(Image.new("L", (120, 200), 0), fmt="PNG")
    black_tensor = preprocess_image_bytes(black_bytes)
    assert black_tensor.shape == (1, 224, 224, 3)
    assert black_tensor.dtype == np.float32
    assert np.allclose(black_tensor, -1.0, atol=1e-5)


def test_preprocess_corrupt_bytes_raises() -> None:
    with pytest.raises(ValueError):
        preprocess_image_bytes(b"nao-eh-uma-imagem-valida")


def test_prediction_smoother_window_reset_and_thread_safety() -> None:
    with pytest.raises(ValueError):
        PredictionSmoother(window_size=0)

    smoother = PredictionSmoother(window_size=3)
    p1 = smoother.update(np.array([1.0, 0.0], dtype=np.float32))
    assert np.allclose(p1, [1.0, 0.0])

    p2 = smoother.update(np.array([0.0, 1.0], dtype=np.float32))
    assert np.allclose(p2, [0.5, 0.5])

    smoother.update(np.array([0.0, 1.0], dtype=np.float32))
    p4 = smoother.update(np.array([0.0, 1.0], dtype=np.float32))
    # Últimas 3 leituras são [0, 1] -> média [0, 1]
    assert np.allclose(p4, [0.0, 1.0])

    smoother.reset()
    p_after_reset = smoother.update(np.array([0.8, 0.2], dtype=np.float32))
    assert np.allclose(p_after_reset, [0.8, 0.2])

    # Acesso concorrente
    errors: list[Exception] = []

    def worker() -> None:
        try:
            for _ in range(30):
                smoother.update(np.array([0.7, 0.3], dtype=np.float32))
        except Exception as exc:  # pragma: no cover - apenas falha inesperada
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors


def test_map_prediction_status() -> None:
    assert map_prediction_status("Boa", is_confident=True) == "good"
    assert map_prediction_status("Ruim", is_confident=True) == "bad"
    assert map_prediction_status("Boa", is_confident=False) == "uncertain"
    assert map_prediction_status("Desconhecida", is_confident=True) == "uncertain"


def test_classifier_direct_inference_smoothing_and_reset() -> None:
    fake_model = FakeSequenceModel(
        outputs=[
            [0.90, 0.10],
            [0.90, 0.10],
            [0.20, 0.80],
            [0.20, 0.80],
        ]
    )
    classifier = FruitQualityClassifier(
        model=fake_model,
        labels=["Boa", "Ruim"],
        smoothing_window=5,
        confidence_threshold=0.55,
    )

    sample_bytes = _encode_image(Image.new("RGB", (240, 240), (140, 180, 90)))

    r1 = classifier.predict_bytes(sample_bytes)
    assert r1.label == "Boa"
    assert r1.status == "good"
    assert r1.is_confident is True
    assert fake_model.calls[0] == ((1, 224, 224, 3), False)

    # Após 2x [0.9, 0.1] e 1x [0.2, 0.8], média = [0.6667, 0.3333]
    classifier.predict_bytes(sample_bytes)
    r3 = classifier.predict_bytes(sample_bytes)
    assert r3.label == "Boa"
    assert r3.status == "good"

    # Reiniciando suavização, próxima leitura [0.2, 0.8] vale imediatamente
    classifier.reset_smoothing()
    r4 = classifier.predict_bytes(sample_bytes)
    assert r4.label == "Ruim"
    assert r4.status == "bad"
    assert r4.confidence == pytest.approx(0.8, abs=1e-4)


def test_real_teachable_machine_model_if_present() -> None:
    model_path = get_model_path()
    labels_path = get_labels_path()
    if not model_path.is_file() or not labels_path.is_file():
        pytest.skip("Artefatos maca.h5 / labels.txt não presentes no ambiente.")

    labels = load_labels(labels_path)
    assert len(labels) >= 2

    classifier = FruitQualityClassifier(
        model_path=model_path,
        labels_path=labels_path,
    )
    image = Image.new("RGB", (300, 240), (160, 45, 45))
    result = classifier.predict_image(image)

    assert result.label in classifier.labels
    assert result.status in ("good", "bad", "uncertain")
    assert 0.0 <= result.confidence <= 1.0
    total_prob = sum(score.probability for score in result.scores)
    assert total_prob == pytest.approx(1.0, abs=1e-3)


def test_real_tomate_model_if_present() -> None:
    model_path = get_tomate_model_path()
    labels_path = get_labels_path()
    if not model_path.is_file() or not labels_path.is_file():
        pytest.skip("Artefatos tomate.h5 / labels.txt não presentes no ambiente.")

    labels = load_labels(labels_path)
    assert len(labels) >= 2

    classifier = FruitQualityClassifier(
        model_path=model_path,
        labels_path=labels_path,
    )
    image = Image.new("RGB", (300, 240), (195, 45, 35))
    result = classifier.predict_image(image)

    assert result.label in classifier.labels
    assert result.status in ("good", "bad", "uncertain")
    assert 0.0 <= result.confidence <= 1.0
    total_prob = sum(score.probability for score in result.scores)
    assert total_prob == pytest.approx(1.0, abs=1e-3)
