"""Testes de contrato HTTP para os endpoints da API If fruta boa."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import (
    MAX_UPLOAD_SIZE_BYTES,
    get_labels_path,
    get_model_path,
    get_tomate_model_path,
)
from app.fruits import FruitConfig, build_fruit_registry
from app.services.classifier import ClassifierManager, FruitQualityClassifier
from main import create_app


class StaticFakeModel:
    """Modelo falso determinístico para testes de API."""

    def __init__(self, probs: list[float]) -> None:
        self._probs = np.asarray([probs], dtype=np.float32)

    def set_probs(self, probs: list[float]) -> None:
        self._probs = np.asarray([probs], dtype=np.float32)

    def __call__(self, tensor: np.ndarray, training: bool = False) -> np.ndarray:
        assert tensor.shape == (1, 224, 224, 3)
        assert training is False
        return self._probs


def _make_jpeg_bytes(color: tuple[int, int, int] = (120, 180, 90)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (180, 120), color).save(buffer, format="JPEG")
    return buffer.getvalue()


def _build_test_client(
    probs: list[float] | None = None,
    loaded: bool = True,
) -> tuple[TestClient, StaticFakeModel | None]:
    registry = {
        "maca": FruitConfig(
            id="maca",
            name="Maçã",
            icon="apple",
            enabled=True,
            model_path=Path("/tmp/fake_model.h5"),
            labels_path=Path("/tmp/fake_labels.txt"),
        ),
        "banana": FruitConfig(
            id="banana",
            name="Banana",
            icon="banana",
            enabled=False,
            model_path=Path("/tmp/fake_model.h5"),
            labels_path=Path("/tmp/fake_labels.txt"),
        ),
    }

    manager = ClassifierManager()
    fake_model: StaticFakeModel | None = None
    if loaded:
        fake_model = StaticFakeModel(probs or [0.92, 0.08])
        classifier = FruitQualityClassifier(
            model=fake_model,
            labels=["Boa", "Ruim"],
            smoothing_window=5,
            confidence_threshold=0.55,
        )
        manager.register_classifier("maca", classifier)

    app = create_app(
        classifier_manager=manager,
        fruit_registry=registry,
        load_models_on_startup=False,
    )
    return TestClient(app), fake_model


def test_health_endpoint_ok_and_degraded() -> None:
    client_ok, _ = _build_test_client(loaded=True)
    resp_ok = client_ok.get("/api/health")
    assert resp_ok.status_code == 200
    assert resp_ok.json() == {
        "status": "ok",
        "model_loaded": True,
        "labels_count": 2,
    }

    client_degraded, _ = _build_test_client(loaded=False)
    resp_deg = client_degraded.get("/api/health")
    assert resp_deg.status_code == 200
    assert resp_deg.json() == {
        "status": "degraded",
        "model_loaded": False,
        "labels_count": 0,
    }


def test_missing_artifacts_at_startup_degrade_gracefully(tmp_path: Path) -> None:
    registry = {
        "maca": FruitConfig(
            id="maca",
            name="Maçã",
            icon="apple",
            enabled=True,
            model_path=tmp_path / "missing_model.h5",
            labels_path=tmp_path / "missing_labels.txt",
        )
    }
    app = create_app(fruit_registry=registry, load_models_on_startup=True)
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "degraded",
            "model_loaded": False,
            "labels_count": 0,
        }

        predict = client.post(
            "/api/predict",
            data={"fruit": "maca"},
            files={"file": ("maca.jpg", _make_jpeg_bytes(), "image/jpeg")},
        )
        assert predict.status_code == 503


def test_fruits_endpoint_returns_registry() -> None:
    client, _ = _build_test_client()
    response = client.get("/api/fruits")
    assert response.status_code == 200
    data = response.json()
    assert data["fruits"][0] == {
        "id": "maca",
        "name": "Maçã",
        "icon": "apple",
        "enabled": True,
    }


def test_predict_good_bad_and_uncertain_statuses() -> None:
    client, fake_model = _build_test_client(probs=[0.92, 0.08])
    assert fake_model is not None

    resp_good = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert resp_good.status_code == 200
    body_good = resp_good.json()
    assert body_good["fruit"] == "maca"
    assert body_good["label"] == "Boa"
    assert body_good["status"] == "good"
    assert body_good["is_confident"] is True
    assert body_good["confidence"] == pytest.approx(0.92, abs=1e-4)
    assert len(body_good["scores"]) == 2

    # Reinicia antes de testar estado incerto
    assert client.post("/api/predict/reset").json() == {"status": "reset"}

    fake_model.set_probs([0.52, 0.48])
    resp_uncertain = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert resp_uncertain.status_code == 200
    body_uncertain = resp_uncertain.json()
    assert body_uncertain["status"] == "uncertain"
    assert body_uncertain["is_confident"] is False

    # Reinicia via query param e testa Fruta Ruim
    assert client.post("/api/predict/reset?fruit=maca").json() == {"status": "reset"}

    fake_model.set_probs([0.10, 0.90])
    resp_bad = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("frame.jpg", _make_jpeg_bytes(), "image/jpeg")},
    )
    assert resp_bad.status_code == 200
    body_bad = resp_bad.json()
    assert body_bad["label"] == "Ruim"
    assert body_bad["status"] == "bad"
    assert body_bad["is_confident"] is True


def test_predict_validation_errors() -> None:
    client, _ = _build_test_client()
    valid_jpeg = _make_jpeg_bytes()

    # Campos ausentes -> 422
    assert client.post("/api/predict", data={"fruit": "maca"}).status_code == 422
    assert (
        client.post(
            "/api/predict",
            files={"file": ("frame.jpg", valid_jpeg, "image/jpeg")},
        ).status_code
        == 422
    )

    # Fruta desconhecida ou desabilitada -> 400
    resp_unknown = client.post(
        "/api/predict",
        data={"fruit": "abacaxi"},
        files={"file": ("frame.jpg", valid_jpeg, "image/jpeg")},
    )
    assert resp_unknown.status_code == 400

    resp_disabled = client.post(
        "/api/predict",
        data={"fruit": "banana"},
        files={"file": ("frame.jpg", valid_jpeg, "image/jpeg")},
    )
    assert resp_disabled.status_code == 400

    # MIME inválido -> 400
    resp_mime = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("doc.txt", b"texto", "text/plain")},
    )
    assert resp_mime.status_code == 400

    # Arquivo vazio -> 400
    resp_empty = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("empty.jpg", b"", "image/jpeg")},
    )
    assert resp_empty.status_code == 400

    # Arquivo acima de 5 MB -> 400
    oversized = b"0" * (MAX_UPLOAD_SIZE_BYTES + 1)
    resp_large = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("big.jpg", oversized, "image/jpeg")},
    )
    assert resp_large.status_code == 400

    # Imagem corrompida -> 400
    resp_corrupt = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("corrupt.jpg", b"not-an-image", "image/jpeg")},
    )
    assert resp_corrupt.status_code == 400


def test_reset_accepts_form_field_and_cors_headers() -> None:
    client, _ = _build_test_client()

    resp_reset = client.post("/api/predict/reset", data={"fruit": "maca"})
    assert resp_reset.status_code == 200
    assert resp_reset.json() == {"status": "reset"}

    resp_cors = client.options(
        "/api/predict",
        headers={
            "Origin": "http://localhost:8080",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert resp_cors.status_code == 200
    assert resp_cors.headers.get("access-control-allow-origin") == "http://localhost:8080"


def test_maca_and_tomate_routing_isolated_smoothing_and_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TOMATE_MODEL_PATH", "/tmp/env_tomate.h5")
    assert get_tomate_model_path() == Path("/tmp/env_tomate.h5")

    registry = build_fruit_registry(
        model_path=Path("/tmp/fake_maca.h5"),
        labels_path=Path("/tmp/fake_labels.txt"),
        tomate_model_path=Path("/tmp/fake_tomate.h5"),
    )
    assert registry["tomate"].model_path == Path("/tmp/fake_tomate.h5")
    assert registry["tomate"].labels_path == Path("/tmp/fake_labels.txt")

    fake_maca = StaticFakeModel([0.90, 0.10])
    fake_tomate = StaticFakeModel([0.10, 0.90])

    manager = ClassifierManager()
    manager.register_classifier(
        "maca",
        FruitQualityClassifier(
            model=fake_maca,
            labels=["Boa", "Ruim"],
            smoothing_window=5,
            confidence_threshold=0.55,
        ),
    )
    manager.register_classifier(
        "tomate",
        FruitQualityClassifier(
            model=fake_tomate,
            labels=["Boa", "Ruim"],
            smoothing_window=5,
            confidence_threshold=0.55,
        ),
    )

    app = create_app(
        classifier_manager=manager,
        fruit_registry=registry,
        load_models_on_startup=False,
    )
    client = TestClient(app)
    sample_jpeg = _make_jpeg_bytes()

    # GET /api/fruits deve retornar maca seguida de tomate
    fruits_resp = client.get("/api/fruits")
    assert fruits_resp.status_code == 200
    assert fruits_resp.json()["fruits"] == [
        {
            "id": "maca",
            "name": "Maçã",
            "icon": "apple",
            "enabled": True,
        },
        {
            "id": "tomate",
            "name": "Tomate",
            "icon": "tomato",
            "enabled": True,
        },
        {
            "id": "banana",
            "name": "Banana",
            "icon": "banana",
            "enabled": True,
        },
        {
            "id": "laranja",
            "name": "Laranja",
            "icon": "orange",
            "enabled": True,
        },
    ]

    # Roteamento independente para maçã e tomate
    maca_resp_1 = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("maca.jpg", sample_jpeg, "image/jpeg")},
    )
    assert maca_resp_1.status_code == 200
    maca_body_1 = maca_resp_1.json()
    assert maca_body_1["fruit"] == "maca"
    assert maca_body_1["label"] == "Boa"
    assert maca_body_1["status"] == "good"
    assert maca_body_1["confidence"] == pytest.approx(0.90, abs=1e-4)

    tomate_resp_1 = client.post(
        "/api/predict",
        data={"fruit": "tomate"},
        files={"file": ("tomate.jpg", sample_jpeg, "image/jpeg")},
    )
    assert tomate_resp_1.status_code == 200
    tomate_body_1 = tomate_resp_1.json()
    assert tomate_body_1["fruit"] == "tomate"
    assert tomate_body_1["label"] == "Ruim"
    assert tomate_body_1["status"] == "bad"
    assert tomate_body_1["confidence"] == pytest.approx(0.90, abs=1e-4)

    # Acumula uma segunda leitura "Boa" na maçã
    maca_resp_2 = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("maca2.jpg", sample_jpeg, "image/jpeg")},
    )
    assert maca_resp_2.status_code == 200

    # Altera as saídas dos modelos e reseta apenas o tomate
    fake_maca.set_probs([0.20, 0.80])
    fake_tomate.set_probs([0.85, 0.15])

    reset_resp = client.post("/api/predict/reset?fruit=tomate")
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"status": "reset"}

    # Tomate foi resetado: nova leitura [0.85, 0.15] vale imediatamente
    tomate_resp_2 = client.post(
        "/api/predict",
        data={"fruit": "tomate"},
        files={"file": ("tomate2.jpg", sample_jpeg, "image/jpeg")},
    )
    assert tomate_resp_2.status_code == 200
    tomate_body_2 = tomate_resp_2.json()
    assert tomate_body_2["fruit"] == "tomate"
    assert tomate_body_2["label"] == "Boa"
    assert tomate_body_2["status"] == "good"
    assert tomate_body_2["confidence"] == pytest.approx(0.85, abs=1e-4)

    # Maçã preservou o histórico: média de [0.90, 0.90, 0.20] = 0.6667 ("Boa")
    maca_resp_3 = client.post(
        "/api/predict",
        data={"fruit": "maca"},
        files={"file": ("maca3.jpg", sample_jpeg, "image/jpeg")},
    )
    assert maca_resp_3.status_code == 200
    maca_body_3 = maca_resp_3.json()
    assert maca_body_3["fruit"] == "maca"
    assert maca_body_3["label"] == "Boa"
    assert maca_body_3["status"] == "good"
    assert maca_body_3["confidence"] == pytest.approx((0.90 + 0.90 + 0.20) / 3.0, abs=1e-4)


def test_real_app_integration_if_artifacts_exist() -> None:
    if not get_model_path().is_file() or not get_labels_path().is_file():
        pytest.skip("Artefatos reais não disponíveis para teste de integração.")

    tomate_model_available = get_tomate_model_path().is_file()

    app = create_app()
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        health_data = health.json()
        if tomate_model_available:
            assert health_data["status"] == "ok"
            assert health_data["model_loaded"] is True
        else:
            assert health_data["status"] == "degraded"
            assert health_data["model_loaded"] is False
        assert health_data["labels_count"] >= 2

        fruits = client.get("/api/fruits")
        assert fruits.status_code == 200
        fruits_list = fruits.json()["fruits"]
        assert any(item["id"] == "maca" and item["enabled"] for item in fruits_list)
        assert any(item["id"] == "tomate" and item["enabled"] for item in fruits_list)

        predict = client.post(
            "/api/predict",
            data={"fruit": "maca"},
            files={"file": ("maca.jpg", _make_jpeg_bytes((180, 40, 40)), "image/jpeg")},
        )
        assert predict.status_code == 200
        payload = predict.json()
        assert payload["fruit"] == "maca"
        assert payload["status"] in ("good", "bad", "uncertain")
        assert 0.0 <= payload["confidence"] <= 1.0

        if tomate_model_available:
            predict_tomate = client.post(
                "/api/predict",
                data={"fruit": "tomate"},
                files={
                    "file": (
                        "tomate.jpg",
                        _make_jpeg_bytes((195, 45, 35)),
                        "image/jpeg",
                    )
                },
            )
            assert predict_tomate.status_code == 200
            tomate_payload = predict_tomate.json()
            assert tomate_payload["fruit"] == "tomate"
            assert tomate_payload["status"] in ("good", "bad", "uncertain")
            assert 0.0 <= tomate_payload["confidence"] <= 1.0

        reset = client.post("/api/predict/reset")
        assert reset.status_code == 200
        assert reset.json() == {"status": "reset"}
