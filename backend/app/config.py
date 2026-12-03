"""Configurações centrais e resolução de caminhos do back-end If fruta boa."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent


def _resolve_default_artifact(filename: str) -> Path:
    """Resolve o caminho padrão de um artefato na raiz do app ou do repositório."""
    app_candidate = BASE_DIR / filename
    if app_candidate.exists():
        return app_candidate

    repo_candidate = BASE_DIR.parent / filename
    if repo_candidate.exists():
        return repo_candidate

    return app_candidate


def get_model_path() -> Path:
    """Retorna o caminho do modelo Keras, respeitando a variável MODEL_PATH."""
    env_value = os.environ.get("MODEL_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("maca.h5")


def get_tomate_model_path() -> Path:
    """Retorna o caminho do modelo de tomate, respeitando TOMATE_MODEL_PATH."""
    env_value = os.environ.get("TOMATE_MODEL_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("tomate.h5")


def get_banana_model_path() -> Path:
    """Retorna o caminho do modelo de banana, respeitando BANANA_MODEL_PATH."""
    env_value = os.environ.get("BANANA_MODEL_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("banana.h5")


def get_laranja_model_path() -> Path:
    """Retorna o caminho do modelo de laranja, respeitando LARANJA_MODEL_PATH."""
    env_value = os.environ.get("LARANJA_MODEL_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("laranja.h5")


def get_banana_labels_path() -> Path:
    """Retorna os rótulos da banana, respeitando BANANA_LABELS_PATH."""
    env_value = os.environ.get("BANANA_LABELS_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("labels_banana.txt")


def get_laranja_labels_path() -> Path:
    """Retorna os rótulos da laranja, respeitando LARANJA_LABELS_PATH."""
    env_value = os.environ.get("LARANJA_LABELS_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("labels_laranja.txt")


def get_labels_path() -> Path:
    """Retorna o caminho do arquivo de rótulos, respeitando LABELS_PATH."""
    env_value = os.environ.get("LABELS_PATH", "").strip()
    if env_value:
        return Path(env_value)
    return _resolve_default_artifact("labels.txt")


MODEL_PATH: Path = get_model_path()
TOMATE_MODEL_PATH: Path = get_tomate_model_path()
LABELS_PATH: Path = get_labels_path()

IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_SMOOTHING_WINDOW: int = 5
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.55
MAX_UPLOAD_SIZE_BYTES: int = 5 * 1024 * 1024
ALLOWED_MIME_TYPES: frozenset[str] = frozenset(
    {
        "image/jpeg",
        "image/png",
        "image/webp",
    }
)

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:8080",
    "http://127.0.0.1:8080",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def get_cors_origins() -> list[str]:
    """Retorna a lista de origens permitidas no CORS (sobrescrita via CORS_ORIGINS)."""
    env_value = os.environ.get("CORS_ORIGINS", "").strip()
    if not env_value:
        return list(DEFAULT_CORS_ORIGINS)
    origins = [origin.strip() for origin in env_value.split(",") if origin.strip()]
    return origins or list(DEFAULT_CORS_ORIGINS)
