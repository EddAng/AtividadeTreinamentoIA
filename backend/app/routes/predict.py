"""Endpoints REST para saúde, listagem de frutas e predição de qualidade."""

from __future__ import annotations

from collections.abc import Mapping

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status

from app.config import ALLOWED_MIME_TYPES, MAX_UPLOAD_SIZE_BYTES
from app.fruits import FruitConfig, build_fruit_registry, get_enabled_fruit, list_fruits
from app.schemas import (
    FruitItem,
    FruitsResponse,
    HealthResponse,
    PredictResponse,
    ResetResponse,
    ScoreItem,
)
from app.services.classifier import ClassifierManager, preprocess_image_bytes

router = APIRouter(prefix="/api", tags=["qualidade"])


def _get_registry(request: Request) -> Mapping[str, FruitConfig]:
    """Obtém o registro de frutas configurado no estado da aplicação."""
    registry = getattr(request.app.state, "fruit_registry", None)
    if registry is None:
        registry = build_fruit_registry()
        request.app.state.fruit_registry = registry
    return registry


def _get_manager(request: Request) -> ClassifierManager:
    """Obtém o gerenciador de classificadores no estado da aplicação."""
    manager = getattr(request.app.state, "classifier_manager", None)
    if manager is None:
        manager = ClassifierManager()
        request.app.state.classifier_manager = manager
    return manager


def _normalize_content_type(content_type: str | None) -> str:
    """Extrai o tipo MIME base sem parâmetros adicionais (ex.: charset)."""
    if not content_type:
        return ""
    return content_type.split(";", maxsplit=1)[0].strip().lower()


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """Verifica a saúde do serviço e o carregamento do modelo e rótulos."""
    registry = _get_registry(request)
    manager = _get_manager(request)
    model_loaded, labels_count = manager.health_summary(registry)
    return HealthResponse(
        status="ok" if model_loaded else "degraded",
        model_loaded=model_loaded,
        labels_count=labels_count,
    )


@router.get("/fruits", response_model=FruitsResponse)
async def get_fruits(request: Request) -> FruitsResponse:
    """Lista todas as frutas registradas para exibição no painel lateral."""
    registry = _get_registry(request)
    items = [
        FruitItem(
            id=fruit.id,
            name=fruit.name,
            icon=fruit.icon,
            enabled=fruit.enabled,
        )
        for fruit in list_fruits(registry)
    ]
    return FruitsResponse(fruits=items)


@router.post("/predict", response_model=PredictResponse)
async def predict_fruit_quality(
    request: Request,
    fruit: str = Form(...),
    file: UploadFile = File(...),
) -> PredictResponse:
    """Valida a qualidade da fruta selecionada a partir da imagem enviada."""
    registry = _get_registry(request)
    manager = _get_manager(request)

    try:
        fruit_config = get_enabled_fruit(fruit, registry=registry)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    mime_type = _normalize_content_type(file.content_type)
    if mime_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Tipo de arquivo não suportado. "
                "Envie uma imagem JPEG, PNG ou WEBP."
            ),
        )

    image_bytes = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
    if not image_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="O arquivo de imagem enviado está vazio.",
        )

    if len(image_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A imagem enviada excede o limite máximo de 5 MB.",
        )

    try:
        tensor = preprocess_image_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    classifier = manager.get_classifier(fruit_config.id)
    if classifier is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "O modelo de classificação ou os rótulos estão indisponíveis "
                "no momento. Tente novamente em instantes."
            ),
        )

    try:
        prediction = classifier.predict_tensor(tensor)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Falha ao executar a classificação: {exc}",
        ) from exc

    return PredictResponse(
        fruit=fruit_config.id,
        label=prediction.label,
        status=prediction.status,
        confidence=prediction.confidence,
        is_confident=prediction.is_confident,
        scores=[
            ScoreItem(label=item.label, probability=item.probability)
            for item in prediction.scores
        ],
    )


@router.post("/predict/reset", response_model=ResetResponse)
async def reset_prediction_smoothing(
    request: Request,
    fruit: str | None = Query(default=None),
) -> ResetResponse:
    """Reinicia a janela de suavização da fruta informada ou de todas."""
    target_fruit = fruit
    if target_fruit is None:
        content_type = _normalize_content_type(request.headers.get("content-type"))
        if content_type in {
            "multipart/form-data",
            "application/x-www-form-urlencoded",
        }:
            form_data = await request.form()
            raw_form_fruit = form_data.get("fruit")
            if isinstance(raw_form_fruit, str) and raw_form_fruit.strip():
                target_fruit = raw_form_fruit

    manager = _get_manager(request)
    manager.reset(fruit_id=target_fruit)
    return ResetResponse(status="reset")
