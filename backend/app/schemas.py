"""Modelos Pydantic alinhados ao contrato HTTP da aplicação If fruta boa."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Resposta do endpoint de verificação de saúde da API."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    labels_count: int = Field(ge=0)


class FruitItem(BaseModel):
    """Representação pública de uma fruta disponível para seleção."""

    id: str
    name: str
    icon: str
    enabled: bool


class FruitsResponse(BaseModel):
    """Lista de frutas retornada por GET /api/fruits."""

    fruits: list[FruitItem]


class ScoreItem(BaseModel):
    """Probabilidade associada a uma classe do modelo."""

    label: str
    probability: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    """Resultado da validação de qualidade retornado por POST /api/predict."""

    fruit: str
    label: str
    status: Literal["good", "bad", "uncertain"]
    confidence: float = Field(ge=0.0, le=1.0)
    is_confident: bool
    scores: list[ScoreItem]


class ResetResponse(BaseModel):
    """Confirmação de reinício da janela de suavização."""

    status: Literal["reset"]
