"""Ponto de entrada da API FastAPI If fruta boa."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_cors_origins
from app.fruits import FruitConfig, build_fruit_registry
from app.routes.predict import router as predict_router
from app.services.classifier import ClassifierManager


def create_app(
    classifier_manager: ClassifierManager | None = None,
    fruit_registry: Mapping[str, FruitConfig] | None = None,
    load_models_on_startup: bool = True,
) -> FastAPI:
    """Cria e configura a instância principal da aplicação FastAPI."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        if getattr(application.state, "fruit_registry", None) is None:
            application.state.fruit_registry = build_fruit_registry()

        if getattr(application.state, "classifier_manager", None) is None:
            application.state.classifier_manager = ClassifierManager()

        if load_models_on_startup and classifier_manager is None:
            application.state.classifier_manager.load_from_registry(
                application.state.fruit_registry
            )

        yield

    application = FastAPI(
        title="If fruta boa API",
        description="API para validação visual de qualidade de frutas para verdureira.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.state.fruit_registry = (
        dict(fruit_registry) if fruit_registry is not None else build_fruit_registry()
    )
    application.state.classifier_manager = (
        classifier_manager if classifier_manager is not None else ClassifierManager()
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    application.include_router(predict_router)
    return application


app: FastAPI = create_app()
