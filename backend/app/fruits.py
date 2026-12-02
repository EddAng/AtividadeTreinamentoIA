"""Registro extensível de frutas suportadas pela API If fruta boa."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from app.config import (
    get_banana_labels_path,
    get_banana_model_path,
    get_labels_path,
    get_laranja_labels_path,
    get_laranja_model_path,
    get_model_path,
    get_tomate_model_path,
)


@dataclass(frozen=True)
class FruitConfig:
    """Configuração de uma fruta suportada e seu respectivo modelo."""

    id: str
    name: str
    icon: str
    enabled: bool
    model_path: Path
    labels_path: Path


def build_fruit_registry(
    model_path: Path | None = None,
    labels_path: Path | None = None,
    tomate_model_path: Path | None = None,
) -> dict[str, FruitConfig]:
    """Constrói o catálogo de frutas utilizando os caminhos configurados."""
    resolved_model = model_path if model_path is not None else get_model_path()
    resolved_tomate_model = (
        tomate_model_path
        if tomate_model_path is not None
        else get_tomate_model_path()
    )
    resolved_labels = labels_path if labels_path is not None else get_labels_path()

    return {
        "maca": FruitConfig(
            id="maca",
            name="Maçã",
            icon="apple",
            enabled=True,
            model_path=resolved_model,
            labels_path=resolved_labels,
        ),
        "tomate": FruitConfig(
            id="tomate",
            name="Tomate",
            icon="tomato",
            enabled=True,
            model_path=resolved_tomate_model,
            labels_path=resolved_labels,
        ),
        "banana": FruitConfig(
            id="banana",
            name="Banana",
            icon="banana",
            enabled=True,
            model_path=get_banana_model_path(),
            labels_path=get_banana_labels_path(),
        ),
        "laranja": FruitConfig(
            id="laranja",
            name="Laranja",
            icon="orange",
            enabled=True,
            model_path=get_laranja_model_path(),
            labels_path=get_laranja_labels_path(),
        ),
    }


def list_fruits(
    registry: Mapping[str, FruitConfig] | None = None,
) -> list[FruitConfig]:
    """Retorna todas as frutas registradas em ordem de exibição."""
    active_registry = registry if registry is not None else build_fruit_registry()
    return list(active_registry.values())


def get_enabled_fruit(
    fruit_id: str,
    registry: Mapping[str, FruitConfig] | None = None,
) -> FruitConfig:
    """Valida e retorna a configuração da fruta selecionada.

    Levanta ``ValueError`` em português caso a fruta seja inválida ou esteja
    desabilitada.
    """
    normalized_id = fruit_id.strip().lower()
    if not normalized_id:
        raise ValueError("Nenhuma fruta foi selecionada para validação.")

    active_registry = registry if registry is not None else build_fruit_registry()
    fruit = active_registry.get(normalized_id)
    if fruit is None:
        raise ValueError(
            f"A fruta '{fruit_id}' não é suportada. "
            "Selecione uma fruta disponível no painel."
        )

    if not fruit.enabled:
        raise ValueError(
            f"A validação para '{fruit.name}' está temporariamente indisponível."
        )

    return fruit
