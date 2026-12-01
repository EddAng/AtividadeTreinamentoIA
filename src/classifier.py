"""Carregamento do modelo Keras, pré-processamento e inferência de qualidade de maçãs."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import h5py
import numpy as np
from PIL import Image

from src.config import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SMOOTHING_WINDOW,
    IMAGE_SIZE,
    LABELS_PATH,
    MODEL_PATH,
)


@dataclass(frozen=True)
class ClassScore:
    """Pontuação de probabilidade para uma classe específica."""

    label: str
    probability: float

    @property
    def percentage(self) -> float:
        """Retorna a probabilidade em porcentagem (0 a 100)."""
        return self.probability * 100.0


@dataclass(frozen=True)
class PredictionResult:
    """Resultado suavizado da classificação de um frame."""

    label: str
    confidence: float
    is_confident: bool
    scores: tuple[ClassScore, ...]
    raw_scores: tuple[ClassScore, ...]

    @property
    def percentage(self) -> float:
        """Retorna a confiança da classe principal em porcentagem."""
        return self.confidence * 100.0


def load_labels(labels_path: Path = LABELS_PATH) -> list[str]:
    """Lê dinamicamente os rótulos das classes a partir de ``labels.txt``.

    Suporta o formato padrão do Teachable Machine (``0 Boa``, ``1 Ruim``)
    assim como linhas contendo apenas o nome da classe.
    """
    path = Path(labels_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Arquivo de rótulos não encontrado em: {path}. "
            "Verifique se 'labels.txt' está na raiz do projeto."
        )

    indexed_entries: list[tuple[int, str]] = []
    plain_entries: list[str] = []

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue

        parts = stripped.split(maxsplit=1)
        if len(parts) == 2 and parts[0].isdigit():
            indexed_entries.append((int(parts[0]), parts[1].strip()))
        else:
            plain_entries.append(stripped)

    if indexed_entries and not plain_entries:
        indexed_entries.sort(key=lambda item: item[0])
        labels = [name for _, name in indexed_entries if name]
    else:
        labels = [name for _, name in indexed_entries if name] + plain_entries

    if not labels:
        raise ValueError(
            f"Nenhum rótulo válido foi encontrado em '{path}'."
        )

    return labels


def get_center_crop_box(width: int, height: int) -> tuple[int, int, int, int]:
    """Calcula a caixa ``(x1, y1, x2, y2)`` do recorte quadrado central."""
    if width <= 0 or height <= 0:
        raise ValueError(
            f"Dimensões de imagem inválidas para center crop: ({width}, {height})."
        )

    side = min(width, height)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return (x1, y1, x1 + side, y1 + side)


def preprocess_frame(
    frame_bgr: np.ndarray,
    target_size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Prepara um frame BGR do OpenCV para inferência no modelo Teachable Machine.

    Etapas:
    1. Conversão BGR -> RGB.
    2. Recorte quadrado central (*center crop*) sem distorção.
    3. Redimensionamento para ``target_size`` (224x224).
    4. Conversão para ``float32`` e normalização para ``[-1.0, 1.0]``.
    5. Adição da dimensão de lote ``(1, 224, 224, 3)``.
    """
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
        raise ValueError(
            "O frame de entrada deve ser uma imagem colorida no formato (H, W, 3)."
        )

    height, width = frame_bgr.shape[:2]
    if height == 0 or width == 0:
        raise ValueError("O frame de entrada está vazio.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    x1, y1, x2, y2 = get_center_crop_box(width, height)
    cropped_rgb = frame_rgb[y1:y2, x1:x2]

    pil_image = Image.fromarray(cropped_rgb)
    resized_image = pil_image.resize(target_size, Image.Resampling.LANCZOS)

    image_array = np.asarray(resized_image, dtype=np.float32)
    normalized = (image_array / 127.5) - 1.0
    return np.expand_dims(normalized, axis=0)


def _load_weights_from_h5_group(model_or_layer: Any, h5_group: h5py.Group) -> int:
    """Carrega pesos de um grupo HDF5 por nome exato de camada e variável."""
    layers = getattr(model_or_layer, "layers", [model_or_layer])
    loaded_count = 0

    for layer in layers:
        if not layer.weights:
            continue
        if layer.name not in h5_group:
            raise KeyError(
                f"Pesos da camada '{layer.name}' não encontrados no arquivo H5."
            )

        layer_group = h5_group[layer.name]
        weight_values: list[np.ndarray] = []

        for weight in layer.weights:
            short_name = weight.name.split("/")[-1]
            candidates = [
                weight.name,
                f"{weight.name}:0",
                short_name,
                f"{short_name}:0",
            ]
            if short_name == "kernel":
                candidates.extend(["depthwise_kernel:0", "depthwise_kernel"])

            dataset = next(
                (layer_group[name] for name in candidates if name in layer_group),
                None,
            )
            if dataset is None:
                raise KeyError(
                    f"Peso '{weight.name}' ausente na camada '{layer.name}'. "
                    f"Disponíveis: {list(layer_group.keys())}"
                )

            array = np.asarray(dataset)
            if tuple(array.shape) != tuple(weight.shape):
                raise ValueError(
                    f"Dimensão incompatível para '{layer.name}/{weight.name}': "
                    f"arquivo={array.shape}, modelo={tuple(weight.shape)}"
                )
            weight_values.append(array)
            loaded_count += 1

        layer.set_weights(weight_values)

    return loaded_count


def _unwrap_single_tensor(value: Any) -> Any:
    """Extrai o tensor único quando modelos Functional legados retornam lista de 1 item."""
    while isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    return value


def _load_legacy_teachable_machine_h5(
    model_path: Path,
    keras_module: Any,
    custom_objects: dict[str, Any],
) -> Any:
    """Reconstrói modelos Teachable Machine (.h5) no Keras 3 sem modificar o arquivo.

    Contorna a incompatibilidade do Keras 3 onde submodelos ``Functional`` legados
    retornam listas de 1 tensor ao serem encadeados dentro de ``Sequential``.
    """
    from keras.src.legacy.saving import saving_utils  # type: ignore[import-not-found]

    with h5py.File(str(model_path), "r") as h5_file:
        raw_config = h5_file.attrs.get("model_config")
        if raw_config is None:
            raise ValueError("O arquivo H5 não possui atributo 'model_config'.")

        if isinstance(raw_config, bytes):
            raw_config = raw_config.decode("utf-8")
        model_config = json.loads(raw_config)

        if model_config.get("class_name") != "Sequential":
            raise ValueError(
                "Reconstrução de compatibilidade suporta apenas modelos Sequential legados."
            )

        top_layers = model_config["config"]["layers"]
        input_shape: tuple[int, ...] = (IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
        if top_layers and top_layers[0].get("class_name") == "InputLayer":
            batch_shape = top_layers[0]["config"].get("batch_input_shape")
            if batch_shape and len(batch_shape) > 1:
                input_shape = tuple(int(dim) for dim in batch_shape[1:])

        weights_root = h5_file["model_weights"]
        inputs = keras_module.Input(shape=input_shape, dtype="float32")
        tensor = inputs

        loaded_weights = 0
        expected_weights = 0

        for block in top_layers:
            block_class = block.get("class_name")
            if block_class == "InputLayer":
                continue

            block_name = block["config"].get("name", "")
            weight_group = weights_root[block_name] if block_name in weights_root else None
            if weight_group is not None and "weight_names" in weight_group.attrs:
                expected_weights += len(weight_group.attrs["weight_names"])

            if block_class == "Sequential":
                sublayers = block["config"].get("layers", [])
                has_nested_model = any(
                    sub.get("class_name") in ("Functional", "Model", "Sequential")
                    for sub in sublayers
                )

                if has_nested_model:
                    for sub in sublayers:
                        sub_class = sub.get("class_name")
                        if sub_class == "InputLayer":
                            continue
                        sub_obj = saving_utils.model_from_config(
                            sub,
                            custom_objects=custom_objects,
                        )
                        if weight_group is not None:
                            loaded_weights += _load_weights_from_h5_group(
                                sub_obj,
                                weight_group,
                            )
                        tensor = _unwrap_single_tensor(sub_obj(tensor))
                else:
                    sub_model = saving_utils.model_from_config(
                        block,
                        custom_objects=custom_objects,
                    )
                    if weight_group is not None:
                        loaded_weights += _load_weights_from_h5_group(
                            sub_model,
                            weight_group,
                        )
                    tensor = _unwrap_single_tensor(sub_model(tensor))
            else:
                layer_obj = saving_utils.model_from_config(
                    block,
                    custom_objects=custom_objects,
                )
                if weight_group is not None:
                    loaded_weights += _load_weights_from_h5_group(
                        layer_obj,
                        weight_group,
                    )
                tensor = _unwrap_single_tensor(layer_obj(tensor))

        if expected_weights > 0 and loaded_weights != expected_weights:
            raise ValueError(
                f"Contagem de pesos carregados ({loaded_weights}) difere do "
                f"esperado no arquivo H5 ({expected_weights})."
            )

        return keras_module.Model(inputs=inputs, outputs=tensor)


def load_teachable_machine_model(model_path: Path = MODEL_PATH) -> Any:
    """Carrega ``keras_model.h5`` com compatibilidade para Keras 3 / Teachable Machine."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Modelo não encontrado em: {path}. "
            "Verifique se 'keras_model.h5' está na raiz do projeto."
        )

    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow/Keras não está instalado no ambiente Python atual. "
            "Execute 'pip install -r requirements.txt'."
        ) from exc

    class CompatibleDepthwiseConv2D(keras.layers.DepthwiseConv2D):
        """Adaptador para ignorar o argumento legado ``groups`` no Keras 3."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.pop("groups", None)
            super().__init__(*args, **kwargs)

    custom_objects = {"DepthwiseConv2D": CompatibleDepthwiseConv2D}

    try:
        return keras.models.load_model(
            str(path),
            compile=False,
            custom_objects=custom_objects,
        )
    except Exception as primary_error:
        try:
            return _load_legacy_teachable_machine_h5(
                model_path=path,
                keras_module=keras,
                custom_objects=custom_objects,
            )
        except Exception as fallback_error:
            try:
                import tf_keras  # type: ignore[import-not-found]
            except ImportError:
                raise RuntimeError(
                    f"Falha ao carregar o modelo '{path}': {primary_error} "
                    f"(fallback Keras 3: {fallback_error})"
                ) from primary_error

            return tf_keras.models.load_model(str(path), compile=False)


class PredictionSmoother:
    """Suaviza vetores de probabilidade com média móvel dos últimos N frames."""

    def __init__(self, window_size: int = DEFAULT_SMOOTHING_WINDOW) -> None:
        if window_size < 1:
            raise ValueError("A janela de suavização deve ser maior ou igual a 1.")
        self._window_size = window_size
        self._history: deque[np.ndarray] = deque(maxlen=window_size)

    @property
    def window_size(self) -> int:
        """Retorna o tamanho da janela de suavização."""
        return self._window_size

    def update(self, probabilities: np.ndarray) -> np.ndarray:
        """Adiciona uma nova leitura e retorna a média móvel atualizada."""
        vector = np.asarray(probabilities, dtype=np.float32).reshape(-1)
        self._history.append(vector)
        stacked = np.stack(self._history, axis=0)
        return np.mean(stacked, axis=0, dtype=np.float32)

    def reset(self) -> None:
        """Limpa o histórico de predições acumuladas."""
        self._history.clear()


def _normalize_probabilities(raw_output: Any, expected_classes: int) -> np.ndarray:
    """Converte a saída do modelo em um vetor 1D de probabilidades válidas."""
    if hasattr(raw_output, "numpy"):
        values = raw_output.numpy()
    else:
        values = np.asarray(raw_output)

    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    if vector.size != expected_classes:
        raise ValueError(
            f"Quantidade de saídas do modelo ({vector.size}) difere da "
            f"quantidade de rótulos em labels.txt ({expected_classes})."
        )

    vector = np.clip(vector, 0.0, 1.0)
    total = float(np.sum(vector))
    if total > 0.0 and abs(total - 1.0) > 1e-3:
        vector = vector / total
    return vector


class AppleQualityClassifier:
    """Encapsula modelo, rótulos, pré-processamento e suavização temporal."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        labels_path: Path = LABELS_PATH,
        smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        model: Any | None = None,
        labels: Sequence[str] | None = None,
    ) -> None:
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(
                "O limiar de confiança deve estar entre 0.0 e 1.0."
            )

        self._labels: tuple[str, ...] = (
            tuple(labels) if labels is not None else tuple(load_labels(labels_path))
        )
        if not self._labels:
            raise ValueError("A lista de rótulos não pode estar vazia.")

        self._model: Any = (
            model if model is not None else load_teachable_machine_model(model_path)
        )
        self._infer_fn: Any = self._build_inference_callable(self._model)
        self._confidence_threshold: float = confidence_threshold
        self._smoother = PredictionSmoother(window_size=smoothing_window)

    @staticmethod
    def _build_inference_callable(model: Any) -> Any:
        """Compila a chamada direta ``model(tensor, training=False)`` com tf.function."""
        try:
            import tensorflow as tf

            if not isinstance(model, tf.keras.Model):
                return lambda tensor: model(tensor, training=False)

            input_spec = tf.TensorSpec(
                shape=(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
                dtype=tf.float32,
            )

            @tf.function(input_signature=[input_spec], reduce_retracing=True)
            def _compiled_infer(tensor: Any) -> Any:
                return model(tensor, training=False)

            return _compiled_infer
        except Exception:
            return lambda tensor: model(tensor, training=False)

    @property
    def labels(self) -> tuple[str, ...]:
        """Retorna os rótulos carregados dinamicamente."""
        return self._labels

    @property
    def confidence_threshold(self) -> float:
        """Retorna o limiar mínimo de confiança para classificação definitiva."""
        return self._confidence_threshold

    def reset_smoothing(self) -> None:
        """Reinicia o histórico da média móvel."""
        self._smoother.reset()

    def predict_frame(self, frame_bgr: np.ndarray) -> PredictionResult:
        """Executa pré-processamento, inferência direta e suavização em um frame."""
        tensor = preprocess_frame(frame_bgr, target_size=IMAGE_SIZE)
        raw_output = self._infer_fn(tensor)

        raw_probs = _normalize_probabilities(raw_output, len(self._labels))
        smoothed_probs = self._smoother.update(raw_probs)

        best_index = int(np.argmax(smoothed_probs))
        best_label = self._labels[best_index]
        best_confidence = float(smoothed_probs[best_index])
        is_confident = best_confidence >= self._confidence_threshold

        scores = tuple(
            ClassScore(label=label, probability=float(prob))
            for label, prob in zip(self._labels, smoothed_probs)
        )
        raw_scores = tuple(
            ClassScore(label=label, probability=float(prob))
            for label, prob in zip(self._labels, raw_probs)
        )

        return PredictionResult(
            label=best_label,
            confidence=best_confidence,
            is_confident=is_confident,
            scores=scores,
            raw_scores=raw_scores,
        )
