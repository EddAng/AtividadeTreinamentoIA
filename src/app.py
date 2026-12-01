"""Orquestração do fluxo principal: permissão, câmera, inferência e interface."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2

from src.classifier import AppleQualityClassifier, get_center_crop_box
from src.config import (
    DEFAULT_CAMERA_INDEX,
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SMOOTHING_WINDOW,
    LABELS_PATH,
    MODEL_PATH,
    WINDOW_TITLE,
)
from src.ui import (
    render_realtime_overlay,
    render_status_screen,
    request_camera_permission,
)

MAX_CONSECUTIVE_FRAME_FAILURES = 30
PREFERRED_FRAME_WIDTH = 1280
PREFERRED_FRAME_HEIGHT = 720


@dataclass(frozen=True)
class AppConfig:
    """Parâmetros de execução do aplicativo."""

    camera_index: int = DEFAULT_CAMERA_INDEX
    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    model_path: Path = MODEL_PATH
    labels_path: Path = LABELS_PATH
    window_title: str = WINDOW_TITLE


def parse_args(argv: Sequence[str] | None = None) -> AppConfig:
    """Interpreta os argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description=(
            "Classificador de qualidade de maçãs (Boa ou Ruim) em tempo real "
            "usando a câmera e o modelo Keras treinado."
        )
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=DEFAULT_CAMERA_INDEX,
        help=f"Índice do dispositivo de câmera (padrão: {DEFAULT_CAMERA_INDEX}).",
    )
    parser.add_argument(
        "--smoothing",
        type=int,
        default=DEFAULT_SMOOTHING_WINDOW,
        help=(
            "Quantidade de frames na média móvel para suavização "
            f"(padrão: {DEFAULT_SMOOTHING_WINDOW})."
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help=(
            "Limiar mínimo de confiança entre 0.0 e 1.0 para exibir "
            f"classificação definitiva (padrão: {DEFAULT_CONFIDENCE_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=MODEL_PATH,
        help=f"Caminho para o arquivo do modelo Keras (padrão: {MODEL_PATH}).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=LABELS_PATH,
        help=f"Caminho para o arquivo de rótulos (padrão: {LABELS_PATH}).",
    )

    args = parser.parse_args(argv)

    if args.camera < 0:
        parser.error("--camera deve ser um inteiro maior ou igual a 0.")
    if args.smoothing < 1:
        parser.error("--smoothing deve ser maior ou igual a 1.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold deve estar entre 0.0 e 1.0.")

    return AppConfig(
        camera_index=args.camera,
        smoothing_window=args.smoothing,
        confidence_threshold=args.threshold,
        model_path=args.model,
        labels_path=args.labels,
    )


def _noop_mouse_callback(
    _event: int,
    _x: int,
    _y: int,
    _flags: int,
    _param: object,
) -> None:
    """Callback vazio para desativar cliques da tela de permissão durante o vídeo."""


def _is_window_closed(window_title: str) -> bool:
    """Verifica se a janela do OpenCV foi fechada pelo usuário."""
    try:
        return cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


def _show_error_screen(window_title: str, title: str, message: str) -> None:
    """Exibe brevemente uma tela de erro na janela aberta até tecla ou timeout."""
    try:
        error_frame = render_status_screen(
            title=title,
            subtitle=f"{message} Pressione qualquer tecla para fechar.",
            is_error=True,
        )
        cv2.imshow(window_title, error_frame)
        cv2.waitKey(3500)
    except cv2.error:
        pass


class AppleQualityApp:
    """Controlador principal do aplicativo de avaliação de qualidade de maçãs."""

    def __init__(
        self,
        config: AppConfig,
        permission_prompt: Callable[[str], bool] = request_camera_permission,
        capture_factory: Callable[[int], cv2.VideoCapture] = cv2.VideoCapture,
        classifier_factory: Callable[..., AppleQualityClassifier] = AppleQualityClassifier,
    ) -> None:
        self._config = config
        self._permission_prompt = permission_prompt
        self._capture_factory = capture_factory
        self._classifier_factory = classifier_factory

    def _show_loading_message(self, title: str, subtitle: str) -> None:
        """Atualiza a janela com uma mensagem de status durante o carregamento."""
        try:
            screen = render_status_screen(title=title, subtitle=subtitle)
            cv2.imshow(self._config.window_title, screen)
            cv2.waitKey(1)
        except cv2.error:
            pass

    def run(self) -> int:
        """Executa o ciclo completo: permissão -> carga -> vídeo em tempo real."""
        cap: cv2.VideoCapture | None = None
        window_title = self._config.window_title

        try:
            # 1 e 2. Solicitação explícita de acesso à câmera antes de abrir o vídeo
            try:
                allowed = self._permission_prompt(window_title)
            except cv2.error as exc:
                print(
                    "Erro ao inicializar a interface gráfica do OpenCV. "
                    "Verifique se há um ambiente gráfico (X11/Wayland) disponível.\n"
                    f"Detalhes: {exc}",
                    file=sys.stderr,
                )
                return 1

            if not allowed:
                print("Acesso à câmera recusado pelo usuário. Encerrando aplicativo.")
                return 0

            try:
                cv2.setMouseCallback(window_title, _noop_mouse_callback)
            except cv2.error:
                pass

            # 3. Carregamento único do modelo e dos rótulos
            self._show_loading_message(
                "Carregando modelo de IA...",
                "Preparando o classificador de qualidade de maçãs. Aguarde alguns segundos.",
            )
            try:
                classifier = self._classifier_factory(
                    model_path=self._config.model_path,
                    labels_path=self._config.labels_path,
                    smoothing_window=self._config.smoothing_window,
                    confidence_threshold=self._config.confidence_threshold,
                )
            except (FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
                print(f"Erro ao carregar o classificador: {exc}", file=sys.stderr)
                _show_error_screen(
                    window_title,
                    "Erro ao carregar o modelo",
                    str(exc),
                )
                return 1

            # Abertura da câmera somente após permissão confirmada
            self._show_loading_message(
                "Iniciando câmera...",
                f"Conectando ao dispositivo de vídeo (índice {self._config.camera_index}).",
            )
            cap = self._capture_factory(self._config.camera_index)
            if cap is None or not cap.isOpened():
                error_msg = (
                    f"Não foi possível abrir a câmera de índice {self._config.camera_index}. "
                    "Verifique se o dispositivo está conectado, liberado pelo sistema "
                    "ou tente outro índice com '--camera <indice>'."
                )
                print(f"Erro: {error_msg}", file=sys.stderr)
                _show_error_screen(
                    window_title,
                    "Câmera indisponível",
                    error_msg,
                )
                return 1

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, PREFERRED_FRAME_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, PREFERRED_FRAME_HEIGHT)

            # 4. Loop de captura e validação em tempo real
            consecutive_failures = 0
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    consecutive_failures += 1
                    if consecutive_failures >= MAX_CONSECUTIVE_FRAME_FAILURES:
                        error_msg = (
                            "A captura de vídeo foi interrompida ou a câmera "
                            "deixou de responder."
                        )
                        print(f"Erro: {error_msg}", file=sys.stderr)
                        _show_error_screen(
                            window_title,
                            "Falha na captura de vídeo",
                            error_msg,
                        )
                        return 1
                    continue

                consecutive_failures = 0
                prediction = classifier.predict_frame(frame)
                crop_box = get_center_crop_box(frame.shape[1], frame.shape[0])
                rendered = render_realtime_overlay(frame, prediction, crop_box)

                cv2.imshow(window_title, rendered)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if _is_window_closed(window_title):
                    break

            return 0
        except KeyboardInterrupt:
            print("\nExecução interrompida pelo usuário.")
            return 0
        finally:
            # 5. Encerramento seguro liberando câmera e janelas
            if cap is not None:
                cap.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada programático da aplicação."""
    config = parse_args(argv)
    app = AppleQualityApp(config=config)
    return app.run()
