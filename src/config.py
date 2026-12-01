"""Configurações centrais do aplicativo de qualidade de maçãs."""

from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
MODEL_PATH: Path = BASE_DIR / "keras_model.h5"
LABELS_PATH: Path = BASE_DIR / "labels.txt"

IMAGE_SIZE: tuple[int, int] = (224, 224)
DEFAULT_CAMERA_INDEX: int = 0
DEFAULT_SMOOTHING_WINDOW: int = 6
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.55

WINDOW_TITLE: str = "Classificador de Qualidade de Macas"

# Caminhos candidatos de fontes TrueType (para renderizar acentos com nitidez)
FONT_REGULAR_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
)

FONT_BOLD_CANDIDATES: tuple[str, ...] = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
)

# Paleta de cores RGBA
COLOR_GOOD: tuple[int, int, int, int] = (34, 197, 94, 255)
COLOR_BAD: tuple[int, int, int, int] = (239, 68, 68, 255)
COLOR_UNCERTAIN: tuple[int, int, int, int] = (245, 158, 11, 255)
COLOR_PANEL_BG: tuple[int, int, int, int] = (15, 23, 34, 218)
COLOR_TEXT_PRIMARY: tuple[int, int, int, int] = (248, 250, 252, 255)
COLOR_TEXT_MUTED: tuple[int, int, int, int] = (186, 198, 214, 255)
COLOR_BAR_TRACK: tuple[int, int, int, int] = (51, 65, 85, 220)
