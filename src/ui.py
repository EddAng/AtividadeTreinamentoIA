"""Componentes visuais: tela de permissão de câmera e painel de qualidade."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.classifier import PredictionResult
from src.config import (
    COLOR_BAD,
    COLOR_BAR_TRACK,
    COLOR_GOOD,
    COLOR_PANEL_BG,
    COLOR_TEXT_MUTED,
    COLOR_TEXT_PRIMARY,
    COLOR_UNCERTAIN,
    FONT_BOLD_CANDIDATES,
    FONT_REGULAR_CANDIDATES,
    WINDOW_TITLE,
)

PermissionFont = ImageFont.FreeTypeFont | ImageFont.ImageFont

_COLOR_BORDER_SUBTLE: tuple[int, int, int, int] = (148, 163, 184, 95)
_COLOR_DIVIDER: tuple[int, int, int, int] = (148, 163, 184, 70)
_COLOR_PILL_BG: tuple[int, int, int, int] = (15, 23, 34, 195)
_COLOR_BG_DARK: tuple[int, int, int, int] = (11, 17, 26, 255)
_COLOR_CARD_BG: tuple[int, int, int, int] = (20, 30, 46, 255)
_COLOR_ALLOW_HOVER: tuple[int, int, int, int] = (22, 163, 74, 255)
_COLOR_DENY_BASE: tuple[int, int, int, int] = (71, 85, 105, 255)
_COLOR_DENY_HOVER: tuple[int, int, int, int] = (220, 38, 38, 255)


@dataclass(frozen=True)
class ButtonRect:
    """Área clicável de um botão na tela de permissão."""

    x1: int
    y1: int
    x2: int
    y2: int

    def contains(self, x: int, y: int) -> bool:
        """Verifica se o ponto ``(x, y)`` está dentro do retângulo."""
        return self.x1 <= x <= self.x2 and self.y1 <= y <= self.y2


@dataclass(frozen=True)
class PermissionLayout:
    """Geometria dos botões da tela de solicitação de permissão."""

    allow_button: ButtonRect
    deny_button: ButtonRect


@lru_cache(maxsize=64)
def load_font(size: int, bold: bool = False) -> PermissionFont:
    """Carrega e armazena em cache uma fonte TrueType com suporte a acentos."""
    candidates = FONT_BOLD_CANDIDATES if bold else FONT_REGULAR_CANDIDATES
    for font_path in candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue

    fallback_candidates = FONT_REGULAR_CANDIDATES if bold else FONT_BOLD_CANDIDATES
    for font_path in fallback_candidates:
        if Path(font_path).is_file():
            try:
                return ImageFont.truetype(font_path, size=size)
            except OSError:
                continue

    return ImageFont.load_default()


def _normalize_text_key(text: str) -> str:
    """Remove acentos e padroniza em minúsculas para detecção semântica de cor."""
    normalized = unicodedata.normalize("NFD", text.strip().lower())
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def resolve_label_color(
    label: str,
    is_confident: bool = True,
) -> tuple[int, int, int, int]:
    """Define a cor RGBA associada à classe (verde, vermelho ou amarelo)."""
    if not is_confident:
        return COLOR_UNCERTAIN

    key = _normalize_text_key(label)
    if "boa" in key or "bom" in key or "good" in key or "fresh" in key:
        return COLOR_GOOD
    if "ruim" in key or "bad" in key or "rotten" in key or "podre" in key:
        return COLOR_BAD
    return COLOR_UNCERTAIN


def format_classification_title(label: str, is_confident: bool) -> str:
    """Formata o título principal do veredito de qualidade."""
    if not is_confident:
        return "Aguardando maçã / Incerto"

    cleaned = label.strip()
    if not cleaned:
        return "Aguardando maçã / Incerto"

    if "maca" in _normalize_text_key(cleaned):
        return cleaned
    return f"Maçã {cleaned}"


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: PermissionFont,
) -> tuple[int, int]:
    """Retorna largura e altura renderizadas de um texto."""
    bbox = draw.textbbox((0, 0), text, font=font)
    return (bbox[2] - bbox[0], bbox[3] - bbox[1])


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    rect: ButtonRect,
    text: str,
    font: PermissionFont,
    fill: tuple[int, int, int, int],
    y_offset: int = 0,
) -> None:
    """Centraliza texto dentro de um retângulo."""
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = rect.x1 + (rect.x2 - rect.x1 - text_w) // 2 - bbox[0]
    y = rect.y1 + (rect.y2 - rect.y1 - text_h) // 2 - bbox[1] + y_offset
    draw.text((x, y), text, font=font, fill=fill)


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: PermissionFont,
    max_width: int,
) -> list[str]:
    """Quebra um texto em múltiplas linhas dentro de ``max_width`` pixels."""
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]
    for word in words[1:]:
        candidate = f"{current} {word}"
        width, _ = _measure_text(draw, candidate, font)
        if width <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word
    lines.append(current)
    return lines


def _blend_rgba_patch(
    frame_bgr: np.ndarray,
    patch_rgba: Image.Image,
    x: int,
    y: int,
) -> None:
    """Aplica alpha blending de um patch Pillow RGBA diretamente sobre o frame BGR."""
    frame_h, frame_w = frame_bgr.shape[:2]
    patch_w, patch_h = patch_rgba.size

    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(frame_w, x + patch_w)
    y2 = min(frame_h, y + patch_h)
    if x1 >= x2 or y1 >= y2:
        return

    crop_box = (x1 - x, y1 - y, x2 - x, y2 - y)
    cropped = patch_rgba.crop(crop_box)
    overlay = np.asarray(cropped, dtype=np.float32)

    alpha = overlay[:, :, 3:4] / 255.0
    overlay_bgr = overlay[:, :, [2, 1, 0]]
    roi = frame_bgr[y1:y2, x1:x2].astype(np.float32)

    blended = overlay_bgr * alpha + roi * (1.0 - alpha)
    frame_bgr[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)


def _pil_rgba_to_bgr(image: Image.Image) -> np.ndarray:
    """Converte uma imagem Pillow RGBA para array OpenCV BGR."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _draw_camera_icon(
    draw: ImageDraw.ImageDraw,
    center_x: int,
    center_y: int,
    accent: tuple[int, int, int, int],
) -> None:
    """Desenha um ícone vetorial minimalista de câmera."""
    radius = 34
    draw.ellipse(
        (center_x - radius, center_y - radius, center_x + radius, center_y + radius),
        fill=(30, 41, 59, 255),
        outline=accent,
        width=2,
    )
    # Corpo da câmera
    draw.rounded_rectangle(
        (center_x - 18, center_y - 10, center_x + 18, center_y + 13),
        radius=4,
        outline=COLOR_TEXT_PRIMARY,
        width=2,
    )
    # Visor superior
    draw.rounded_rectangle(
        (center_x - 7, center_y - 16, center_x + 7, center_y - 10),
        radius=2,
        fill=COLOR_TEXT_PRIMARY,
    )
    # Lente central
    draw.ellipse(
        (center_x - 7, center_y - 5, center_x + 7, center_y + 9),
        outline=accent,
        width=2,
    )


def render_permission_screen(
    width: int = 760,
    height: int = 470,
    hovered_button: str | None = None,
) -> tuple[np.ndarray, PermissionLayout]:
    """Renderiza a tela de solicitação explícita de permissão da câmera."""
    canvas = Image.new("RGBA", (width, height), _COLOR_BG_DARK)
    draw = ImageDraw.Draw(canvas)

    card_margin_x = 44
    card_margin_y = 34
    card_rect = (
        card_margin_x,
        card_margin_y,
        width - card_margin_x,
        height - card_margin_y,
    )
    draw.rounded_rectangle(
        card_rect,
        radius=18,
        fill=_COLOR_CARD_BG,
        outline=_COLOR_BORDER_SUBTLE,
        width=2,
    )

    center_x = width // 2
    _draw_camera_icon(draw, center_x, card_margin_y + 62, COLOR_GOOD)

    title_font = load_font(24, bold=True)
    body_font = load_font(15, bold=False)
    note_font = load_font(13, bold=False)
    button_font = load_font(16, bold=True)
    hint_font = load_font(12, bold=False)

    title = "Permissão de Acesso à Câmera"
    title_w, _ = _measure_text(draw, title, title_font)
    draw.text(
        (center_x - title_w // 2, card_margin_y + 114),
        title,
        font=title_font,
        fill=COLOR_TEXT_PRIMARY,
    )

    description = (
        "O aplicativo precisa acessar sua câmera para capturar vídeo em tempo real "
        "e avaliar a qualidade das maçãs (Boa ou Ruim) usando o modelo de IA local."
    )
    max_text_w = width - 2 * (card_margin_x + 42)
    lines = _wrap_text(draw, description, body_font, max_text_w)
    text_y = card_margin_y + 158
    for line in lines:
        line_w, line_h = _measure_text(draw, line, body_font)
        draw.text(
            (center_x - line_w // 2, text_y),
            line,
            font=body_font,
            fill=COLOR_TEXT_MUTED,
        )
        text_y += line_h + 7

    privacy = "Processamento 100% local — nenhuma imagem ou vídeo é salvo ou enviado."
    privacy_w, _ = _measure_text(draw, privacy, note_font)
    draw.text(
        (center_x - privacy_w // 2, text_y + 8),
        privacy,
        font=note_font,
        fill=(148, 163, 184, 255),
    )

    # Botões Permitir e Recusar
    btn_w = 230
    btn_h = 54
    btn_gap = 24
    btn_y1 = height - card_margin_y - 118
    btn_y2 = btn_y1 + btn_h

    total_btns_w = btn_w * 2 + btn_gap
    allow_x1 = center_x - total_btns_w // 2
    allow_rect = ButtonRect(allow_x1, btn_y1, allow_x1 + btn_w, btn_y2)
    deny_x1 = allow_rect.x2 + btn_gap
    deny_rect = ButtonRect(deny_x1, btn_y1, deny_x1 + btn_w, btn_y2)

    allow_fill = _COLOR_ALLOW_HOVER if hovered_button == "allow" else COLOR_GOOD
    deny_fill = _COLOR_DENY_HOVER if hovered_button == "deny" else _COLOR_DENY_BASE

    draw.rounded_rectangle(
        (allow_rect.x1, allow_rect.y1, allow_rect.x2, allow_rect.y2),
        radius=12,
        fill=allow_fill,
        outline=(255, 255, 255, 70) if hovered_button == "allow" else None,
        width=2,
    )
    _draw_centered_text(
        draw,
        allow_rect,
        "Permitir câmera",
        button_font,
        (255, 255, 255, 255),
        y_offset=-6,
    )
    _draw_centered_text(
        draw,
        allow_rect,
        "Enter ou S",
        hint_font,
        (236, 253, 245, 235),
        y_offset=14,
    )

    draw.rounded_rectangle(
        (deny_rect.x1, deny_rect.y1, deny_rect.x2, deny_rect.y2),
        radius=12,
        fill=deny_fill,
        outline=(255, 255, 255, 70) if hovered_button == "deny" else None,
        width=2,
    )
    _draw_centered_text(
        draw,
        deny_rect,
        "Recusar",
        button_font,
        COLOR_TEXT_PRIMARY,
        y_offset=-6,
    )
    _draw_centered_text(
        draw,
        deny_rect,
        "ESC ou N",
        hint_font,
        COLOR_TEXT_MUTED,
        y_offset=14,
    )

    footer = "Se você recusar, o aplicativo será encerrado sem abrir a câmera."
    footer_w, _ = _measure_text(draw, footer, hint_font)
    draw.text(
        (center_x - footer_w // 2, height - card_margin_y - 38),
        footer,
        font=hint_font,
        fill=(148, 163, 184, 220),
    )

    layout = PermissionLayout(allow_button=allow_rect, deny_button=deny_rect)
    return _pil_rgba_to_bgr(canvas), layout


def render_status_screen(
    title: str,
    subtitle: str,
    width: int = 760,
    height: int = 470,
    is_error: bool = False,
) -> np.ndarray:
    """Renderiza uma tela informativa de carregamento ou erro."""
    canvas = Image.new("RGBA", (width, height), _COLOR_BG_DARK)
    draw = ImageDraw.Draw(canvas)

    accent = COLOR_BAD if is_error else COLOR_GOOD
    card_margin_x = 52
    card_margin_y = 64
    draw.rounded_rectangle(
        (card_margin_x, card_margin_y, width - card_margin_x, height - card_margin_y),
        radius=18,
        fill=_COLOR_CARD_BG,
        outline=accent,
        width=2,
    )

    center_x = width // 2
    title_font = load_font(22, bold=True)
    body_font = load_font(15, bold=False)

    title_w, _ = _measure_text(draw, title, title_font)
    draw.text(
        (center_x - title_w // 2, height // 2 - 48),
        title,
        font=title_font,
        fill=COLOR_TEXT_PRIMARY,
    )

    max_w = width - 2 * (card_margin_x + 36)
    lines = _wrap_text(draw, subtitle, body_font, max_w)
    y = height // 2 + 2
    for line in lines:
        lw, lh = _measure_text(draw, line, body_font)
        draw.text(
            (center_x - lw // 2, y),
            line,
            font=body_font,
            fill=COLOR_TEXT_MUTED,
        )
        y += lh + 6

    return _pil_rgba_to_bgr(canvas)


def request_camera_permission(window_title: str = WINDOW_TITLE) -> bool:
    """Exibe a tela interativa de permissão da câmera e aguarda decisão do usuário.

    Retorna ``True`` se o usuário permitir (clique em "Permitir câmera" ou
    teclas ``Enter``/``S``) e ``False`` caso recuse (clique em "Recusar",
    teclas ``ESC``/``N``/``Q`` ou fechamento da janela).
    """
    state: dict[str, object] = {
        "decision": None,
        "hovered": None,
        "layout": None,
    }

    frame, layout = render_permission_screen(hovered_button=None)
    state["layout"] = layout

    def _on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        current_layout = state["layout"]
        if not isinstance(current_layout, PermissionLayout):
            return

        if current_layout.allow_button.contains(x, y):
            state["hovered"] = "allow"
            if event == cv2.EVENT_LBUTTONDOWN:
                state["decision"] = True
        elif current_layout.deny_button.contains(x, y):
            state["hovered"] = "deny"
            if event == cv2.EVENT_LBUTTONDOWN:
                state["decision"] = False
        else:
            state["hovered"] = None

    cv2.namedWindow(window_title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_title, _on_mouse)

    last_hovered: str | None = None
    cv2.imshow(window_title, frame)

    while state["decision"] is None:
        hovered = state["hovered"]
        if hovered != last_hovered:
            frame, layout = render_permission_screen(
                hovered_button=hovered if isinstance(hovered, str) else None
            )
            state["layout"] = layout
            last_hovered = hovered if isinstance(hovered, str) else None
            cv2.imshow(window_title, frame)

        key = cv2.waitKey(25) & 0xFF
        if key in (13, 10, ord("s"), ord("S")):
            state["decision"] = True
            break
        if key in (27, ord("n"), ord("N"), ord("q"), ord("Q")):
            state["decision"] = False
            break

        try:
            visible = cv2.getWindowProperty(window_title, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = -1.0
        if visible < 1:
            state["decision"] = False
            break

    return bool(state["decision"])


def _draw_framing_guide(
    frame_bgr: np.ndarray,
    crop_box: tuple[int, int, int, int],
    accent_rgba: tuple[int, int, int, int],
) -> None:
    """Desenha uma moldura discreta central indicando a área quadrada analisada."""
    frame_h, frame_w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = crop_box

    # Pequeno recuo visual quando o recorte encosta na borda para manter os cantos visíveis
    inset = 8
    gx1 = max(inset, x1 + inset)
    gy1 = max(inset, y1 + inset)
    gx2 = min(frame_w - inset - 1, x2 - inset)
    gy2 = min(frame_h - inset - 1, y2 - inset)
    if gx2 - gx1 < 40 or gy2 - gy1 < 40:
        return

    accent_bgr = (accent_rgba[2], accent_rgba[1], accent_rgba[0])

    # Borda sutil semitransparente
    guide_layer = frame_bgr.copy()
    cv2.rectangle(guide_layer, (gx1, gy1), (gx2, gy2), (226, 232, 240), 1, cv2.LINE_AA)
    cv2.addWeighted(guide_layer, 0.28, frame_bgr, 0.72, 0.0, dst=frame_bgr)

    # Cantoneiras em L para referência clara de enquadramento
    corner_len = max(18, min(34, (gx2 - gx1) // 10))
    thickness = 2
    corners = (
        ((gx1, gy1), (gx1 + corner_len, gy1), (gx1, gy1 + corner_len)),
        ((gx2, gy1), (gx2 - corner_len, gy1), (gx2, gy1 + corner_len)),
        ((gx1, gy2), (gx1 + corner_len, gy2), (gx1, gy2 - corner_len)),
        ((gx2, gy2), (gx2 - corner_len, gy2), (gx2, gy2 - corner_len)),
    )
    for origin, horiz, vert in corners:
        cv2.line(frame_bgr, origin, horiz, accent_bgr, thickness, cv2.LINE_AA)
        cv2.line(frame_bgr, origin, vert, accent_bgr, thickness, cv2.LINE_AA)

    # Etiqueta discreta no topo da moldura
    label_text = "Área analisada"
    font = load_font(12, bold=False)
    temp_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    tw, th = _measure_text(temp_draw, label_text, font)
    pad_x, pad_y = 10, 4
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2 + 2

    pill = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    pdraw = ImageDraw.Draw(pill)
    pdraw.rounded_rectangle(
        (0, 0, pill_w - 1, pill_h - 1),
        radius=pill_h // 2,
        fill=_COLOR_PILL_BG,
        outline=_COLOR_BORDER_SUBTLE,
        width=1,
    )
    _draw_centered_text(
        pdraw,
        ButtonRect(0, 0, pill_w, pill_h),
        label_text,
        font,
        COLOR_TEXT_MUTED,
    )
    pill_x = gx1 + (gx2 - gx1 - pill_w) // 2
    pill_y = gy1 + 10
    _blend_rgba_patch(frame_bgr, pill, pill_x, pill_y)


def _draw_exit_hint(frame_bgr: np.ndarray) -> None:
    """Exibe instrução discreta de saída no canto superior esquerdo."""
    text = "Q ou ESC para sair"
    font = load_font(13, bold=False)
    temp_draw = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    tw, th = _measure_text(temp_draw, text, font)

    pad_x, pad_y = 12, 6
    pill_w = tw + pad_x * 2
    pill_h = th + pad_y * 2 + 2

    pill = Image.new("RGBA", (pill_w, pill_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pill)
    draw.rounded_rectangle(
        (0, 0, pill_w - 1, pill_h - 1),
        radius=10,
        fill=_COLOR_PILL_BG,
        outline=_COLOR_BORDER_SUBTLE,
        width=1,
    )
    _draw_centered_text(
        draw,
        ButtonRect(0, 0, pill_w, pill_h),
        text,
        font,
        COLOR_TEXT_MUTED,
    )
    _blend_rgba_patch(frame_bgr, pill, 16, 16)


def render_quality_panel(
    prediction: PredictionResult | None,
    panel_width: int = 296,
) -> Image.Image:
    """Renderiza o painel de qualidade em RGBA para posicionamento na lateral inferior."""
    width = max(230, panel_width)
    compact = width < 270
    pad_x = 14 if compact else 18
    pad_y = 12 if compact else 15

    header_font = load_font(11 if compact else 12, bold=True)
    status_font = load_font(16 if compact else 19, bold=True)
    pct_font = load_font(26 if compact else 30, bold=True)
    bar_label_font = load_font(12 if compact else 13, bold=False)
    bar_pct_font = load_font(12 if compact else 13, bold=True)

    scores = prediction.scores if prediction is not None else ()
    bar_row_height = 30 if compact else 34
    bars_section_height = (
        len(scores) * bar_row_height + (10 if scores else 0)
    )

    header_block_h = 84 if compact else 94
    height = pad_y * 2 + header_block_h + bars_section_height

    panel = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(panel)

    if prediction is None:
        accent = COLOR_UNCERTAIN
        verdict_text = "Aguardando maçã / Incerto"
        pct_text = "--.-%"
    else:
        accent = resolve_label_color(prediction.label, prediction.is_confident)
        verdict_text = format_classification_title(
            prediction.label,
            prediction.is_confident,
        )
        pct_text = f"{prediction.percentage:.1f}%"

    # Fundo escuro semitransparente com borda sutil
    draw.rounded_rectangle(
        (0, 0, width - 1, height - 1),
        radius=14,
        fill=COLOR_PANEL_BG,
        outline=_COLOR_BORDER_SUBTLE,
        width=1,
    )

    # Faixa superior de destaque respeitando os cantos arredondados do cartão
    draw.rounded_rectangle(
        (14, 1, width - 15, 5),
        radius=2,
        fill=accent,
    )

    # Cabeçalho
    cursor_y = pad_y + 4
    draw.text(
        (pad_x, cursor_y),
        "Qualidade da Maçã",
        font=header_font,
        fill=COLOR_TEXT_MUTED,
    )
    cursor_y += 20 if compact else 22

    # Classificação principal em destaque
    # Ajusta fonte automaticamente caso "Aguardando maçã / Incerto" fique largo
    verdict_w, _ = _measure_text(draw, verdict_text, status_font)
    active_status_font = status_font
    if verdict_w > width - pad_x * 2:
        active_status_font = load_font(13 if compact else 15, bold=True)

    draw.text(
        (pad_x, cursor_y),
        verdict_text,
        font=active_status_font,
        fill=accent,
    )
    cursor_y += 24 if compact else 28

    # Porcentagem de qualidade em destaque
    draw.text(
        (pad_x, cursor_y),
        pct_text,
        font=pct_font,
        fill=COLOR_TEXT_PRIMARY,
    )
    cursor_y += 38 if compact else 42

    # Divisor e barras comparativas para cada classe (Boa / Ruim)
    if scores:
        draw.line(
            (pad_x, cursor_y, width - pad_x, cursor_y),
            fill=_COLOR_DIVIDER,
            width=1,
        )
        cursor_y += 10

        bar_total_w = width - pad_x * 2
        bar_h = 7 if compact else 8

        for score in scores:
            class_color = resolve_label_color(score.label, is_confident=True)
            pct_str = f"{score.percentage:.1f}%"

            draw.text(
                (pad_x, cursor_y),
                score.label,
                font=bar_label_font,
                fill=COLOR_TEXT_PRIMARY,
            )
            pct_w, _ = _measure_text(draw, pct_str, bar_pct_font)
            draw.text(
                (width - pad_x - pct_w, cursor_y),
                pct_str,
                font=bar_pct_font,
                fill=class_color,
            )

            track_y1 = cursor_y + (17 if compact else 19)
            track_y2 = track_y1 + bar_h
            draw.rounded_rectangle(
                (pad_x, track_y1, pad_x + bar_total_w, track_y2),
                radius=bar_h // 2,
                fill=COLOR_BAR_TRACK,
            )

            clamped = max(0.0, min(1.0, score.probability))
            fill_w = int(round(bar_total_w * clamped))
            if fill_w > 0:
                fill_w = max(fill_w, bar_h)
                fill_w = min(fill_w, bar_total_w)
                draw.rounded_rectangle(
                    (pad_x, track_y1, pad_x + fill_w, track_y2),
                    radius=bar_h // 2,
                    fill=class_color,
                )

            cursor_y += bar_row_height

    return panel


def render_realtime_overlay(
    frame_bgr: np.ndarray,
    prediction: PredictionResult | None,
    crop_box: tuple[int, int, int, int],
) -> np.ndarray:
    """Desenha guia de enquadramento, instrução de saída e painel na lateral inferior."""
    output = frame_bgr.copy()
    frame_h, frame_w = output.shape[:2]

    accent = (
        resolve_label_color(prediction.label, prediction.is_confident)
        if prediction is not None
        else COLOR_UNCERTAIN
    )

    _draw_framing_guide(output, crop_box, accent)
    _draw_exit_hint(output)

    margin = 16 if frame_w < 800 else 22
    panel_width = min(304, max(230, int(frame_w * 0.36)))
    panel = render_quality_panel(prediction, panel_width=panel_width)
    panel_w, panel_h = panel.size

    panel_x = max(margin, frame_w - panel_w - margin)
    panel_y = max(margin, frame_h - panel_h - margin)
    _blend_rgba_patch(output, panel, panel_x, panel_y)

    return output
