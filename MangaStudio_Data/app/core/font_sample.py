"""Font Size Preview: one page showing the translation font at many sizes, drawn the way the renderer draws it.

A font size here is what the renderer means by one: the font's em, in pixels of the page. The renderer draws with
FreeType; this draws with Qt from the same font files, in the same fallback order, with the same outline, so the
sizes and the look match without starting the backend (importing it takes about 20 seconds). It is a sample, not a
copy of a render:
- With only a text colour set, the real outline takes the colour found on the page; the sample assumes a speech
  bubble: white around dark text, black around light text.
- A character none of the fonts has: Qt draws it in a system font, the renderer draws the last fallback's blank.
"""

import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

LADDER = (10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80, 96, 112, 128)
DEFAULT_PAGE = (2012, 2880)
MIN_PAGE, MAX_PAGE = 100, 8000           # 8000 x 8000 is already a 256 MB image, drawn on the GUI thread
FALLBACK_FONTS = ('Arial-Unicode-Regular.ttf', 'msyh.ttc', 'msgothic.ttc')  # the renderer's own, in its order
ENG_RENDERERS = ('manga2eng', 'manga2eng_pillow')
ENG_RENDER_FONT = 'comic shanns 2.ttf'  # what those renderers use when no font is chosen
AUTO_MINIMUM = -1                        # Min. Font Size -1: the renderer picks one from the page
CLOSE_COLORS = 30                        # rendering.fg_bg_compare: an outline this close to the text is replaced
BORDER_SHARE = 0.07                      # the renderer's outline: max(int(0.07 * size), 1) pixels
MARGIN_SHARE = 0.04                      # of the page's shorter side
LABEL_SHARE = 1 / 250                    # label size, of width + height
ROW_SHARE = 1.6                          # a row's height, of its font size
PAPERS = {'white': '#ffffff', 'tone': '#9a9a9a'}
LABEL_COLOR, ACCENT_COLOR = '#333333', '#d9480f'
SAMPLE_TEXTS = {'THA': 'สวัสดีครับ ภาษาไทย ทดสอบ 0123456789'}
DEFAULT_SAMPLE = 'The quick brown fox jumps over the lazy dog! 0123'
_HEX = re.compile(r'^[0-9a-fA-F]{6}$')

Rgb = Tuple[int, int, int]


@dataclass(frozen=True)
class SampleStyle:
    """How the job's settings draw text."""
    font_paths: Tuple[str, ...]   # the chosen font first, then the fallbacks
    label_paths: Tuple[str, ...]  # fonts for the page's own labels
    fg: Rgb
    outline: Rgb
    bordered: bool
    minimum: Optional[int]        # Min. Font Size; None or -1 picks one from the page
    override: Optional[int]       # Font Size (Override); None or 0 is off
    font_label: str


@dataclass(frozen=True)
class Page:
    width: int
    height: int
    text: str
    paper: str  # a key of PAPERS


@dataclass(frozen=True)
class Marker:
    size: int
    label: str


@dataclass(frozen=True)
class Row:
    size: int
    top: int
    height: int
    marker: str = ''


# --- Rules ---

def auto_minimum(width: int, height: int) -> int:
    """The renderer's Min. Font Size -1 on a width by height page."""
    return round((width + height) / 200)


def border_width(size: int, bordered: bool) -> int:
    """How far the outline reaches past the letters, in pixels, as the renderer strokes it."""
    return max(int(BORDER_SHARE * size), 1) if bordered else 0


def _hex(text: str) -> Optional[Rgb]:
    text = text.strip().lstrip('#')
    return tuple(int(text[i:i + 2], 16) for i in (0, 2, 4)) if _HEX.match(text) else None


def color_difference(rgb1: Rgb, rgb2: Rgb) -> float:
    """The renderer's colour distance (utils.generic2.color_difference): CIE76 on OpenCV's 8-bit Lab."""
    import cv2
    import numpy as np

    lab = [cv2.cvtColor(np.array(c, dtype=np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2LAB).astype(np.float32)
           for c in (rgb1, rgb2)]
    diff = lab[0] - lab[1]
    diff[..., 0] *= 0.392
    return float(np.linalg.norm(diff, axis=2).item())


def parse_colors(text) -> Tuple[Rgb, Rgb]:
    """Font Color as RRGGBB or RRGGBB:RRGGBB, and the outline the renderer would draw around it.

    Without an outline colour: white around dark text, else black. An outline too close to the text is replaced
    the same way, as the renderer does.
    """
    parts = str(text or '').split(':')
    fg = _hex(parts[0]) or (0, 0, 0)
    outline = _hex(parts[1]) if len(parts) > 1 else None
    if outline is None or color_difference(fg, outline) < CLOSE_COLORS:
        outline = (255, 255, 255) if sum(fg) / 3 <= 127 else (0, 0, 0)
    return fg, outline


def _int(value) -> Optional[int]:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def valid_page(value) -> Tuple[int, int]:
    """A saved page size, or the default when it is not two numbers in range."""
    try:
        width, height = (int(v) for v in value)
    except (TypeError, ValueError):
        return DEFAULT_PAGE
    if all(MIN_PAGE <= v <= MAX_PAGE for v in (width, height)):
        return width, height
    return DEFAULT_PAGE


def sample_text(target_lang: Optional[str]) -> str:
    return SAMPLE_TEXTS.get(str(target_lang or ''), DEFAULT_SAMPLE)


def style_from_settings(settings: Dict, font_map: Dict[str, str], fonts_dir: str) -> SampleStyle:
    """The style a job with these settings renders in: its font as the backend gets it, colours, outline, sizes."""
    name = str(settings.get('font_family') or '')
    chosen = font_map.get(name)
    if not chosen and settings.get('renderer') in ENG_RENDERERS:
        chosen = os.path.join(fonts_dir, ENG_RENDER_FONT)
    fallbacks = tuple(os.path.join(fonts_dir, f) for f in FALLBACK_FONTS)
    fg, outline = parse_colors(settings.get('font_color'))
    minimum = _int(settings.get('font_size_minimum'))
    return SampleStyle(
        font_paths=((chosen,) if chosen else ()) + fallbacks, label_paths=fallbacks, fg=fg, outline=outline,
        bordered=not settings.get('disable_font_border'),
        minimum=AUTO_MINIMUM if minimum is None else minimum, override=_int(settings.get('font_size')),
        font_label=os.path.basename(chosen) if chosen else f'{name or "default"} → {FALLBACK_FONTS[0]}')


def markers(style: SampleStyle, width: int, height: int) -> List[Marker]:
    """The sizes the settings name, to point out on the page."""
    marks = []
    if style.minimum is None or style.minimum == AUTO_MINIMUM:
        marks.append(Marker(auto_minimum(width, height), 'Min. Font Size (auto)'))
    elif style.minimum > 0:
        marks.append(Marker(style.minimum, 'Min. Font Size'))
    if style.override and style.override > 0:
        marks.append(Marker(style.override, 'Font Size (Override)'))
    return marks


# --- Layout ---

def page_margin(width: int, height: int) -> int:
    return max(8, round(min(width, height) * MARGIN_SHARE))


def label_size(width: int, height: int) -> int:
    return max(10, round((width + height) * LABEL_SHARE))


def _header_height(label_px: int) -> int:
    return round(label_px * 3.2)


def plan_rows(width: int, height: int, marks: Sequence[Marker]) -> List[Row]:
    """One row per size, smallest first, that fit between the header and the bottom margin.

    When they do not all fit, the biggest sizes go first; the sizes the settings name stay as long as they can.
    """
    margin, label_px = page_margin(width, height), label_size(width, height)
    top = margin + _header_height(label_px)
    room = height - margin - top
    named: Dict[int, List[str]] = {}
    for mark in marks:
        if mark.size > 0:
            named.setdefault(mark.size, []).append(mark.label)

    def row_height(size: int) -> int:
        return max(round(size * ROW_SHARE), round(label_px * (2.6 if size in named else 1.4)))

    sizes = sorted(set(LADDER) | set(named))
    while sizes and sum(map(row_height, sizes)) > room:
        plain = [s for s in sizes if s not in named]
        sizes.remove(max(plain) if plain else max(sizes))
    rows = []
    for size in sizes:
        rows.append(Row(size, top, row_height(size), ' · '.join(named.get(size, []))))
        top += row_height(size)
    return rows


# --- Drawing (Qt) ---

_loaded: Dict[str, Optional[str]] = {}


def font_families(paths: Iterable[str]) -> List[str]:
    """The Qt family names of these font files, loading each once; files that will not load are left out."""
    from PySide6.QtGui import QFontDatabase

    families = []
    for path in paths:
        if path not in _loaded:
            font_id = QFontDatabase.addApplicationFont(path) if os.path.isfile(path) else -1
            names = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
            _loaded[path] = names[0] if names else None
        if _loaded[path]:
            families.append(_loaded[path])
    return families


def _font(families: List[str], pixels: int):
    from PySide6.QtGui import QFont

    font = QFont()
    if families:
        font.setFamilies(families)
    font.setPixelSize(max(1, pixels))
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def render_page(style: SampleStyle, page: Page):
    """The sample page as a QImage of exactly page.width by page.height pixels; MemoryError when Qt cannot make one."""
    from PySide6.QtGui import QColor, QImage, QPainter

    image = QImage(page.width, page.height, QImage.Format.Format_RGB32)
    if image.isNull():
        raise MemoryError(f'no memory for a {page.width} x {page.height} page')
    image.fill(QColor(PAPERS.get(page.paper, PAPERS['white'])))
    painter = QPainter(image)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        _draw(painter, style, page)
    finally:
        painter.end()
    return image


def _draw(painter, style: SampleStyle, page: Page) -> None:
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QFontMetricsF

    width, height = page.width, page.height
    margin, label_px = page_margin(width, height), label_size(width, height)
    painter.setClipRect(QRectF(margin, margin, width - 2 * margin, height - 2 * margin))
    label_families = font_families(style.label_paths)
    label_font, small_font = _font(label_families, label_px), _font(label_families, round(label_px * 0.8))
    rows = plan_rows(width, height, markers(style, width, height))

    painter.setFont(label_font)
    painter.setPen(QColor(LABEL_COLOR))
    outline = f'outline {BORDER_SHARE:.0%} of the size' if style.bordered else 'no outline (Disable Font Border)'
    painter.drawText(margin, margin + label_px, f'{style.font_label}  ·  page {width} × {height} px  ·  {outline}')
    painter.drawText(margin, margin + round(label_px * 2.3), 'Font Size = pixels of the page')

    label_metrics = QFontMetricsF(label_font)
    column = max([label_metrics.horizontalAdvance(f'{row.size} px') for row in rows]
                 + [QFontMetricsF(small_font).horizontalAdvance(row.marker) for row in rows], default=0)
    text_x = margin + column + label_px * 1.5
    families = font_families(style.font_paths)
    for row in rows:
        _draw_label(painter, row, margin, label_px, label_font, small_font)
        _draw_text(painter, style, families, row, page.text, text_x)


def _draw_label(painter, row: Row, margin: int, label_px: int, label_font, small_font) -> None:
    from PySide6.QtGui import QColor

    baseline = row.top + (row.height + label_px) / 2 - (label_px * 0.6 if row.marker else 0)
    painter.setFont(label_font)
    painter.setPen(QColor(ACCENT_COLOR if row.marker else LABEL_COLOR))
    painter.drawText(round(margin), round(baseline), f'{row.size} px')
    if row.marker:
        painter.setFont(small_font)
        painter.drawText(round(margin), round(baseline + label_px * 1.2), row.marker)


def _draw_text(painter, style: SampleStyle, families: List[str], row: Row, text: str, x: float) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QFontMetricsF, QPainterPath, QPen

    font = _font(families, row.size)
    metrics = QFontMetricsF(font)
    baseline = row.top + (row.height - metrics.ascent() - metrics.descent()) / 2 + metrics.ascent()
    path = QPainterPath()
    path.addText(QPointF(x, baseline), font, text)
    border = border_width(row.size, style.bordered)
    if border:  # a pen twice as wide as the outline, under the letters: it shows `border` pixels past them
        pen = QPen(QColor(*style.outline), 2 * border, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                   Qt.PenJoinStyle.RoundJoin)
        painter.strokePath(path, pen)
    painter.fillPath(path, QColor(*style.fg))
