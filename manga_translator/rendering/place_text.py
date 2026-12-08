"""Set a horizontal translation where vertical source text was.

OCR and cleaning already know where the source text sat. Its translation goes there: centred on the centre of the
text that was cleaned away, in a block shaped as much like the source text as the words allow. The block may be up
to WIDTH_OVERFLOW wider than the source text and as tall as the white box or balloon around it allows (the page,
if there is no box). Without this, a translation set in place of a tall narrow column grows to the right, past
its box and over its neighbours.

Words break in one of two ways (the render option no_hyphenation picks):
- hyphenate: lines are filled, and a word that runs past the end of a line is cut there with a hyphen;
- no hyphenation: lines break at spaces (and after a hyphen already in a word); the font shrinks until the
  longest word fits.
"""

import math
import re
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from . import text_render
from ..utils import TextBlock, get_logger
from ..utils.paper_box import Box, PaperMap, find_box, paper_map

WIDTH_OVERFLOW = 0.10     # the translation may be this much wider than the source text
PADDING = 0.06            # room kept free inside a box on each side, as a share of its width and height
INSIDE_COVER = 0.97       # a rectangle must lie on the box's paper this much to be inside it (balloons are round)
SHRINK_STEP = 0.95        # how much a rectangle or a font size shrinks per try
MIN_SHRINK = 0.4          # the smallest share of a box its usable rectangle may have
WIDTH_STEP = 1.05         # candidate line widths grow by this factor
MIN_PART = 2              # a word cut across two lines keeps at least this many letters on each line
MAX_ANGLE = 3             # degrees: rotated text keeps the old layout, which turns the text with it
NO_SPACE_TEXT = re.compile(f'[{text_render.NO_SPACE_SCRIPT}]')

logger = get_logger('render')

Rect = Tuple[int, int, int, int]  # x, y, w, h


@dataclass(frozen=True)
class Layout:
    size: int                   # font size
    wrap: int                   # the line width the text was wrapped at
    lines: Tuple[str, ...]
    widths: Tuple[int, ...]
    w: int                      # the block's width and height
    h: int


def source_is_vertical(region: TextBlock) -> bool:
    """Whether the source text was set in columns, judged from its largest detected line."""
    lines = np.asarray(region.lines)
    if lines.size == 0:
        return region.aspect_ratio < 1
    widths = lines[:, :, 0].max(axis=1) - lines[:, :, 0].min(axis=1)
    heights = lines[:, :, 1].max(axis=1) - lines[:, :, 1].min(axis=1)
    largest = int(np.argmax(widths * heights))
    return widths[largest] < heights[largest]


def renders_horizontally(region: TextBlock) -> bool:
    forced = region._direction if region._direction != 'auto' else None
    if forced in ('vertical', 'v', 'vr'):
        return False
    return region.horizontal or forced in ('horizontal', 'h', 'hr')


def handles(region: TextBlock) -> bool:
    """Upright vertical source text set horizontally, in a language that puts spaces between words."""
    text = region.translation or ''
    return (renders_horizontally(region) and source_is_vertical(region) and abs(region.angle) < MAX_ANGLE
            and not any(text_render.is_right_to_left_char(c) for c in text) and not NO_SPACE_TEXT.search(text))


def usable_rect(paper: PaperMap, box: Box) -> Optional[Rect]:
    """The largest centred rectangle inside the box that stays on its paper, less padding."""
    inside = (paper.labels[box.y:box.y + box.h, box.x:box.x + box.w] == box.label).astype(np.uint8)
    integral = cv2.integral(inside)
    cx, cy = box.w / 2, box.h / 2
    scale = 1.0 - 2 * PADDING
    while scale >= MIN_SHRINK:
        w, h = int(box.w * scale), int(box.h * scale)
        x0, y0 = int(cx - w / 2), int(cy - h / 2)
        on_paper = integral[y0 + h, x0 + w] - integral[y0, x0 + w] - integral[y0 + h, x0] + integral[y0, x0]
        if w > 0 and h > 0 and on_paper >= INSIDE_COVER * w * h:
            return box.x + x0, box.y + y0, w, h
        scale *= SHRINK_STEP
    return None


def _padded(box: Box) -> Rect:
    pad_x, pad_y = int(box.w * PADDING), int(box.h * PADDING)
    return box.x + pad_x, box.y + pad_y, max(box.w - 2 * pad_x, 1), max(box.h - 2 * pad_y, 1)


def cap_rect(paper: PaperMap, region: TextBlock) -> Rect:
    """Where the translation may go.

    As wide as the source text plus WIDTH_OVERFLOW and as tall as the box around it allows (the page if there is
    no box), moved sideways as little as needed to stay in the box.
    """
    box = find_box(paper, region.xyxy)
    if box is None:
        height, width = paper.labels.shape
        bx, by, bw, bh = 0, 0, width, height
    else:  # a balloon too round or uneven for a centred rectangle: its bounding box, padded
        bx, by, bw, bh = usable_rect(paper, box) or _padded(box)
    x1, _, x2, _ = (float(v) for v in region.xyxy)
    window = min(bw, max(1, int(round((x2 - x1) * (1 + WIDTH_OVERFLOW)))))
    left = min(max(int(round((x1 + x2) / 2 - window / 2)), bx), bx + bw - window)
    return left, by, window, bh


def _tokens(text: str) -> List[Tuple[str, bool]]:
    """The pieces a line may break between, each with whether a space comes before it.

    A hyphenated word is two pieces joined without a space: 'Kawano-san' is 'Kawano-' and 'san'.
    """
    return [(part, i == 0) for word in text.split() for i, part in enumerate(re.findall(r'[^-]*-+|[^-]+', word))]


def _letters(text: str) -> int:
    return sum(c.isalnum() for c in text)


def _cut(token: str, room: int, size: int) -> int:
    """How many characters of token fit in room followed by a hyphen; 0 if no cut leaves MIN_PART letters a side."""
    room -= text_render.get_string_width(size, '-')
    best = 0
    for k in range(1, len(token)):
        if text_render.get_string_width(size, token[:k]) > room:
            break
        if (token[k - 1].isalnum() and token[k].isalnum()
                and _letters(token[:k]) >= MIN_PART and _letters(token[k:]) >= MIN_PART):
            best = k
    return best


def wrap_lines(text: str, size: int, width: int, hyphenate: bool) -> List[str]:
    """Break text into lines no wider than width where the words allow.

    hyphenate fills each line and cuts the word that runs past its end with a hyphen. Without it, lines break
    between pieces only. A piece too wide for a line on its own is left whole, wider than width.
    """
    lines, line = [], ''
    for token, spaced in _tokens(text):
        joiner = ' ' if line and spaced else ''
        while True:
            if text_render.get_string_width(size, line + joiner + token) <= width:
                line += joiner + token
                break
            room = width - text_render.get_string_width(size, line + joiner)
            cut = _cut(token, room, size) if hyphenate else 0
            if cut:
                lines.append(line + joiner + token[:cut] + '-')
                line, joiner, token = '', '', token[cut:]
            elif line:
                lines.append(line)
                line, joiner = '', ''
            else:
                line = token
                break
    return lines + [line] if line else lines


def measure(text: str, size: int, wrap: int, hyphenate: bool, line_spacing: Optional[float],
            bordered: bool) -> Layout:
    """The block the text makes: its lines, and its size with the border drawn around the letters."""
    lines = wrap_lines(text, size, wrap, hyphenate)
    widths = tuple(text_render.get_string_width(size, line) for line in lines)
    spacing = int(size * (line_spacing or 0.01))  # as draw_lines_horizontal spaces lines and sizes the border
    border = int(max(size * 0.07, 1)) if bordered else 0
    height = size * len(lines) + spacing * max(len(lines) - 1, 0) + 2 * border
    return Layout(size, wrap, tuple(lines), widths, max(widths, default=0) + 2 * border, height)


def _fits(layout: Layout, cap: Rect) -> bool:
    return 0 < layout.w <= cap[2] and 0 < layout.h <= cap[3]


def _wraps(narrowest: int, widest: int) -> Iterator[int]:
    wrap = narrowest
    while wrap < widest:
        yield wrap
        wrap = max(wrap + 1, int(wrap * WIDTH_STEP))
    yield widest


def _font_sizes(start: int, minimum: int) -> List[int]:
    sizes, size = [], max(start, minimum)
    while size > minimum:
        sizes.append(size)
        size = max(minimum, int(size * SHRINK_STEP))
    return sizes + [minimum]


def choose_layout(text: str, start: int, minimum: int, cap: Rect, aspect: float, hyphenate: bool,
                  line_spacing: Optional[float], bordered: bool = True) -> Layout:
    """The largest font size up to start whose block fits the cap, wrapped to the shape closest to aspect."""
    for size in _font_sizes(start, minimum):
        longest = max((text_render.get_string_width(size, token) for token, _ in _tokens(text)), default=0)
        if longest > cap[2] and not hyphenate:
            continue  # shrink rather than break a word
        wraps = _wraps(min(longest, cap[2]), cap[2])
        layouts = (measure(text, size, wrap, hyphenate, line_spacing, bordered) for wrap in wraps)
        fitting = [layout for layout in layouts if _fits(layout, cap)]
        if fitting:
            return min(fitting, key=lambda layout: abs(math.log(layout.w / layout.h / aspect)))
    logger.info(f'"{text[:40]}" does not fit its box even at font size {minimum}; it may run over')
    return measure(text, minimum, cap[2], True, line_spacing, bordered)  # the smallest size, words cut


def paste_at(img: np.ndarray, canvas: np.ndarray, center: Tuple[float, float], cap: Rect) -> Rect:
    """Blend an RGBA canvas into img centred on center, moved as little as needed to stay inside cap."""
    x, y, w, h = cap
    ch, cw = canvas.shape[:2]
    left = min(max(int(round(center[0] - cw / 2)), x), max(x, x + w - cw))
    top = min(max(int(round(center[1] - ch / 2)), y), max(y, y + h - ch))
    left, top = max(0, left), max(0, top)
    cw, ch = min(cw, img.shape[1] - left), min(ch, img.shape[0] - top)
    alpha = canvas[:ch, :cw, 3:4].astype(np.float32) / 255.0
    target = img[top:top + ch, left:left + cw].astype(np.float32)
    blended = np.clip(target * (1 - alpha) + canvas[:ch, :cw, :3] * alpha, 0, 255)
    img[top:top + ch, left:left + cw] = blended.astype(img.dtype)
    return left, top, cw, ch


def _render_one(img: np.ndarray, region: TextBlock, paper: PaperMap, start: int, minimum: int, hyphenate: bool,
                line_spacing: Optional[float], fg_bg: Tuple) -> Optional[Rect]:
    text = text_render.compact_special_symbols(region.get_translation_for_rendering())
    if not text.strip():
        return None
    x1, y1, x2, y2 = (float(v) for v in region.xyxy)
    aspect = max(x2 - x1, 1.0) / max(y2 - y1, 1.0)
    cap = cap_rect(paper, region)
    fg, bg = fg_bg
    layout = choose_layout(text, start, minimum, cap, aspect, hyphenate, line_spacing, bg is not None)
    alignment = region._alignment if region._alignment in ('left', 'center', 'right') else 'center'
    canvas = text_render.draw_lines_horizontal(layout.size, list(layout.lines), list(layout.widths), alignment,
                                               region.direction == 'hl', fg, bg, line_spacing)
    if canvas is None or canvas.size == 0:
        return None
    return paste_at(img, canvas, ((x1 + x2) / 2, (y1 + y2) / 2), cap)


def render_in_place(img: np.ndarray, text_regions: List[TextBlock], font_size_fixed: Optional[int],
                    font_size_offset: int, font_size_minimum: int, hyphenate: bool, line_spacing: Optional[float],
                    disable_font_border: bool, render_mask: Optional[np.ndarray],
                    font_colors: Callable[[TextBlock], Tuple]) -> List[TextBlock]:
    """Draw into img the regions whose vertical source text is set horizontally; return the others.

    font_colors(region) gives (fg, bg) as the default renderer picks them. font_size_minimum must be resolved
    (not -1).
    """
    chosen = [r for r in text_regions if handles(r)]
    if not chosen:
        return text_regions
    paper = paper_map(img)  # before any text is drawn: the boxes are clean
    for region in chosen:
        start = font_size_fixed if font_size_fixed is not None else region.font_size + font_size_offset
        fg, bg = font_colors(region)
        rect = _render_one(img, region, paper, max(start, font_size_minimum), font_size_minimum, hyphenate,
                           line_spacing, (fg, None if disable_font_border else bg))
        if rect is not None and render_mask is not None:
            x, y, w, h = rect
            render_mask[y:y + h, x:x + w] = 1
    return [r for r in text_regions if not any(r is c for c in chosen)]
