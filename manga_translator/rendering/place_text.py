"""Set a horizontal translation where vertical source text was.

OCR and cleaning already know where the source text sat. Its translation goes there: centred on the centre of the
text that was cleaned away, in a frame as tall as the white box or balloon around it allows (the page, if there is
no box) and wider than the source text by its column count: twice as wide for one column, half as wide again for
two, WIDTH_OVERFLOW wider from three on. The block is wrapped to the frame's shape. Without this, a translation set
in place of a tall narrow column grows to the right, past its box and over its neighbours.

The font shrinks from the source text's size to the minimum size until the block fits its frame. When it does not
fit even at the minimum size, the frame grows by GROW_FIRST, then by GROW_STEP more each try, until it does; when the
whole page is too small, the font shrinks below the minimum size. A block keeps placement.EDGE_MARGIN off the page's
edge, and blocks move so as to overlap each other by placement.MAX_OVERLAP at most (see placement).

Words break in one of two ways (the render option no_hyphenation picks):
- hyphenate: lines are filled, and a word that runs past the end of a line is cut with a hyphen between syllables
  (between letters, for a language with no hyphenation dictionary); a word with no syllable break stays whole;
- no hyphenation: lines break at spaces (and after a hyphen already in a word).
"""

import functools
import itertools
import math
import re
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import placement, text_render
from .placement import Rect
from ..utils import TextBlock, get_logger
from ..utils.paper_box import Box, PaperMap, find_box, paper_map

COLUMN_WIDTH = {1: 2.0, 2: 1.5}  # the frame's width for source text in this many columns, per source width
WIDTH_OVERFLOW = 0.10     # from three columns on, the translation may be this much wider than the source text
SAME_COLUMN = 0.5         # lines that overlap across by this share of the narrower one are pieces of one column
GROW_FIRST = 0.10         # a frame too small even at the minimum font size first grows by this share of its size
GROW_STEP = 0.05          # then by this much more each try
PADDING = 0.06            # room kept free inside a box on each side, as a share of its width and height
INSIDE_COVER = 0.97       # a rectangle must lie on the box's paper this much to be inside it (balloons are round)
SHRINK_STEP = 0.95        # how much a rectangle or a font size shrinks per try
MIN_SHRINK = 0.4          # the smallest share of a box its usable rectangle may have
WIDTH_STEP = 1.05         # candidate line widths grow by this factor
MIN_PART = 2              # a word cut between letters keeps at least this many letters on each line
MAX_ANGLE = 3             # degrees: rotated text keeps the old layout, which turns the text with it
NO_SPACE_TEXT = re.compile(f'[{text_render.NO_SPACE_SCRIPT}]')
WORD_CORE = re.compile(r'^(\W*)(.*?)\W*$', re.S)  # punctuation before a word, the word, punctuation after

logger = get_logger('render')

Cuts = Callable[[str], Sequence[int]]  # where a word may be cut: the lengths of the first parts, shortest first


@dataclass(frozen=True)
class Layout:
    size: int                   # font size
    wrap: int                   # the line width the text was wrapped at
    lines: Tuple[str, ...]
    widths: Tuple[int, ...]
    w: int                      # the block's width and height
    h: int


@dataclass(frozen=True)
class Block:
    """A translation laid out and drawn, waiting for its place on the page."""
    region: TextBlock
    canvas: np.ndarray          # RGBA, cropped to the text and its outline
    want: placement.Want
    grown: bool                 # whether its frame had to grow past the starting one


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


def column_count(region: TextBlock) -> int:
    """How many columns the source text has: pieces of one column stacked one above the other count once."""
    lines = np.asarray(region.lines)
    if lines.size == 0:
        return 1
    spans = sorted(zip(lines[:, :, 0].min(axis=1), lines[:, :, 0].max(axis=1)))
    columns: List[Tuple[float, float]] = []
    for left, right in spans:
        if columns:
            c_left, c_right = columns[-1]
            if min(right, c_right) - max(left, c_left) >= SAME_COLUMN * min(right - left, c_right - c_left):
                columns[-1] = (min(left, c_left), max(right, c_right))
                continue
        columns.append((left, right))
    return len(columns)


def width_factor(region: TextBlock) -> float:
    """How much wider than the source text its translation's frame starts."""
    return COLUMN_WIDTH.get(column_count(region), 1 + WIDTH_OVERFLOW)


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


def _within(rect: Rect, bounds: Rect) -> Rect:
    """The part of rect inside bounds (bounds itself if they do not meet)."""
    x1, y1 = max(rect[0], bounds[0]), max(rect[1], bounds[1])
    x2 = min(rect[0] + rect[2], bounds[0] + bounds[2])
    y2 = min(rect[1] + rect[3], bounds[1] + bounds[3])
    return (x1, y1, x2 - x1, y2 - y1) if x2 > x1 and y2 > y1 else bounds


def cap_rect(paper: PaperMap, region: TextBlock) -> Rect:
    """The translation's starting frame.

    The source text's width times width_factor, and as tall as the box around it allows (the page, less its edge
    margin, if there is no box), moved sideways as little as needed to stay in the box.
    """
    height, width = paper.labels.shape
    page = placement.page_bounds(width, height)
    box = find_box(paper, region.xyxy)
    if box is None:
        bx, by, bw, bh = page
    else:  # a balloon too round or uneven for a centred rectangle: its bounding box, padded
        bx, by, bw, bh = _within(usable_rect(paper, box) or _padded(box), page)
    x1, _, x2, _ = (float(v) for v in region.xyxy)
    window = min(bw, max(1, int(round((x2 - x1) * width_factor(region)))))
    left = min(max(int(round((x1 + x2) / 2 - window / 2)), bx), bx + bw - window)
    return left, by, window, bh


def _tokens(text: str) -> List[Tuple[str, bool]]:
    """The pieces a line may break between, each with whether a space comes before it.

    A hyphenated word is two pieces joined without a space: 'Kawano-san' is 'Kawano-' and 'san'.
    """
    return [(part, i == 0) for word in text.split() for i, part in enumerate(re.findall(r'[^-]*-+|[^-]+', word))]


def _letters(text: str) -> int:
    return sum(c.isalnum() for c in text)


def letter_cuts(token: str) -> List[int]:
    """Cuts between two letters that leave MIN_PART letters on each side."""
    return [k for k in range(1, len(token))
            if token[k - 1].isalnum() and token[k].isalnum()
            and _letters(token[:k]) >= MIN_PART and _letters(token[k:]) >= MIN_PART]


def syllable_cuts(hyphenator, token: str) -> List[int]:
    """Cuts between the syllables of the word in token, as hyphenator splits it; none if it does not."""
    lead, core = WORD_CORE.match(token).groups()
    try:
        syllables = hyphenator.syllables(core) if core else []
    except Exception:  # a word the dictionary chokes on stays whole
        return []
    if ''.join(syllables) != core:
        return []
    return [len(lead) + end for end in itertools.accumulate(len(s) for s in syllables[:-1])]


@functools.lru_cache(maxsize=None)
def word_cuts(lang: str) -> Cuts:
    """Where words may be cut in lang: between syllables if a hyphenation dictionary is at hand, else letters."""
    hyphenator = text_render.select_hyphenator(lang)
    if hyphenator is None:
        return letter_cuts
    return functools.lru_cache(maxsize=4096)(functools.partial(syllable_cuts, hyphenator))


def _cut(token: str, room: int, size: int, positions: Sequence[int]) -> int:
    """The longest first part of token, ending at one of positions, that fits in room followed by a hyphen; 0 if
    none does."""
    room -= text_render.get_string_width(size, '-')
    best = 0
    for k in positions:
        if text_render.get_string_width(size, token[:k]) > room:
            break
        best = k
    return best


def _rest_cuts(word: str, cuts: Sequence[int], done: int) -> List[int]:
    """The cuts left in word once its first done characters are set, counted from there; each leaves MIN_PART
    letters on the line it ends."""
    return [k - done for k in cuts if k > done and _letters(word[done:k]) >= MIN_PART]


def wrap_lines(text: str, size: int, width: int, hyphenate: bool, cuts: Cuts = letter_cuts) -> List[str]:
    """Break text into lines no wider than width where the words allow.

    hyphenate fills each line and cuts the word that runs past its end with a hyphen, where cuts allows (judged on
    the whole word, also for what is left of it after a cut). Without it, lines break between pieces only. A piece
    too wide for a line on its own, and with no cut that fits, is left whole, wider than width.
    """
    lines, line = [], ''
    for word, spaced in _tokens(text):
        token, done, allowed = word, 0, None
        joiner = ' ' if line and spaced else ''
        while True:
            if text_render.get_string_width(size, line + joiner + token) <= width:
                line += joiner + token
                break
            room = width - text_render.get_string_width(size, line + joiner)
            cut = 0
            if hyphenate:
                allowed = cuts(word) if allowed is None else allowed
                cut = _cut(token, room, size, _rest_cuts(word, allowed, done))
            if cut:
                lines.append(line + joiner + token[:cut] + '-')
                line, joiner, token, done = '', '', token[cut:], done + cut
            elif line:
                lines.append(line)
                line, joiner = '', ''
            else:
                line = token
                break
    return lines + [line] if line else lines


def measure(text: str, size: int, wrap: int, hyphenate: bool, line_spacing: Optional[float],
            bordered: bool, cuts: Cuts = letter_cuts) -> Layout:
    """The block the text makes: its lines, and its size with the border drawn around the letters."""
    lines = wrap_lines(text, size, wrap, hyphenate, cuts)
    widths = tuple(text_render.get_string_width(size, line) for line in lines)
    spacing = int(size * (line_spacing or 0.01))  # as draw_lines_horizontal spaces lines and sizes the border
    border = int(max(size * 0.07, 1)) if bordered else 0
    height = size * len(lines) + spacing * max(len(lines) - 1, 0) + 2 * border
    return Layout(size, wrap, tuple(lines), widths, max(widths, default=0) + 2 * border, height)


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


def _fitting(text: str, size: int, width: int, height: int, hyphenate: bool, line_spacing: Optional[float],
             bordered: bool, cuts: Cuts) -> List[Layout]:
    """The ways to wrap text at size into a block no larger than width by height."""
    if size * text_render.get_string_width(size, text.replace(' ', '')) > width * height:
        return []  # more letters than the frame can hold, however they are wrapped
    longest = max((text_render.get_string_width(size, token) for token, _ in _tokens(text)), default=0)
    if longest > width and not hyphenate:
        return []  # shrink or grow rather than break a word
    layouts = (measure(text, size, wrap, hyphenate, line_spacing, bordered, cuts)
               for wrap in _wraps(min(longest, width), width))
    return [layout for layout in layouts if 0 < layout.w <= width and 0 < layout.h <= height]


def _shape_distance(layout: Layout, aspect: float) -> float:
    return abs(math.log(layout.w / layout.h / aspect))


def _outside(layout: Layout, frame: Rect) -> int:
    """How much of the block lies outside frame, by area, when it sits inside it as far as it can."""
    return layout.w * layout.h - min(layout.w, frame[2]) * min(layout.h, frame[3])


def choose_layout(text: str, start: int, minimum: int, cap: Rect, aspect: float, hyphenate: bool,
                  line_spacing: Optional[float], bordered: bool = True,
                  cuts: Cuts = letter_cuts) -> Optional[Layout]:
    """The largest font size from start down to minimum whose block fits the cap, wrapped to the shape closest to
    aspect; None if it does not fit even at minimum."""
    for size in _font_sizes(start, minimum):
        fitting = _fitting(text, size, cap[2], cap[3], hyphenate, line_spacing, bordered, cuts)
        if fitting:
            return min(fitting, key=lambda layout: _shape_distance(layout, aspect))
    return None


def grow_frame(frame: Rect, share: float, bounds: Rect) -> Rect:
    """frame, its width and height grown by share around its centre, no larger than bounds and moved inside them."""
    x, y, w, h = frame
    bx, by, bw, bh = bounds
    gw, gh = min(bw, int(round(w * (1 + share)))), min(bh, int(round(h * (1 + share))))
    left = min(max(int(round(x + w / 2 - gw / 2)), bx), bx + bw - gw)
    top = min(max(int(round(y + h / 2 - gh / 2)), by), by + bh - gh)
    return left, top, gw, gh


def _least_outside(layouts: List[Layout], frame: Rect, aspect: float) -> Layout:
    return min(layouts, key=lambda layout: (_outside(layout, frame), _shape_distance(layout, aspect)))


def grown_layout(text: str, size: int, frame: Rect, bounds: Rect, aspect: float, hyphenate: bool,
                 line_spacing: Optional[float], bordered: bool = True,
                 cuts: Cuts = letter_cuts) -> Optional[Tuple[Layout, Rect]]:
    """The block at size in the first grown frame it fits, and that frame; None if it fits none up to bounds.

    The frame grows by GROW_FIRST, then GROW_STEP more each try. Of the ways to wrap the text in it, the one that
    sticks out of the starting frame least wins, so that the text runs over its box no more than it must.
    """
    ink = size * text_render.get_string_width(size, text.replace(' ', ''))
    longest = max((text_render.get_string_width(size, token) for token, _ in _tokens(text)), default=0)
    tried = None
    for step in itertools.count():
        grown = grow_frame(frame, GROW_FIRST + step * GROW_STEP, bounds)
        if grown[2:] == tried:
            continue  # a frame a few pixels across grows less than a pixel a step
        tried = grown[2:]
        # Quick checks first: a frame that cannot hold the letters, or the longest word whole, is not worth wrapping
        if ink <= grown[2] * grown[3] and (hyphenate or longest <= grown[2]):
            fitting = _fitting(text, size, grown[2], grown[3], hyphenate, line_spacing, bordered, cuts)
            if fitting:
                return _least_outside(fitting, frame, aspect), grown
        if grown[2] >= bounds[2] and grown[3] >= bounds[3]:
            return None


def shrunk_layout(text: str, minimum: int, frame: Rect, bounds: Rect, aspect: float, hyphenate: bool,
                  line_spacing: Optional[float], bordered: bool = True, cuts: Cuts = letter_cuts) -> Layout:
    """The block below the minimum font size, the largest that fits bounds; at size 1, words cut, if none does."""
    for size in _font_sizes(minimum, 1)[1:]:
        fitting = _fitting(text, size, bounds[2], bounds[3], hyphenate, line_spacing, bordered, cuts)
        if fitting:
            return _least_outside(fitting, frame, aspect)
    return measure(text, 1, bounds[2], True, line_spacing, bordered)


def fit_layout(text: str, start: int, minimum: int, frame: Rect, bounds: Rect, aspect: float, hyphenate: bool,
               line_spacing: Optional[float], bordered: bool = True,
               cuts: Cuts = letter_cuts) -> Tuple[Layout, Rect, bool]:
    """The block's layout, the frame it fits in, and whether that frame had to grow past the starting one."""
    layout = choose_layout(text, start, minimum, frame, aspect, hyphenate, line_spacing, bordered, cuts)
    if layout is not None:
        return layout, frame, False
    grown = grown_layout(text, minimum, frame, bounds, aspect, hyphenate, line_spacing, bordered, cuts)
    if grown is not None:
        layout, bigger = grown
        logger.info(f'"{text[:40]}" does not fit its box at font size {minimum}; it runs over it')
        return layout, bigger, True
    layout = shrunk_layout(text, minimum, frame, bounds, aspect, hyphenate, line_spacing, bordered, cuts)
    logger.warning(f'"{text[:40]}" does not fit the page at font size {minimum}; set at size {layout.size}')
    return layout, bounds, True


def _text(region: TextBlock) -> str:
    return text_render.compact_special_symbols(region.get_translation_for_rendering())


def _prepare(region: TextBlock, text: str, paper: PaperMap, bounds: Rect, start: int, minimum: int,
             hyphenate: bool, line_spacing: Optional[float], fg_bg: Tuple) -> Optional[Block]:
    """Lay out and draw the region's translation, and say where it would like to go; None if it cannot be drawn."""
    x1, y1, x2, y2 = (float(v) for v in region.xyxy)
    aspect = max(x2 - x1, 1.0) * width_factor(region) / max(y2 - y1, 1.0)
    fg, bg = fg_bg
    cuts = word_cuts(region.target_lang) if hyphenate else letter_cuts
    layout, frame, grown = fit_layout(text, start, minimum, cap_rect(paper, region), bounds, aspect, hyphenate,
                                      line_spacing, bg is not None, cuts)
    alignment = region._alignment if region._alignment in ('left', 'center', 'right') else 'center'
    canvas = text_render.draw_lines_horizontal(layout.size, list(layout.lines), list(layout.widths), alignment,
                                               region.direction == 'hl', fg, bg, line_spacing)
    if canvas is None or canvas.size == 0:
        return None
    ch, cw = canvas.shape[:2]
    x, y = placement.centred(cw, ch, ((x1 + x2) / 2, (y1 + y2) / 2), frame)
    anchor = (int(x1), int(y1), max(1, int(x2 - x1)), max(1, int(y2 - y1)))
    return Block(region, canvas, placement.Want(cw, ch, x, y, anchor), grown)


def _paste(img: np.ndarray, canvas: np.ndarray, rect: Rect) -> Rect:
    """Blend an RGBA canvas into img with its top-left corner at rect's; return the part drawn."""
    left, top = max(0, rect[0]), max(0, rect[1])
    cw, ch = min(canvas.shape[1], img.shape[1] - left), min(canvas.shape[0], img.shape[0] - top)
    if cw <= 0 or ch <= 0:  # a page too small for its edge margin
        return left, top, 0, 0
    alpha = canvas[:ch, :cw, 3:4].astype(np.float32) / 255.0
    target = img[top:top + ch, left:left + cw].astype(np.float32)
    blended = np.clip(target * (1 - alpha) + canvas[:ch, :cw, :3] * alpha, 0, 255)
    img[top:top + ch, left:left + cw] = blended.astype(img.dtype)
    return left, top, cw, ch


def _placing_order(blocks: List[Block]) -> List[Block]:
    """Blocks that fit their box first, as they come (they rarely need to move); then the ones that run over,
    largest first, since they are the hardest to place."""
    fitted = [b for b in blocks if not b.grown]
    grown = sorted((b for b in blocks if b.grown), key=lambda b: -b.want.w * b.want.h)
    return fitted + grown


def _text_rect(region: TextBlock) -> Rect:
    x1, y1, x2, y2 = (int(v) for v in region.xyxy)
    return x1, y1, max(1, x2 - x1), max(1, y2 - y1)


def drawn_rect(region: TextBlock, dst_points: np.ndarray) -> Rect:
    """Where the default renderer may draw a region it sets into dst_points: those and the source text both."""
    x, y, w, h = cv2.boundingRect(np.asarray(dst_points).reshape(-1, 2).astype(np.int32))
    tx, ty, tw, th = _text_rect(region)
    x1, y1 = min(x, tx), min(y, ty)
    return x1, y1, max(x + w, tx + tw) - x1, max(y + h, ty + th) - y1


def render_in_place(img: np.ndarray, text_regions: List[TextBlock], font_size_fixed: Optional[int],
                    font_size_offset: int, font_size_minimum: int, hyphenate: bool, line_spacing: Optional[float],
                    disable_font_border: bool, render_mask: Optional[np.ndarray],
                    font_colors: Callable[[TextBlock], Tuple],
                    obstacles: Optional[Sequence[Rect]] = None) -> List[TextBlock]:
    """Draw into img the regions whose vertical source text is set horizontally; return the others, for the
    default renderer, with any of these it could not draw after them.

    font_colors(region) gives (fg, bg) as the default renderer picks them. font_size_minimum must be resolved
    (not -1). The blocks drawn here keep off obstacles: where the default renderer will draw the other regions
    (their source text, if not given).
    """
    chosen = [r for r in text_regions if handles(r)]
    if not chosen:
        return text_regions
    others = [r for r in text_regions if not any(r is c for c in chosen)]
    taken = list(obstacles) if obstacles is not None else [_text_rect(r) for r in others]
    paper = paper_map(img)  # before any text is drawn: the boxes are clean
    height, width = img.shape[:2]
    bounds = placement.page_bounds(width, height)
    blocks = []
    for region in chosen:
        text = _text(region)
        if not text.strip():
            continue
        start = font_size_fixed if font_size_fixed is not None else region.font_size + font_size_offset
        fg, bg = font_colors(region)
        block = _prepare(region, text, paper, bounds, max(start, font_size_minimum), font_size_minimum, hyphenate,
                         line_spacing, (fg, None if disable_font_border else bg))
        if block is None:
            logger.warning(f'"{text[:40]}" could not be drawn in place; the default renderer sets it')
            others.append(region)
            taken.append(_text_rect(region))
        else:
            blocks.append(block)
    for block in _placing_order(blocks):
        rect = placement.place(block.want, taken, width, height)
        taken.append(rect)
        x, y, w, h = _paste(img, block.canvas, rect)
        if render_mask is not None:
            render_mask[y:y + h, x:x + w] = 1
    return others
