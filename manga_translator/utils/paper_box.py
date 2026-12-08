"""Find the closed white box or balloon a piece of text sits in.

The paper of a box is one connected white area: the text inside is only islands in it, and the border closes it
off from the rest of the page. Text on art, on a dark box or on open page has no such box.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

WHITE_LEVEL = 200           # brighter than this (0-255) counts as paper
MAX_BOX_TO_TEXT_AREA = 12   # a white area this many times larger than the text is open page, not a box
MIN_TEXT_COVER = 0.8        # the box must hold this share of the text's bounding box


@dataclass(frozen=True)
class Box:
    label: int
    x: int
    y: int
    w: int
    h: int


@dataclass(frozen=True)
class PaperMap:
    """The white areas of a page: a label per pixel (0 for not white) and each label's stats."""
    labels: np.ndarray
    stats: np.ndarray


def paper_map(img: np.ndarray) -> PaperMap:
    """The white areas of an RGB, RGBA or grey page."""
    pixels = img if img.dtype == np.uint8 else np.clip(img, 0, 255).astype(np.uint8)
    if pixels.ndim == 3:
        code = cv2.COLOR_RGBA2GRAY if pixels.shape[2] == 4 else cv2.COLOR_RGB2GRAY
        gray = cv2.cvtColor(pixels, code)
    else:
        gray = pixels
    _, labels, stats, _ = cv2.connectedComponentsWithStats((gray > WHITE_LEVEL).astype(np.uint8), connectivity=4)
    return PaperMap(labels, stats)


def _clipped(paper: PaperMap, xyxy: Sequence[float]) -> Tuple[int, int, int, int]:
    height, width = paper.labels.shape
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    return max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)


def paper_label(paper: PaperMap, xyxy: Sequence[float]) -> int:
    """The white area most of the white inside xyxy belongs to (0 if there is none)."""
    x1, y1, x2, y2 = _clipped(paper, xyxy)
    if x2 <= x1 or y2 <= y1:
        return 0
    inside = paper.labels[y1:y2, x1:x2]
    found = inside[inside > 0]
    return int(np.bincount(found).argmax()) if found.size else 0


def find_box(paper: PaperMap, xyxy: Sequence[float]) -> Optional[Box]:
    """The closed white area the text in xyxy sits in, or None."""
    label = paper_label(paper, xyxy)
    if label == 0:
        return None
    x1, y1, x2, y2 = _clipped(paper, xyxy)
    bx, by, bw, bh, area = (int(v) for v in paper.stats[label])
    text_area = (x2 - x1) * (y2 - y1)
    if area > MAX_BOX_TO_TEXT_AREA * text_area:
        return None
    cover_w = max(0, min(x2, bx + bw) - max(x1, bx))
    cover_h = max(0, min(y2, by + bh) - max(y1, by))
    if cover_w * cover_h < MIN_TEXT_COVER * text_area:
        return None
    return Box(label, bx, by, bw, bh)
