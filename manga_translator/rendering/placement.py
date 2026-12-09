"""Where blocks of text go on a page: near where they want to be, off the page's edge and off each other.

A block wants a spot (its top-left corner). It must stay EDGE_MARGIN inside the page. It moves as little as it can
so as to overlap the blocks placed before it, and the other text on the page, by MAX_OVERLAP at most: two blocks
that overlap by no more than that across or down count as apart. It must still overlap the text it stands for (its
anchor), so it is not pushed into another panel; when no such spot is free, it takes the one that overlaps the
least.
"""

from dataclasses import dataclass
from typing import Sequence, Tuple

import numpy as np

EDGE_MARGIN = 5     # pixels a block keeps free from the page's edge, outline included
MAX_OVERLAP = 5     # pixels two blocks may overlap by, across or down

Rect = Tuple[int, int, int, int]  # x, y, w, h


@dataclass(frozen=True)
class Want:
    w: int
    h: int
    x: int          # the top-left corner the block would like
    y: int
    anchor: Rect    # the text the block stands for: it must still overlap it


def page_bounds(width: int, height: int) -> Rect:
    """The part of a page blocks may cover: all of it but EDGE_MARGIN along each edge."""
    return EDGE_MARGIN, EDGE_MARGIN, max(1, width - 2 * EDGE_MARGIN), max(1, height - 2 * EDGE_MARGIN)


def centred(w: int, h: int, centre: Tuple[float, float], frame: Rect) -> Tuple[int, int]:
    """The top-left corner of a w by h block centred on centre, moved as little as needed to stay inside frame."""
    x, y, fw, fh = frame
    left = min(max(int(round(centre[0] - w / 2)), x), max(x, x + fw - w))
    top = min(max(int(round(centre[1] - h / 2)), y), max(y, y + fh - h))
    return left, top


def _overlap(start: np.ndarray, size: int, other_start: np.ndarray, other_size: np.ndarray) -> np.ndarray:
    """How far spans overlap along one axis; negative for a gap."""
    return np.minimum(start + size, other_start + other_size) - np.maximum(start, other_start)


def _positions(preferred: int, low: int, high: int, edges: np.ndarray) -> np.ndarray:
    """Where a block may stand along one axis: its own spot, the page's bounds, and up against each obstacle."""
    return np.unique(np.clip(np.concatenate(([preferred, low, high], edges)), low, high))


def _reachable(boxes: np.ndarray, want: Want, x0: int, y0: int) -> np.ndarray:
    """The boxes a block could touch: by its anchor (overlapping it) or on its own spot. The rest cannot matter."""
    ax, ay, aw, ah = want.anchor
    x1, y1 = min(ax - want.w, x0), min(ay - want.h, y0)
    x2, y2 = max(ax + aw + want.w, x0 + want.w), max(ay + ah + want.h, y0 + want.h)
    bx, by, bw, bh = boxes.T
    near = (_overlap(bx, bw, x1, x2 - x1) > 0) & (_overlap(by, bh, y1, y2 - y1) > 0)
    return boxes[near]


def place(want: Want, taken: Sequence[Rect], width: int, height: int) -> Rect:
    """Where on a width by height page the block goes, given the rectangles already taken."""
    low_x, low_y = EDGE_MARGIN, EDGE_MARGIN
    high_x = max(low_x, width - EDGE_MARGIN - want.w)
    high_y = max(low_y, height - EDGE_MARGIN - want.h)
    x0, y0 = min(max(want.x, low_x), high_x), min(max(want.y, low_y), high_y)
    ax, ay, aw, ah = want.anchor
    boxes = _reachable(np.asarray(taken, dtype=np.int64).reshape(-1, 4), want, x0, y0)
    bx, by, bw, bh = boxes.T

    # Up against each obstacle (overlapping it by MAX_OVERLAP), or just still on the anchor
    xs = _positions(x0, low_x, high_x, np.concatenate(
        (bx + bw - MAX_OVERLAP, bx - want.w + MAX_OVERLAP, [ax - want.w + 1, ax + aw - 1])))
    ys = _positions(y0, low_y, high_y, np.concatenate(
        (by + bh - MAX_OVERLAP, by - want.h + MAX_OVERLAP, [ay - want.h + 1, ay + ah - 1])))
    grid_x, grid_y = np.meshgrid(xs, ys)
    cand_x, cand_y = grid_x.ravel(), grid_y.ravel()
    at_own_spot = (cand_x == x0) & (cand_y == y0)   # where the text wants to be counts as by its anchor
    anchored = at_own_spot | ((_overlap(cand_x, want.w, ax, aw) > 0) & (_overlap(cand_y, want.h, ay, ah) > 0))
    cand_x, cand_y = cand_x[anchored], cand_y[anchored]

    across = _overlap(cand_x[:, None], want.w, bx[None, :], bw[None, :])
    down = _overlap(cand_y[:, None], want.h, by[None, :], bh[None, :])
    clash = ((across > MAX_OVERLAP) & (down > MAX_OVERLAP)).any(axis=1)
    covered = (np.maximum(across, 0) * np.maximum(down, 0)).sum(axis=1)
    distance = np.hypot(cand_x - x0, cand_y - y0)

    if (~clash).any():
        best = int(np.argmin(np.where(clash, np.inf, distance)))
    else:  # crowded: the spot that overlaps the least, the nearest of those
        best = int(np.lexsort((distance, covered))[0])
    return int(cand_x[best]), int(cand_y[best]), want.w, want.h
