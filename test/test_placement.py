"""Where blocks of text go: near their spot, off the page's edge, off each other."""
import pytest

from manga_translator.rendering import placement
from manga_translator.rendering.placement import EDGE_MARGIN, MAX_OVERLAP, Want, centred, page_bounds, place

WIDTH, HEIGHT = 800, 1000


def want(x, y, w=80, h=40, anchor=None):
    return Want(w, h, x, y, anchor or (x, y, w, h))


def overlap(a, b):
    across = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    down = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return across, down


def test_a_block_with_room_stays_on_its_spot():
    assert place(want(300, 400), [], WIDTH, HEIGHT) == (300, 400, 80, 40)


@pytest.mark.parametrize('x, y, expected', [
    (-30, 400, (EDGE_MARGIN, 400)),
    (790, 400, (WIDTH - EDGE_MARGIN - 80, 400)),
    (300, -10, (300, EDGE_MARGIN)),
    (300, 990, (300, HEIGHT - EDGE_MARGIN - 40)),
    (-30, -30, (EDGE_MARGIN, EDGE_MARGIN)),
])
def test_a_block_keeps_off_the_page_edge(x, y, expected):
    assert place(want(x, y), [], WIDTH, HEIGHT)[:2] == expected


def test_a_block_moves_the_least_it_can_to_clear_another():
    taken = [(100, 100, 100, 50)]
    # Out of the way: down to y 145 (35 away), right to x 195 (45), up to y 65 (45), left to x 25 (125)
    assert place(want(150, 110), taken, WIDTH, HEIGHT) == (150, 145, 80, 40)


def test_a_block_may_overlap_another_by_five_pixels():
    taken = [(100, 100, 100, 50)]
    rect = place(want(195, 120), taken, WIDTH, HEIGHT)
    assert rect == (195, 120, 80, 40)
    assert overlap(rect, taken[0])[0] == MAX_OVERLAP


def test_a_block_clears_several_others():
    taken = [(100, 100, 100, 50), (150, 140, 120, 60)]
    rect = place(want(150, 110), taken, WIDTH, HEIGHT)
    for other in taken:
        across, down = overlap(rect, other)
        assert across <= MAX_OVERLAP or down <= MAX_OVERLAP


def test_a_block_in_a_crowd_stays_by_its_text_and_overlaps_the_least():
    taken = [(0, 0, 400, 300)]
    # The free spots (below or right of the big block) are far from the text, which the block must still touch
    assert place(want(100, 100, 50, 20), taken, WIDTH, HEIGHT) == (100, 100, 50, 20)


def test_a_block_clears_others_without_leaving_its_text():
    taken = [(100, 100, 100, 50)]
    anchor = (190, 100, 60, 40)
    rect = place(want(150, 110, anchor=anchor), taken, WIDTH, HEIGHT)
    assert rect != (150, 145, 80, 40)   # the nearest free spot, but off its text
    across, down = overlap(rect, anchor)
    assert across > 0 and down > 0
    across, down = overlap(rect, taken[0])
    assert across <= MAX_OVERLAP or down <= MAX_OVERLAP


def test_a_block_wider_than_the_page_starts_at_the_margin():
    assert place(want(100, 100, w=900), [], WIDTH, HEIGHT)[0] == EDGE_MARGIN


def test_page_bounds_leave_the_margin_on_each_side():
    assert page_bounds(WIDTH, HEIGHT) == (EDGE_MARGIN, EDGE_MARGIN, WIDTH - 2 * EDGE_MARGIN, HEIGHT - 2 * EDGE_MARGIN)


def test_a_block_is_centred_on_its_text_and_moved_into_its_frame():
    assert centred(40, 20, (100, 100), (0, 0, 500, 500)) == (80, 90)
    assert centred(40, 20, (100, 100), (90, 0, 500, 500)) == (90, 90)
    assert centred(40, 20, (100, 100), (0, 0, 110, 500)) == (70, 90)


def test_the_constants_are_the_agreed_five_pixels():
    assert (placement.EDGE_MARGIN, placement.MAX_OVERLAP) == (5, 5)
