"""Panel detection orders the speech bubbles; it must work with the installed OpenCV."""

import cv2
import numpy as np

from manga_translator.utils.panel import get_panels_from_array
from manga_translator.utils.sort import sort_regions
from manga_translator.utils.textblock import TextBlock


def two_panel_page() -> np.ndarray:
    """A white page with a right panel and a left panel, each with a thick black frame."""
    page = np.full((600, 800, 3), 255, np.uint8)
    cv2.rectangle(page, (420, 40), (760, 560), (0, 0, 0), 6)   # right panel: read first (manga)
    cv2.rectangle(page, (40, 40), (380, 560), (0, 0, 0), 6)    # left panel
    return page


def bubble(x: int, y: int) -> TextBlock:
    return TextBlock([[[x, y], [x + 40, y], [x + 40, y + 20], [x, y + 20]]], ['text'])


def test_panels_are_found_with_this_opencv():
    panels = get_panels_from_array(two_panel_page(), rtl=True)

    assert len(panels) == 2


def test_bubbles_are_read_panel_by_panel_right_to_left(caplog):
    page = two_panel_page()
    right_low, left_high = bubble(600, 400), bubble(200, 100)

    ordered = sort_regions([left_high, right_low], right_to_left=True, img=page)

    assert 'Panel detection failed' not in caplog.text
    assert ordered == [right_low, left_high]  # the whole right panel comes before the left one
