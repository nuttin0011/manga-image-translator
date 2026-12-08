"""Vertical source text set horizontally in place, and the steps it needs.

- paper_box finds the closed white box around text;
- textline_merge joins columns of one caption that sit in one box;
- compact_special_symbols keeps the spaces English needs;
- place_text wraps, sizes and places the translation where the source text was.
"""
import asyncio

import cv2
import numpy as np
import pytest

from manga_translator.rendering import dispatch as dispatch_rendering, place_text, text_render
from manga_translator.textline_merge import dispatch as dispatch_merge
from manga_translator.utils import Quadrilateral, TextBlock
from manga_translator.utils.paper_box import find_box, paper_map

GREY = 120
WHITE = 255
PAGE = (1000, 800)   # height, width


@pytest.fixture(autouse=True)
def default_font():
    text_render.set_font('')


def page_with_boxes(*boxes):
    """A grey page with white boxes framed in black: boxes are (x1, y1, x2, y2)."""
    img = np.full((*PAGE, 3), GREY, dtype=np.uint8)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), 6)
        img[y1 + 3:y2 - 2, x1 + 3:x2 - 2] = WHITE
    return img


def column(x1, y1, x2, y2, text='あいうえおかきくけこさしすせそ'):
    return Quadrilateral(np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]), text, 1.0)


def vertical_region(x1, y1, x2, y2, translation):
    region = TextBlock([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]], texts=['あ'], translation=translation,
                       font_size=40, target_lang='ENG')
    region.set_font_colors([0, 0, 0], [255, 255, 255])
    return region


# paper_box

def test_finds_the_box_around_text():
    paper = paper_map(page_with_boxes((100, 100, 300, 700)))
    box = find_box(paper, (150, 150, 250, 650))
    assert box is not None
    assert (box.x, box.y) == (103, 103)


def test_no_box_for_text_on_open_page():
    img = np.full((*PAGE, 3), WHITE, dtype=np.uint8)
    assert find_box(paper_map(img), (150, 150, 190, 300)) is None


def test_no_box_for_text_on_a_dark_area():
    img = np.full((*PAGE, 3), 30, dtype=np.uint8)
    assert find_box(paper_map(img), (150, 150, 250, 650)) is None


def test_paper_map_takes_a_float_image():
    img = page_with_boxes((100, 100, 300, 700)).astype(np.float64)
    assert find_box(paper_map(img), (150, 150, 250, 650)) is not None


# textline_merge

def merged_texts(lines, img=None):
    regions = asyncio.run(dispatch_merge(lines, PAGE[1], PAGE[0], img=img))
    return sorted(r.text for r in regions)


def test_two_columns_set_wide_apart_in_one_box_are_one_region():
    # Pitch 1.7 font sizes: further apart than split_text_region joins two lines
    right, left = column(560, 100, 600, 600, 'みぎ' * 6), column(492, 100, 532, 600, 'ひだり' * 4)
    assert len(merged_texts([right, left])) == 2
    img = page_with_boxes((460, 60, 640, 640))
    assert merged_texts([right, left], img) == ['みぎ' * 6 + 'ひだり' * 4]


def test_columns_in_two_boxes_stay_apart():
    right, left = column(560, 100, 600, 600), column(492, 100, 532, 600)
    img = page_with_boxes((546, 60, 640, 640), (440, 60, 540, 640))
    assert len(merged_texts([right, left], img)) == 2


def test_far_apart_columns_in_one_box_stay_apart():
    right, left = column(560, 100, 600, 600), column(200, 100, 240, 600)
    img = page_with_boxes((150, 60, 650, 640))
    assert len(merged_texts([right, left], img)) == 2


# compact_special_symbols

@pytest.mark.parametrize('text, expected', [
    ('mature, and somehow.', 'mature, and somehow.'),
    ('Sakurazaka. I started', 'Sakurazaka. I started'),
    ('Wait... what', 'Wait… what'),
    ('你好， 世界', '你好，世界'),
    ('你好, 世界', '你好,世界'),
    ('はい。 Yes', 'はい。Yes'),
    ('日本 English', '日本 English'),
])
def test_compact_special_symbols_keeps_english_spaces(text, expected):
    assert text_render.compact_special_symbols(text) == expected


# place_text: wrapping

def test_spaces_mode_keeps_words_whole():
    lines = place_text.wrap_lines('He was strikingly mature', 40, 150, hyphenate=False)
    assert ' '.join(lines) == 'He was strikingly mature'


def test_spaces_mode_breaks_after_a_hyphen_in_a_word():
    lines = place_text.wrap_lines('Kawano-san had', 40, 150, hyphenate=False)
    assert lines[0] == 'Kawano-'
    assert ''.join(lines).replace(' ', '') == 'Kawano-sanhad'


def test_hyphen_mode_fills_the_line_and_cuts_the_word():
    lines = place_text.wrap_lines('He was strikingly mature', 40, 150, hyphenate=True)
    assert any(line.endswith('-') for line in lines)
    assert all(text_render.get_string_width(40, line) <= 150 for line in lines)
    assert ''.join(line.rstrip('-') if line.endswith('-') else line + ' ' for line in lines).split() == \
        ['He', 'was', 'strikingly', 'mature']


def test_hyphen_mode_leaves_two_letters_on_each_side():
    for line in place_text.wrap_lines('aa strikingly bb', 40, 120, hyphenate=True):
        if line.endswith('-'):
            assert sum(c.isalnum() for c in line.split()[-1]) >= place_text.MIN_PART


# place_text: size and place

CAP = (0, 0, 130, 600)


def test_spaces_mode_shrinks_the_font_until_the_longest_word_fits():
    layout = place_text.choose_layout('He was strikingly mature', 40, 10, CAP, 0.2, False, None)
    assert layout.size < 40
    assert layout.w <= CAP[2] and layout.h <= CAP[3]
    assert not any(line.endswith('-') for line in layout.lines)


def test_hyphen_mode_keeps_the_size_when_the_block_fits():
    layout = place_text.choose_layout('He was strikingly mature', 40, 10, CAP, 0.2, True, None)
    assert layout.size == 40
    assert layout.w <= CAP[2] and layout.h <= CAP[3]


def test_shape_follows_the_source():
    text = 'one two three four five six seven eight nine ten eleven twelve'
    tall = place_text.choose_layout(text, 30, 10, (0, 0, 600, 600), 0.2, False, None)
    wide = place_text.choose_layout(text, 30, 10, (0, 0, 600, 600), 3.0, False, None)
    assert tall.w / tall.h < wide.w / wide.h


def test_cap_is_the_source_width_plus_overflow_inside_the_box():
    img = page_with_boxes((400, 50, 700, 900))
    region = vertical_region(500, 100, 600, 800, 'x')
    x, y, w, h = place_text.cap_rect(paper_map(img), region)
    assert w <= round(100 * (1 + place_text.WIDTH_OVERFLOW)) + 1
    assert abs((x + w / 2) - 550) <= 1
    assert 50 < y and y + h < 900


def test_render_in_place_draws_inside_the_cap_and_leaves_other_regions():
    img = page_with_boxes((400, 50, 700, 900))
    vertical = vertical_region(500, 100, 600, 800, 'He was strikingly mature, and somehow dangerous.')
    horizontal = TextBlock([[[50, 920], [350, 920], [350, 960], [50, 960]]], texts=['abc'], translation='abc',
                           font_size=30, target_lang='ENG')
    cap = place_text.cap_rect(paper_map(img), vertical)
    before = img.copy()
    mask = np.zeros(PAGE, dtype=np.uint8)

    left = place_text.render_in_place(img, [vertical, horizontal], None, 0, 12, True, None, False, mask,
                                      lambda r: ((0, 0, 0), (255, 255, 255)))

    assert left == [horizontal]
    changed = np.argwhere((img != before).any(axis=2))
    assert changed.size > 0
    x, y, w, h = cap
    assert changed[:, 1].min() >= x and changed[:, 1].max() < x + w
    assert changed[:, 0].min() >= y and changed[:, 0].max() < y + h
    assert mask.any()


def test_text_is_centred_on_the_source_text():
    img = page_with_boxes((100, 50, 700, 900))
    region = vertical_region(350, 200, 450, 700, 'Short text here.')
    before = img.copy()
    place_text.render_in_place(img, [region], None, 0, 12, False, None, True, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    changed = np.argwhere((img != before).any(axis=2))
    centre_y, centre_x = (changed.min(axis=0) + changed.max(axis=0)) / 2
    assert abs(centre_x - 400) <= 3 and abs(centre_y - 450) <= 3


def test_chinese_translations_keep_the_old_layout():
    region = vertical_region(500, 100, 600, 800, '他非常成熟')
    assert not place_text.handles(region)


@pytest.mark.asyncio
async def test_dispatch_sets_vertical_source_text_in_its_box():
    img = page_with_boxes((400, 50, 700, 900))
    region = vertical_region(500, 100, 600, 800, 'He was strikingly mature, and somehow dangerous.')
    before = img.copy()
    result = await dispatch_rendering(img, [region], font_size_minimum=-1)
    changed = np.argwhere((result != before).any(axis=2))
    assert changed[:, 1].min() > 400 and changed[:, 1].max() < 700


# review follow-ups

def test_a_short_column_joins_the_long_one_in_a_big_box():
    # Alone, the short column is too small for its box to count as one; judged together they are one caption
    long, short = column(560, 100, 600, 600, 'ながい' * 4), column(492, 100, 532, 180, 'みじ')
    img = page_with_boxes((300, 60, 680, 700))
    assert find_box(paper_map(img), (492, 100, 532, 180)) is None
    assert merged_texts([long, short], img) == ['ながい' * 4 + 'みじ']


def test_cap_stays_in_a_box_too_uneven_for_a_centred_rectangle():
    img = page_with_boxes((100, 100, 500, 900))
    img[350:650, 200:400] = 0   # a dark shape in the middle of the box
    paper = paper_map(img)
    region = vertical_region(130, 150, 180, 850, 'x')
    box = find_box(paper, region.xyxy)
    assert box is not None and place_text.usable_rect(paper, box) is None
    x, y, w, h = place_text.cap_rect(paper, region)
    assert 100 <= x and x + w <= 500 and 100 <= y and y + h <= 900


def test_cap_keeps_its_width_and_moves_into_the_box_for_text_near_the_edge():
    img = page_with_boxes((100, 100, 700, 900))
    paper = paper_map(img)
    region = vertical_region(110, 150, 190, 850, 'x')
    inside_x = place_text.usable_rect(paper, find_box(paper, region.xyxy))[0]
    x, _, w, _ = place_text.cap_rect(paper, region)
    assert x == inside_x
    assert w == round(80 * (1 + place_text.WIDTH_OVERFLOW))


def test_lines_without_a_border_are_drawn():
    canvas = text_render.put_text_horizontal(30, 'no border here', 400, 200, 'center', False, (0, 0, 0), None)
    assert canvas is not None and canvas.size > 0 and canvas[:, :, 3].any()


def test_render_in_place_takes_a_float_image():
    img = page_with_boxes((400, 50, 700, 900)).astype(np.float64)
    region = vertical_region(500, 100, 600, 800, 'He was strikingly mature.')
    before = img.copy()
    place_text.render_in_place(img, [region], None, 0, 12, True, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    assert (img != before).any()


def test_rotated_text_keeps_the_old_layout():
    region = vertical_region(500, 100, 600, 800, 'He was strikingly mature.')
    region.angle = 20
    assert not place_text.handles(region)
