"""Vertical source text set horizontally in place, and the steps it needs.

- paper_box finds the closed white box around text;
- textline_merge joins columns of one caption that sit in one box;
- compact_special_symbols keeps the spaces English needs;
- place_text wraps, sizes and places the translation where the source text was.
"""
import asyncio
import functools

import cv2
import numpy as np
import pytest
from hyphen import dictools

from manga_translator.rendering import dispatch as dispatch_rendering, place_text, placement, text_render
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


def test_cap_is_the_source_width_times_its_column_factor_inside_the_box():
    img = page_with_boxes((400, 50, 700, 900))
    region = vertical_region(500, 100, 600, 800, 'x')
    x, y, w, h = place_text.cap_rect(paper_map(img), region)
    assert w == round(100 * place_text.COLUMN_WIDTH[1])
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
    assert w == round(80 * place_text.COLUMN_WIDTH[1])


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


# the frame: wider by the column count

def columns_region(spans, translation='x', y1=100, y2=800):
    """A region of vertical lines spanning x1..x2 each, from (x1, x2) or (x1, y1, x2, y2)."""
    lines = []
    for span in spans:
        x1, top, x2, bottom = span if len(span) == 4 else (span[0], y1, span[1], y2)
        lines.append([[x1, top], [x2, top], [x2, bottom], [x1, bottom]])
    region = TextBlock(lines, texts=['あ'] * len(lines), translation=translation, font_size=40, target_lang='ENG')
    region.set_font_colors([0, 0, 0], [255, 255, 255])
    return region


@pytest.mark.parametrize('spans, columns', [
    ([(500, 540)], 1),
    ([(500, 100, 540, 400), (502, 430, 538, 800)], 1),   # one column the detector cut in two
    ([(500, 540), (450, 490)], 2),
    ([(500, 540), (450, 490), (400, 440)], 3),
    ([(500, 100, 540, 500), (512, 520, 528, 800)], 1),   # a narrow piece under a wide one
    ([(500, 540), (540, 580)], 2),                        # columns that touch
])
def test_columns_are_counted_across(spans, columns):
    region = columns_region(spans)
    assert place_text.column_count(region) == columns
    assert place_text.width_factor(region) == place_text.COLUMN_WIDTH.get(columns, 1 + place_text.WIDTH_OVERFLOW)


def test_two_columns_make_a_frame_half_as_wide_again():
    img = page_with_boxes((300, 50, 700, 900))
    region = columns_region([(450, 490), (500, 540)])
    _, _, w, _ = place_text.cap_rect(paper_map(img), region)
    assert w == round(90 * 1.5)


def test_one_column_gets_a_wider_block_than_the_old_frame():
    img = page_with_boxes((100, 50, 700, 900))
    region = vertical_region(380, 200, 420, 700, 'He was strikingly mature, and somehow dangerous.')
    before = img.copy()
    place_text.render_in_place(img, [region], None, 0, 12, False, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    changed = np.argwhere((img != before).any(axis=2))
    width = changed[:, 1].max() - changed[:, 1].min() + 1
    frame = round(40 * place_text.COLUMN_WIDTH[1])   # 80, where the old frame was 44
    assert 0.8 * frame < width <= frame


# word cuts: between syllables

class FakeHyphenator:
    SYLLABLES = {'Warlock': ['War', 'lock'], 'understanding': ['un', 'der', 'stand', 'ing']}

    def syllables(self, word):
        return self.SYLLABLES.get(word, [])


@pytest.mark.parametrize('token, cuts', [
    ('Warlock', [3]),
    ('Warlock!', [3]),
    ('"Warlock"', [4]),
    ('understanding', [2, 5, 10]),
    ('strength', []),
])
def test_cuts_fall_between_syllables(token, cuts):
    assert place_text.syllable_cuts(FakeHyphenator(), token) == cuts


def test_what_is_left_of_a_word_is_cut_where_the_whole_word_allows():
    # The fake dictionary knows 'understanding' only: 'standing' alone it would not cut
    cuts = functools.partial(place_text.syllable_cuts, FakeHyphenator())
    width = max(text_render.get_string_width(40, 'under-'), text_render.get_string_width(40, 'stand-'))
    assert text_render.get_string_width(40, 'standing') > width
    assert place_text.wrap_lines('understanding', 40, width, True, cuts) == ['under-', 'stand-', 'ing']


def test_a_word_with_no_syllable_break_stays_whole():
    assert place_text.wrap_lines('strength', 40, 60, True, lambda token: []) == ['strength']


@pytest.mark.skipif(not dictools.is_installed('en_US'), reason='needs the en_US hyphenation dictionary')
def test_hyphen_mode_cuts_english_between_syllables():
    width = text_render.get_string_width(40, 'The Warlo-')
    assert place_text.wrap_lines('The Warlock', 40, width, True) == ['The Warlo-', 'ck']   # between letters
    assert place_text.wrap_lines('The Warlock', 40, width, True, place_text.word_cuts('ENG')) == ['The War-', 'lock']


def test_words_are_cut_between_letters_without_a_dictionary(monkeypatch):
    monkeypatch.setattr(text_render, 'select_hyphenator', lambda lang: None)
    place_text.word_cuts.cache_clear()
    try:
        assert place_text.word_cuts('XX') is place_text.letter_cuts
    finally:
        place_text.word_cuts.cache_clear()


@pytest.fixture
def fresh_hyphenators():
    text_render._hyphenator.cache_clear()
    yield
    text_render._hyphenator.cache_clear()


def fake_dictionaries(monkeypatch, installed, hyphenator=lambda code: code):
    made = []

    def make(code):
        made.append(code)
        return hyphenator(code)
    monkeypatch.setattr(text_render, 'installed_hyphenation', lambda: list(installed))
    monkeypatch.setattr(text_render, 'Hyphenator', make)
    return made


def test_hyphenator_takes_a_dictionary_already_installed(monkeypatch, fresh_hyphenators):
    fake_dictionaries(monkeypatch, ['de_AT', 'en_GB'])
    assert text_render.select_hyphenator('ENG') == 'en_GB'


def test_hyphenator_prefers_us_english_of_those_installed(monkeypatch, fresh_hyphenators):
    fake_dictionaries(monkeypatch, ['en_GB', 'en_US', 'en_AU'])
    assert text_render.select_hyphenator('ENG') == 'en_US'


def test_hyphenator_downloads_the_language_folder_when_none_is_installed(monkeypatch, fresh_hyphenators):
    fake_dictionaries(monkeypatch, [])
    assert text_render.select_hyphenator('ENG') == 'en'
    assert text_render.select_hyphenator('THA') == 'th_TH'


def test_hyphenator_knows_this_projects_language_codes(monkeypatch, fresh_hyphenators):
    fake_dictionaries(monkeypatch, ['es_ES', 'pt_PT', 'pt_BR', 'cs_CZ'])
    assert text_render.select_hyphenator('ESP') == 'es_ES'
    assert text_render.select_hyphenator('PTB') == 'pt_BR'
    assert text_render.select_hyphenator('CSY') == 'cs_CZ'


def test_a_language_is_looked_up_once_per_run(monkeypatch, fresh_hyphenators):
    made = fake_dictionaries(monkeypatch, ['en_US'])
    for code in ('ENG', 'ENG', 'en_US', 'eng'):
        text_render.select_hyphenator(code)
    assert made == ['en_US']


def test_a_failed_download_is_not_tried_again(monkeypatch, fresh_hyphenators):
    def offline(code):
        raise OSError('offline')
    made = fake_dictionaries(monkeypatch, [], offline)
    assert text_render.select_hyphenator('ENG') is None
    assert text_render.select_hyphenator('ENG') is None
    assert made == ['en']


@pytest.mark.parametrize('code', ['zz', '', 'CHS'])
def test_no_hyphenator_for_a_language_without_one(monkeypatch, fresh_hyphenators, code):
    made = fake_dictionaries(monkeypatch, [])
    assert text_render.select_hyphenator(code) is None
    assert made == []


# a block too big for its frame at the minimum size

LONG = 'He was strikingly mature, and somehow dangerous to everyone around him.'
BOUNDS = (5, 5, 790, 990)


def test_a_frame_grows_by_ten_percent_of_its_width_and_height():
    x, y, w, h = place_text.grow_frame((100, 100, 10, 20), 0.10, BOUNDS)
    assert (w, h) == (11, 22)
    assert abs((x + w / 2) - 105) <= 1 and abs((y + h / 2) - 110) <= 1


def test_a_grown_frame_stays_inside_the_page():
    assert place_text.grow_frame((0, 0, 100, 100), 0.5, (5, 5, 120, 300)) == (5, 5, 120, 150)


def test_a_block_that_does_not_fit_at_the_minimum_grows_its_frame_step_by_step():
    start = (300, 300, 60, 40)
    layout, frame, grown = place_text.fit_layout(LONG, 30, 12, start, BOUNDS, 0.5, True, None)
    assert grown and layout.size == 12
    assert layout.w <= frame[2] and layout.h <= frame[3]
    steps = [place_text.grow_frame(start, place_text.GROW_FIRST + k * place_text.GROW_STEP, BOUNDS)
             for k in range(200)]
    tried = steps[:steps.index(frame)]
    assert tried and not any(place_text._fitting(LONG, 12, f[2], f[3], True, None, True, place_text.letter_cuts)
                             for f in tried)


def test_a_grown_block_sticks_out_of_its_box_as_little_as_it_can():
    start = (300, 300, 60, 40)
    layout, frame, _ = place_text.fit_layout(LONG, 30, 12, start, BOUNDS, 0.5, True, None)
    others = place_text._fitting(LONG, 12, frame[2], frame[3], True, None, True, place_text.letter_cuts)
    assert place_text._outside(layout, start) == min(place_text._outside(o, start) for o in others)


def test_the_font_shrinks_below_the_minimum_only_when_the_page_is_too_small(caplog):
    layout, frame, grown = place_text.fit_layout(LONG, 30, 12, (5, 5, 40, 20), (5, 5, 60, 30), 0.5, True, None)
    assert grown and layout.size < 12 and frame == (5, 5, 60, 30)
    assert layout.w <= 60 and layout.h <= 30
    assert 'does not fit the page' in caplog.text


# placing blocks

def grey_page():
    return np.full((*PAGE, 3), GREY, dtype=np.uint8)


@pytest.mark.parametrize('box', [(760, 100, 796, 800), (400, 0, 440, 300), (2, 500, 30, 990)])
def test_text_keeps_off_the_page_edge(box):
    img = grey_page()
    region = vertical_region(*box, 'He was strikingly mature, and somehow dangerous.')
    before = img.copy()
    place_text.render_in_place(img, [region], None, 0, 12, True, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    changed = np.argwhere((img != before).any(axis=2))
    margin = placement.EDGE_MARGIN
    assert changed[:, 0].min() >= margin and changed[:, 0].max() < PAGE[0] - margin
    assert changed[:, 1].min() >= margin and changed[:, 1].max() < PAGE[1] - margin


def spy_on_place(monkeypatch):
    calls = []
    real = placement.place

    def spy(want, taken, width, height):
        rect = real(want, taken, width, height)
        calls.append((want, list(taken), rect))
        return rect
    monkeypatch.setattr(placement, 'place', spy)
    return calls


def test_blocks_that_fit_go_first_and_all_keep_off_other_text(monkeypatch):
    img = page_with_boxes((400, 50, 700, 900), (50, 300, 150, 360))
    runs_over = vertical_region(90, 310, 110, 350, LONG)
    fits = vertical_region(500, 100, 600, 800, 'Short.')
    horizontal = TextBlock([[[50, 920], [350, 920], [350, 960], [50, 960]]], texts=['abc'], translation='abc',
                           font_size=30, target_lang='ENG')
    calls = spy_on_place(monkeypatch)
    place_text.render_in_place(img, [runs_over, fits, horizontal], None, 0, 12, True, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    assert [c[0].anchor for c in calls] == [(500, 100, 100, 700), (90, 310, 20, 40)]
    assert calls[0][1] == [(50, 920, 300, 40)]
    assert calls[1][1] == [(50, 920, 300, 40), calls[0][2]]


def test_neighbouring_blocks_overlap_by_five_pixels_at_most(monkeypatch):
    img = grey_page()
    left = vertical_region(300, 200, 340, 600, 'He was strikingly mature, and somehow dangerous.')
    right = vertical_region(350, 200, 390, 600, 'She said nothing at all, and walked away from him.')
    calls = spy_on_place(monkeypatch)
    place_text.render_in_place(img, [left, right], None, 0, 12, True, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))
    (ax, ay, aw, ah), (bx, by, bw, bh) = calls[0][2], calls[1][2]
    across = min(ax + aw, bx + bw) - max(ax, bx)
    down = min(ay + ah, by + bh) - max(ay, by)
    assert across <= placement.MAX_OVERLAP or down <= placement.MAX_OVERLAP
    assert calls[1][2] != (calls[1][0].x, calls[1][0].y, calls[1][0].w, calls[1][0].h)   # it did move
    tx, ty, tw, th = calls[1][0].anchor
    assert min(bx + bw, tx + tw) > max(bx, tx) and min(by + bh, ty + th) > max(by, ty)


def test_a_frame_a_pixel_wide_grows_until_the_text_fits():
    found = place_text.grown_layout('Hi there, you.', 12, (300, 300, 1, 1), BOUNDS, 1.0, True, None)
    assert found is not None and found[0].size == 12


def test_a_page_too_small_for_its_margin_gets_nothing_drawn_and_no_error():
    img = np.full((4, 4, 3), WHITE, dtype=np.uint8)
    region = vertical_region(1, 0, 2, 4, 'Hi')
    place_text.render_in_place(img, [region], None, 0, 12, True, None, False, None,
                               lambda r: ((0, 0, 0), (255, 255, 255)))


def test_a_block_that_cannot_be_drawn_goes_to_the_default_renderer(monkeypatch):
    monkeypatch.setattr(text_render, 'draw_lines_horizontal', lambda *args: None)
    region = vertical_region(500, 100, 600, 800, 'He was strikingly mature.')
    left = place_text.render_in_place(page_with_boxes((400, 50, 700, 900)), [region], None, 0, 12, True, None,
                                      False, None, lambda r: ((0, 0, 0), (255, 255, 255)))
    assert left == [region]


@pytest.mark.asyncio
async def test_dispatch_keeps_blocks_off_where_the_default_renderer_draws(monkeypatch):
    img = page_with_boxes((400, 50, 700, 900))
    vertical = vertical_region(500, 100, 600, 800, 'He was strikingly mature, and somehow dangerous.')
    horizontal = TextBlock([[[50, 920], [350, 920], [350, 960], [50, 960]]], texts=['abc'],
                           translation='a much longer translation than the source', font_size=30, target_lang='ENG')
    calls = spy_on_place(monkeypatch)
    await dispatch_rendering(img, [vertical, horizontal], font_size_minimum=-1)
    (x, y, w, h), = calls[0][1]
    assert x <= 50 and y <= 920 and x + w >= 350 and y + h >= 960
