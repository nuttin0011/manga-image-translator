"""MangaStudio's Font Size Preview: one page of the translation font at many sizes, and the window that shows it."""

import os
import sys
from types import SimpleNamespace

import pytest

STUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MangaStudio_Data')
FONTS_DIR = os.path.join(os.path.dirname(STUDIO_DIR), 'fonts')
sys.path.insert(0, STUDIO_DIR)

from app.core import font_sample as fs  # noqa: E402

FONT_MAP = {'anime_ace.ttf': os.path.join(FONTS_DIR, 'anime_ace.ttf')}
WHITE, BLACK, GREY = (255, 255, 255), (0, 0, 0), (154, 154, 154)


def style(**settings):
    return fs.style_from_settings(settings, FONT_MAP, FONTS_DIR)


# --- Rules the renderer uses ---

def test_the_automatic_minimum_is_the_renderers():
    assert fs.auto_minimum(2012, 2880) == 24       # round((2012 + 2880) / 200)
    assert fs.auto_minimum(800, 1200) == 10


@pytest.mark.parametrize('size, bordered, width', [(24, True, 1), (100, True, 7), (10, True, 1), (100, False, 0)])
def test_the_outline_is_seven_percent_of_the_size_and_at_least_a_pixel(size, bordered, width):
    assert fs.border_width(size, bordered) == width


@pytest.mark.parametrize('text, colors', [
    ('000000', (BLACK, WHITE)),                          # dark text: white outline
    ('ffffff', (WHITE, BLACK)),                          # light text: black outline
    ('#FF0000:00ff00', ((255, 0, 0), (0, 255, 0))),      # both given
    ('', (BLACK, WHITE)),
    (None, (BLACK, WHITE)),
    ('zz12', (BLACK, WHITE)),                            # not a colour
    ('FF0000:FF0100', ((255, 0, 0), WHITE)),             # an outline too close to the text: replaced, as rendering does
    ('F0F0F0:FFFFFF', ((240, 240, 240), BLACK)),
])
def test_font_colour_reads_text_and_outline(text, colors):
    assert fs.parse_colors(text) == colors


def test_colour_distance_is_the_renderers():
    assert fs.color_difference(BLACK, BLACK) == 0
    assert fs.color_difference((255, 0, 0), (255, 1, 0)) < fs.CLOSE_COLORS < fs.color_difference(BLACK, WHITE)


# --- What the page marks ---

def test_minus_one_marks_the_size_the_page_picks():
    assert fs.markers(style(font_size_minimum=-1), 2012, 2880) == [fs.Marker(24, 'Min. Font Size (auto)')]
    assert fs.markers(style(), 2012, 2880) == [fs.Marker(24, 'Min. Font Size (auto)')]   # unset is the default, -1


def test_a_set_minimum_and_an_override_are_marked():
    marks = fs.markers(style(font_size_minimum=18.0, font_size=30), 2012, 2880)

    assert marks == [fs.Marker(18, 'Min. Font Size'), fs.Marker(30, 'Font Size (Override)')]


@pytest.mark.parametrize('override', [None, 0, '', 'y'])
def test_no_minimum_and_no_override_mark_nothing(override):
    assert fs.markers(style(font_size_minimum=0, font_size=override), 2012, 2880) == []


@pytest.mark.parametrize('minimum', ['', 'x'])
def test_an_unreadable_minimum_counts_as_the_default(minimum):
    assert fs.markers(style(font_size_minimum=minimum), 2012, 2880) == [fs.Marker(24, 'Min. Font Size (auto)')]


# --- Rows on the page ---

def test_a_tall_page_shows_the_whole_ladder_in_order_inside_the_margins():
    rows = fs.plan_rows(2012, 2880, [fs.Marker(24, 'Min. Font Size (auto)')])

    assert [row.size for row in rows] == list(fs.LADDER)
    assert all(a.top + a.height == b.top for a, b in zip(rows, rows[1:]))
    assert rows[-1].top + rows[-1].height <= 2880 - fs.page_margin(2012, 2880)
    assert [row.marker for row in rows if row.marker] == ['Min. Font Size (auto)']


def test_a_marked_size_not_on_the_ladder_gets_its_own_row():
    rows = fs.plan_rows(2012, 2880, [fs.Marker(23, 'Min. Font Size'), fs.Marker(23, 'Font Size (Override)')])

    assert [row for row in rows if row.size == 23][0].marker == 'Min. Font Size · Font Size (Override)'


def test_a_short_page_drops_the_biggest_sizes_but_keeps_the_marked_ones():
    rows = fs.plan_rows(600, 700, [fs.Marker(96, 'Font Size (Override)')])
    sizes = [row.size for row in rows]

    assert 96 in sizes and 128 not in sizes and sizes[0] == fs.LADDER[0]
    assert rows[-1].top + rows[-1].height <= 700 - fs.page_margin(600, 700)


@pytest.mark.parametrize('value, page', [
    ([1500, 2100], (1500, 2100)),
    ((2012, 2880), (2012, 2880)),
    (None, fs.DEFAULT_PAGE),
    ([10, 2100], fs.DEFAULT_PAGE),          # too small
    ([12000, 2880], fs.DEFAULT_PAGE),       # too big to draw on the GUI thread
    ([1500], fs.DEFAULT_PAGE),
    (['a', 'b'], fs.DEFAULT_PAGE),
])
def test_a_saved_page_size_is_used_only_when_it_makes_sense(value, page):
    assert fs.valid_page(value) == page


# --- Fonts, as the renderer picks them ---

def test_the_chosen_font_comes_first_then_the_renderers_fallbacks():
    chosen = style(font_family='anime_ace.ttf')

    assert chosen.font_paths[0] == FONT_MAP['anime_ace.ttf']
    assert [os.path.basename(p) for p in chosen.font_paths[1:]] == list(fs.FALLBACK_FONTS)
    assert chosen.font_label == 'anime_ace.ttf'


def test_no_font_file_draws_with_the_renderers_fallbacks():
    plain = style(font_family='Sans-serif')

    assert [os.path.basename(p) for p in plain.font_paths] == list(fs.FALLBACK_FONTS)
    assert fs.FALLBACK_FONTS[0] in plain.font_label


def test_the_english_renderers_default_to_comic_shanns():
    eng = style(font_family='Sans-serif', renderer='manga2eng')

    assert os.path.basename(eng.font_paths[0]) == fs.ENG_RENDER_FONT


def test_sample_text_follows_the_target_language():
    assert fs.sample_text('THA') != fs.sample_text('ENG')
    assert fs.sample_text(None) == fs.sample_text('ENG')


# --- Drawing (needs Qt) ---

@pytest.fixture(scope='module')
def qt_app():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def pixels(image):
    """Every pixel of a QImage as (r, g, b), row by row."""
    from PySide6.QtGui import QImage

    rgb = image.convertToFormat(QImage.Format.Format_RGB888)
    data, line = bytes(rgb.constBits()), rgb.bytesPerLine()
    return [tuple(data[y * line + 3 * x:y * line + 3 * x + 3]) for y in range(rgb.height()) for x in range(rgb.width())]


def near(color, target, tolerance=40):
    return all(abs(a - b) <= tolerance for a, b in zip(color, target))


def test_the_page_is_the_size_asked_for(qt_app):
    image = fs.render_page(style(font_family='anime_ace.ttf'), fs.Page(640, 900, 'Hello', 'white'))

    assert (image.width(), image.height()) == (640, 900)


def test_the_outline_shows_on_grey_paper_and_goes_with_disable_font_border(qt_app):
    page = fs.Page(500, 700, 'WARLOCK', 'tone')

    with_border = pixels(fs.render_page(style(font_family='anime_ace.ttf'), page))
    without = pixels(fs.render_page(style(font_family='anime_ace.ttf', disable_font_border=True), page))

    assert sum(near(p, WHITE) for p in with_border) > 200
    assert sum(near(p, WHITE) for p in without) == 0
    assert sum(near(p, BLACK, 20) for p in without) > 200


def test_the_text_colour_is_the_font_colour(qt_app):
    image = pixels(fs.render_page(style(font_family='anime_ace.ttf', font_color='ff0000'),
                                  fs.Page(500, 700, 'WARLOCK', 'white')))

    assert sum(near(p, (255, 0, 0), 30) for p in image) > 200


def test_long_text_stops_at_the_right_margin(qt_app):
    width, height = 600, 900
    image = fs.render_page(style(font_family='anime_ace.ttf'), fs.Page(width, height, 'W' * 200, 'tone'))
    margin = fs.page_margin(width, height)
    strip = [image.pixelColor(x, y).getRgb()[:3] for x in range(width - margin + 2, width) for y in range(height)]

    assert all(near(p, GREY, 3) for p in strip)


def test_a_font_that_will_not_load_still_draws(qt_app):
    broken = fs.SampleStyle(font_paths=('C:/nowhere/missing.ttf',), label_paths=(), fg=BLACK, outline=WHITE,
                            bordered=True, minimum=-1, override=None, font_label='missing.ttf')

    image = fs.render_page(broken, fs.Page(400, 600, 'Hello', 'white'))

    assert (image.width(), image.height()) == (400, 600)


# --- The window ---

@pytest.fixture
def dialog(qt_app):
    from app.ui.font_sample_dialog import FontSampleDialog

    window = FontSampleDialog(style(font_family='anime_ace.ttf'), (800, 1200), 'Hello there', '')
    yield window
    window.close()


def test_the_window_draws_the_page_it_was_given(dialog):
    assert dialog.page_size() == (800, 1200)
    assert (dialog.image.width(), dialog.image.height()) == (800, 1200)
    assert dialog.text_edit.text() == 'Hello there'


def test_a_new_page_size_redraws(dialog):
    dialog.width_box.setValue(1000)
    dialog.height_box.setValue(1500)
    dialog.refresh()

    assert dialog.page_size() == (1000, 1500)
    assert (dialog.image.width(), dialog.image.height()) == (1000, 1500)


def test_save_writes_the_full_size_page(dialog, tmp_path, monkeypatch):
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / 'sample'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(target), 'PNG (*.png)')))
    dialog.fit_box.setChecked(True)   # what is shown is scaled down; what is saved is not

    dialog.save()

    saved = QImage(str(target) + '.png')
    assert (saved.width(), saved.height()) == (800, 1200)
    assert 'sample.png' in dialog.status.text()


def test_a_failed_save_says_so(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / 'no_such_folder' / 'sample.png'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(target), '')))

    dialog.save()

    assert not target.exists()
    assert 'ไม่ได้' in dialog.status.text()


def test_the_jpeg_filter_without_an_extension_saves_a_jpeg(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / 'sample'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName',
                        staticmethod(lambda *a, **k: (str(target), 'JPEG (*.jpg *.jpeg)')))

    dialog.save()

    assert (tmp_path / 'sample.jpg').is_file()


def test_an_extension_qt_cannot_write_says_which_to_use(dialog, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / 'sample.foo'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(target), '')))

    dialog.save()

    assert not target.exists() and '.png' in dialog.status.text()


def test_the_first_view_fits_the_window(dialog, qt_app):
    dialog.show()
    for _ in range(5):
        qt_app.processEvents()

    room, shown = dialog.scroll.viewport().size(), dialog.view.pixmap()
    assert abs(shown.height() - (room.height() - 4)) <= 2 or abs(shown.width() - (room.width() - 4)) <= 2


def test_closing_drops_a_redraw_still_waiting(dialog):
    dialog.width_box.setValue(900)
    assert dialog._redraw_timer.isActive()

    dialog.done(0)

    assert not dialog._redraw_timer.isActive()


def test_no_memory_for_the_page_keeps_the_last_one_and_says_why(dialog, monkeypatch):
    before = dialog.image

    def no_memory(style, page):
        raise MemoryError('no memory')

    monkeypatch.setattr(fs, 'render_page', no_memory)
    dialog.refresh()

    assert dialog.image is before and 'หน่วยความจำไม่พอ' in dialog.status.text()


def test_cancelling_save_writes_nothing(dialog, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: ('', '')))
    before = dialog.status.text()

    dialog.save()

    assert dialog.status.text() == before


# --- The button in Render & Output ---

def test_render_and_output_has_the_preview_button(qt_app):
    from PySide6.QtWidgets import QPushButton
    from app.ui import main_window

    opened = []
    owner = SimpleNamespace(_open_font_sample=lambda: opened.append(True))

    row = main_window.TranslatorStudioApp._create_font_sample_button(owner)
    button = row.findChild(QPushButton)
    button.click()

    assert 'Font Size Preview' in button.text() and opened == [True]


def test_opening_the_preview_remembers_the_page_and_frees_the_window(qt_app, monkeypatch):
    import shiboken6
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QWidget
    from app.ui import font_sample_dialog, main_window

    opened = []

    def fake_exec(self):
        opened.append(self)
        self.width_box.setValue(1500)
        self.height_box.setValue(2100)
        return 0

    monkeypatch.setattr(font_sample_dialog.FontSampleDialog, 'exec', fake_exec)
    owner = QWidget()
    owner.project_base_dir = os.path.dirname(STUDIO_DIR)
    owner.font_map, owner.current_settings = FONT_MAP, {'font_family': 'anime_ace.ttf', 'target_lang': 'ENG'}
    owner.font_sample_page = (800, 1200)

    main_window.TranslatorStudioApp._open_font_sample(owner)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert owner.font_sample_page == (1500, 2100)
    assert opened[0].style.font_label == 'anime_ace.ttf'
    assert not shiboken6.isValid(opened[0])
