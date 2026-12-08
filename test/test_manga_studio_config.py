"""MangaStudio: the settings panel's dropdowns, and the config a job hands to the backend."""

import os
import sys
from types import SimpleNamespace

import pytest

from manga_translator.config import Colorizer, Config, Detector, Inpainter, Ocr, Renderer, Upscaler

STUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MangaStudio_Data')
sys.path.insert(0, STUDIO_DIR)

from app.core.config_loader import ConfigLoader  # noqa: E402
from app.core.pipeline import Pipeline  # noqa: E402


@pytest.fixture(scope='module')
def loader():
    """A ConfigLoader on the installed pydantic's schema, without starting the backend."""
    loader = ConfigLoader.__new__(ConfigLoader)
    loader.project_base_dir = os.path.dirname(STUDIO_DIR)
    loader.backend_schema = Config.model_json_schema()
    loader.ui_map = loader._load_ui_map()
    loader.tasks_config = {}
    loader.option_help = loader._load_option_help()
    loader.factory_defaults = loader._parse_factory_defaults()
    loader.full_config_data = loader._build_full_config_data()
    return loader


@pytest.fixture(scope='module')
def studio_app_class():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    QApplication = QtWidgets.QApplication
    app = QApplication.instance() or QApplication([])
    from app.ui import main_window
    yield main_window.TranslatorStudioApp
    del app


def test_ref_of_reads_both_schema_forms():
    assert ConfigLoader._ref_of({'$ref': '#/$defs/Ocr', 'default': '48px'}) == '#/$defs/Ocr'
    assert ConfigLoader._ref_of({'allOf': [{'$ref': '#/$defs/Ocr'}], 'default': '48px'}) == '#/$defs/Ocr'
    assert ConfigLoader._ref_of({'type': 'string', 'default': 'ENG'}) is None
    assert ConfigLoader._ref_of(None) is None


def test_model_dropdowns_list_the_backend_choices(loader):
    data = loader.full_config_data

    assert data['detector']['values'] == [d.value for d in Detector]
    assert data['ocr']['values'] == [o.value for o in Ocr]
    assert data['inpainter']['values'] == [i.value for i in Inpainter]
    assert data['renderer']['values'] == [r.value for r in Renderer]
    assert data['detector']['default'] == 'default'


def combobox(studio_app_class, info):
    owner = SimpleNamespace(_add_option_help=studio_app_class._add_option_help)
    return studio_app_class._create_combobox(owner, info)


def test_target_language_dropdown_lists_the_languages(loader, studio_app_class):
    combo = combobox(studio_app_class, loader.full_config_data['target_lang'])
    items = [combo.itemText(i) for i in range(combo.count())]

    assert {'English', 'Japanese', 'Thai'} <= set(items)
    assert 'Auto-Detect' not in items
    assert combo.currentText() == 'English'


def test_job_config_puts_mask_filter_and_dictionaries_where_they_are_read(loader, studio_app_class):
    settings = {
        **loader.get_factory_defaults(),
        'mask_dilation_offset': 30, 'kernel_size': 5, 'filter_text': 'SFX, (NOISE),',
        'post_dict_path': 'MangaStudio_Data/dicts/my_post.txt',
        'pre_dict_path': 'None', 'gpt_config': 'None',  # empty path boxes
    }
    owner = SimpleNamespace(config_loader=loader, font_map={})

    config = studio_app_class._build_final_config_for_job(owner, {'job_type': 'T', 'settings': settings})

    assert config['post_dict_path'] == 'MangaStudio_Data/dicts/my_post.txt'
    assert 'pre_dict_path' not in config
    assert 'gpt_config' not in config['translator']
    assert not {'mask_dilation_offset', 'kernel_size', 'filter_text'} & set(config['render'])
    assert config['kernel_size'] == 5  # Pipeline.run turns it into --kernel-size
    backend = Config.model_validate({k: v for k, v in config.items() if k in Config.model_fields})
    assert backend.mask_dilation_offset == 30
    assert backend.re_filter_text.search('a (noise) here')
    assert not backend.re_filter_text.search('NOISE without brackets')


@pytest.mark.parametrize('entries, regex', [
    ('SFX, (NOISE), TO BE CONTINUED', r'(?i)SFX|\(NOISE\)|TO\ BE\ CONTINUED'),
    ('[sic]', r'(?i)\[sic\]'),
    (' , ,', ''),
])
def test_filter_text_entries_become_one_literal_regex(studio_app_class, entries, regex):
    from app.ui.main_window import filter_text_regex

    assert filter_text_regex(entries) == regex


def test_pipeline_passes_the_dictionaries_to_the_backend(tmp_path):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=str(tmp_path)), 'python', str(tmp_path / 'temp'))
    commands = []
    pipeline._execute_subprocess = lambda log, command, env=None: commands.append(command) or True
    pipeline._cleanup_memory = lambda log: None
    job = {'id': 'j1', 'source_path': str(tmp_path / 'in'), 'settings': {'processing_device': 'CPU'}}
    config = {'pre_dict_path': 'dicts/pre.txt', 'post_dict_path': 'dicts/post.txt', 'kernel_size': '5', 'translator': {}}

    assert pipeline.run(job, str(tmp_path / 'out'), config, lambda *args: None)

    command = commands[0]
    assert command[command.index('--pre-dict') + 1] == os.path.join(str(tmp_path), 'dicts/pre.txt')
    assert command[command.index('--post-dict') + 1] == os.path.join(str(tmp_path), 'dicts/post.txt')
    # the backend reads the mask kernel size from the command line only, never from the config file
    assert command[command.index('--kernel-size') + 1] == '5'


@pytest.mark.parametrize('kernel_size', ['', 'abc', '0', '4', None])
def test_pipeline_leaves_out_a_kernel_size_the_backend_cannot_use(tmp_path, kernel_size):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=str(tmp_path)), 'python', str(tmp_path / 'temp'))
    commands, logs = [], []
    pipeline._execute_subprocess = lambda log, command, env=None: commands.append(command) or True
    pipeline._cleanup_memory = lambda log: None
    job = {'id': 'j1', 'source_path': str(tmp_path / 'in'), 'settings': {}}

    assert pipeline.run(job, str(tmp_path / 'out'), {'kernel_size': kernel_size, 'translator': {}},
                        lambda *args: logs.append(args))

    assert '--kernel-size' not in commands[0]
    assert bool(kernel_size) == any('Kernel Size' in str(entry) for entry in logs)


MODEL_DROPDOWNS = {'detector': Detector, 'ocr': Ocr, 'inpainter': Inpainter, 'upscaler': Upscaler,
                   'colorizer': Colorizer, 'renderer': Renderer}


def test_every_choice_of_every_option_is_explained(loader):
    from app.core.constants import TRANSLATOR_GROUPS

    data, help_texts = loader.full_config_data, loader.option_help
    for key, enum in MODEL_DROPDOWNS.items():
        assert set(help_texts[key]) == {e.value for e in enum}, key
    assert set(help_texts['translator']) == {t for group in TRANSLATOR_GROUPS.values() for t in group}
    fonts = {f for f in os.listdir(os.path.join(loader.project_base_dir, 'fonts')) if f.endswith(('.ttf', '.otf'))}
    assert set(help_texts['font_family']) == fonts
    for key in help_texts.keys() - MODEL_DROPDOWNS.keys() - {'translator', 'font_family'}:
        assert set(help_texts[key]) == set(data[key]['values']), key
    assert all(text.strip() for choices in help_texts.values() for text in choices.values())


def test_dropdown_items_say_what_they_are_good_for(loader, studio_app_class):
    from PySide6.QtCore import Qt

    info = loader.full_config_data['inpainter']
    combo = combobox(studio_app_class, info)
    lama = combo.findText('lama_large')

    assert combo.itemData(lama, Qt.ItemDataRole.ToolTipRole) == info['value_help']['lama_large']
    assert combo.toolTip() == info['value_help']['lama_large']  # the chosen item, by default
    combo.setCurrentText('sd')
    assert combo.toolTip() == info['value_help']['sd']


def test_question_mark_lists_every_choice(loader, studio_app_class):
    info = loader.full_config_data['output_format']

    text = studio_app_class._option_help_html(info)

    assert all(f'<b>{choice}</b>: ' in text for choice in info['values'])
    assert studio_app_class._option_help_html({'values': ['a']}) == ''


def test_box_tooltip_follows_a_job_load_with_signals_blocked(loader, studio_app_class):
    info = loader.full_config_data['inpainter']
    combo = combobox(studio_app_class, info)
    owner = SimpleNamespace(config_loader=loader, _show_chosen_help=studio_app_class._show_chosen_help,
                            _update_translator_tooltip=lambda name: None)
    combo.blockSignals(True)

    studio_app_class._set_widget_value(owner, 'inpainter', 'sd', combo)

    assert combo.toolTip() == info['value_help']['sd']


def test_a_job_saved_as_high_vram_loads_as_page_by_page(loader, studio_app_class):
    from PySide6.QtWidgets import QButtonGroup

    container = studio_app_class._create_segmented_button(None, loader.full_config_data['processing_mode'])
    owner = SimpleNamespace(config_loader=loader)

    studio_app_class._set_widget_value(owner, 'processing_mode', 'High VRAM', container)

    assert container.findChild(QButtonGroup).checkedButton().text() == 'Page by page'


def test_translator_tooltip_starts_with_its_help(loader, studio_app_class):
    combo = combobox(studio_app_class, loader.full_config_data['translator'])
    owner = SimpleNamespace(config_loader=loader, setting_widgets={'translator': combo})

    studio_app_class._update_translator_tooltip(owner, 'sugoi')

    help_text = loader.option_help['translator']['sugoi']
    assert combo.toolTip().startswith(help_text) and 'Capabilities' in combo.toolTip()


def test_segmented_buttons_say_what_they_are_good_for(loader, studio_app_class):
    from PySide6.QtWidgets import QPushButton

    info = loader.full_config_data['inpainting_precision']
    container = studio_app_class._create_segmented_button(None, info)
    buttons = container.findChildren(QPushButton)

    assert {b.text(): b.toolTip() for b in buttons} == info['value_help']


@pytest.mark.parametrize('content', [None, '[1, 2]', '{"ocr": "not a dict"}', '{broken'])
def test_missing_or_malformed_option_help_is_ignored(tmp_path, content):
    if content is not None:
        (tmp_path / 'MangaStudio_Data').mkdir()
        (tmp_path / 'MangaStudio_Data' / 'option_help.json').write_text(content, encoding='utf-8')
    probe = ConfigLoader.__new__(ConfigLoader)
    probe.project_base_dir = str(tmp_path)

    assert probe._load_option_help() == {}
