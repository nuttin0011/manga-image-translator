"""MangaStudio: the settings panel's dropdowns, and the config a job hands to the backend."""

import os
import sys
from types import SimpleNamespace

import pytest

from manga_translator.config import Config, Detector, Inpainter, Ocr, Renderer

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


def test_target_language_dropdown_lists_the_languages(loader, studio_app_class):
    combo = studio_app_class._create_combobox(None, loader.full_config_data['target_lang'])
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
    backend = Config.model_validate({k: v for k, v in config.items() if k in Config.model_fields})
    assert (backend.mask_dilation_offset, backend.kernel_size) == (30, 5)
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
    pipeline._execute_subprocess = lambda log, command: commands.append(command) or True
    pipeline._cleanup_memory = lambda log: None
    job = {'id': 'j1', 'source_path': str(tmp_path / 'in'), 'settings': {'processing_device': 'CPU'}}
    config = {'pre_dict_path': 'dicts/pre.txt', 'post_dict_path': 'dicts/post.txt', 'translator': {}}

    assert pipeline.run(job, str(tmp_path / 'out'), config, lambda *args: None)

    command = commands[0]
    assert command[command.index('--pre-dict') + 1] == os.path.join(str(tmp_path), 'dicts/pre.txt')
    assert command[command.index('--post-dict') + 1] == os.path.join(str(tmp_path), 'dicts/post.txt')
