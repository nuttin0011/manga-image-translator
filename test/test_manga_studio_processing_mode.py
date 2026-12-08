"""MangaStudio Processing Mode: page by page, page groups, or stage by stage (Automatic picks)."""

import os
import sys
from types import SimpleNamespace

import pytest

STUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MangaStudio_Data')
sys.path.insert(0, STUDIO_DIR)

from app.core import processing_mode as pm  # noqa: E402
from app.core.pipeline import Pipeline  # noqa: E402


@pytest.mark.parametrize('selected, settings, vram_gb, expected', [
    ('Automatic', {'translator': 'custom_openai'}, 8, pm.STAGE_BY_STAGE),
    ('Automatic', {'translator': 'qwen2_big'}, 8, pm.STAGE_BY_STAGE),
    ('Automatic', {'translator': 'sugoi'}, 8, pm.PAGE_BY_PAGE),
    ('Automatic', {'translator': 'sugoi'}, 6, pm.PAGE_GROUPS),
    ('Automatic', {'translator': 'sugoi'}, 0, pm.PAGE_BY_PAGE),  # no GPU found: as before
    ('Automatic', {'translator': 'sugoi', 'enable_translator_chain': True,
                   'translator_chain': 'sugoi:ENG;custom_openai:THA'}, 8, pm.STAGE_BY_STAGE),
    ('Automatic', {'translator': 'custom_openai', 'enable_translator_chain': True,
                   'translator_chain': 'sugoi:ENG;deepl:THA'}, 8, pm.PAGE_BY_PAGE),
    ('Page groups', {'translator': 'custom_openai'}, 8, pm.PAGE_GROUPS),
    ('Stage by stage', {'translator': 'sugoi'}, 8, pm.STAGE_BY_STAGE),
    ('High VRAM', {'translator': 'custom_openai'}, 8, pm.PAGE_BY_PAGE),  # saved before the rename
    ('Low VRAM', {'translator': 'sugoi'}, 8, pm.PAGE_GROUPS),
    (None, {'translator': 'custom_openai'}, 8, pm.STAGE_BY_STAGE),
])
def test_automatic_picks_stage_by_stage_for_a_local_llm(selected, settings, vram_gb, expected):
    assert pm.resolve_mode(selected, settings, vram_gb) == expected


@pytest.mark.parametrize('setting, file_count, expected', [
    ('50', 120, 50), (' 7 ', 120, 7), ('0', 120, 120), ('0', 0, 1), ('', 120, 50), ('abc', 120, 50), (None, 9, 50),
])
def test_pages_per_round(setting, file_count, expected):
    assert pm.pages_per_round(setting, file_count) == expected


def test_saved_legacy_modes_show_as_the_new_names():
    assert pm.normalize_mode('High VRAM') == pm.PAGE_BY_PAGE
    assert pm.normalize_mode('Low VRAM') == pm.PAGE_GROUPS
    assert pm.normalize_mode('Stage by stage') == pm.STAGE_BY_STAGE
    assert pm.normalize_mode(None) == pm.AUTOMATIC


def run_pipeline(tmp_path, **kwargs):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=str(tmp_path)), 'python', str(tmp_path / 'temp'))
    commands = []
    pipeline._execute_subprocess = lambda log, command, env=None: commands.append(command) or True
    pipeline._cleanup_memory = lambda log: None
    job = {'id': 'j1', 'source_path': str(tmp_path / 'in'), 'settings': {'processing_device': 'NVIDIA GPU'}}
    assert pipeline.run(job, str(tmp_path / 'out'), {'translator': {}}, lambda *args: None, **kwargs)
    return commands[0]


def test_stage_by_stage_runs_the_backend_in_rounds_that_free_models(tmp_path):
    command = run_pipeline(tmp_path, pages_per_round=40)

    assert command[command.index('--batch-size') + 1] == '40'
    assert '--unload-between-stages' in command


def test_page_by_page_runs_the_backend_as_before(tmp_path):
    command = run_pipeline(tmp_path)

    assert '--batch-size' not in command and '--unload-between-stages' not in command


def test_mode_buttons_and_help_use_the_new_names():
    from app.core.config_loader import ConfigLoader

    loader = ConfigLoader.__new__(ConfigLoader)
    loader.project_base_dir = os.path.dirname(STUDIO_DIR)
    ui_map = loader._load_ui_map()
    help_texts = loader._load_option_help()

    assert ui_map['processing_mode']['values'] == list(pm.MODES)
    assert set(help_texts['processing_mode']) == set(pm.MODES)
    assert ui_map['batch_size']['default'] == str(pm.DEFAULT_PAGES_PER_ROUND)
