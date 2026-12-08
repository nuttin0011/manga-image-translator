"""MangaStudio's LOCAL LLM: the server and its models, Ollama on the CPU, what a job hands the backend, the card."""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

STUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MangaStudio_Data')
sys.path.insert(0, STUDIO_DIR)

from app.core import local_llm as llm  # noqa: E402
from app.core.pipeline import Pipeline  # noqa: E402

CONFIGS_DIR = os.path.join(STUDIO_DIR, 'gpt_configs')
LLM_JOB = {'translator': 'custom_openai', 'llm_model': 'qwen2.5:7b'}


class FakeServer(BaseHTTPRequestHandler):
    """Answers like Ollama (or like LM Studio, without /api/tags); records what it was asked."""
    ollama = True
    requests: list = []

    def _reply(self, status: int, body: dict):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).requests.append(('GET', self.path, None))
        if self.path == '/v1/models':
            self._reply(200, {'data': [{'id': 'qwen2.5:7b'}, {'id': 'vntl-llama3-8b'}]})
        elif self.path == '/api/tags' and type(self).ollama:
            self._reply(200, {'models': [{'name': 'qwen2.5:7b', 'size': 4_683_087_332}]})
        elif self.path == '/api/version' and type(self).ollama:
            self._reply(200, {'version': '0.40.21'})
        else:
            self._reply(404, {'error': 'not found'})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        body['_authorization'] = self.headers.get('Authorization')
        type(self).requests.append(('POST', self.path, body))
        self._reply(200, {'choices': [{'message': {'content': '<|1|>Senpai, wait!'}}]})

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    FakeServer.ollama, FakeServer.requests = True, []
    httpd = ThreadingHTTPServer(('127.0.0.1', 0), FakeServer)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield FakeServer, f'http://127.0.0.1:{httpd.server_address[1]}'
    httpd.shutdown()


def test_an_older_job_gets_the_default_llm_settings():
    settings = llm.llm_settings({'llm_model': 'qwen2.5:7b', 'llm_temperature': ''})

    assert settings['llm_model'] == 'qwen2.5:7b' and settings['llm_server'] == 'Ollama'
    assert settings['llm_timeout'] == 300 and settings['llm_max_lines'] == 20 and settings['llm_free_vram'] is True


@pytest.mark.parametrize('settings, url', [
    ({'llm_device': 'CPU'}, llm.CPU_URL),
    ({'llm_device': 'GPU', 'llm_url': 'http://localhost:11434/v1'}, 'http://localhost:11434/v1'),
    ({'llm_server': 'LM Studio', 'llm_url': ''}, 'http://localhost:1234/v1'),
    ({'llm_server': 'LM Studio', 'llm_device': 'CPU', 'llm_url': 'http://pc:1234/v1'}, 'http://pc:1234/v1'),
])
def test_where_the_requests_go(settings, url):
    assert llm.server_url(settings) == url


def test_the_backend_gets_the_llm_settings_as_variables():
    env = llm.backend_env({**LLM_JOB, 'llm_device': 'CPU', 'llm_timeout': 600, 'llm_max_lines': 10,
                           'llm_temperature': '0.2', 'llm_free_vram': False})

    assert env == {'CUSTOM_OPENAI_API_BASE': llm.CPU_URL, 'CUSTOM_OPENAI_MODEL': 'qwen2.5:7b',
                   'CUSTOM_OPENAI_TIMEOUT': '600', 'CUSTOM_OPENAI_MAX_LINES': '10',
                   'CUSTOM_OPENAI_TEMPERATURE': '0.2', 'CUSTOM_OPENAI_UNLOAD': ''}


def test_other_translators_get_no_llm_settings():
    assert llm.backend_env({'translator': 'sugoi', 'llm_model': 'qwen2.5:7b'}) == {}
    assert llm.context_pages({'translator': 'sugoi', 'llm_context_pages': 2}) == 0


def test_a_chain_step_on_the_llm_counts():
    job = {'translator': 'sugoi', 'enable_translator_chain': True, 'translator_chain': 'sugoi:ENG;custom_openai:THA'}

    assert llm.uses_llm(job) and llm.backend_env(job)['CUSTOM_OPENAI_UNLOAD'] == '1'


def test_models_come_with_their_size_from_ollama(server):
    _, root = server

    models = llm.list_models(root + '/v1')

    assert models == [llm.Model('qwen2.5:7b', 4_683_087_332), llm.Model('vntl-llama3-8b')]
    assert models[0].label == 'qwen2.5:7b · 4.7 GB' and models[1].label == 'vntl-llama3-8b'


def test_a_server_without_ollama_api_still_lists_its_models(server):
    fake, root = server
    fake.ollama = False  # LM Studio

    assert [m.name for m in llm.list_models(root + '/v1')] == ['qwen2.5:7b', 'vntl-llama3-8b']


def test_a_server_that_is_not_running_raises_an_os_error():
    with pytest.raises(OSError):
        llm.list_models('http://127.0.0.1:9/v1', timeout=1)


@pytest.mark.parametrize('device, vram, words', [
    ('GPU', 8.0, 'ลงการ์ดจอได้ทั้งตัว'), ('GPU', 4.0, 'CPU (ช้าลง)'), ('CPU', 8.0, 'แรมเครื่อง'),
])
def test_fit_says_whether_the_model_fits(device, vram, words):
    assert words in llm.fit_text(llm.Model('qwen2.5:7b', 4_683_087_332), vram, device)


def test_presets_ship_with_a_prompt_for_english_and_thai():
    assert {'manga-ja-en.yaml', 'manga-ja-th.yaml'} <= set(llm.prompt_presets(CONFIGS_DIR))
    prompt = llm.system_prompt(os.path.join(CONFIGS_DIR, 'manga-ja-en.yaml'), 'English')
    assert 'senpai' in prompt and '{to_lang}' not in prompt and 'into English' in prompt


def test_the_ollama_section_of_a_preset_comes_first(tmp_path):
    preset = tmp_path / 'p.yaml'
    preset.write_text('chat_system_template: general {to_lang}\nollama:\n  chat_system_template: local {to_lang}\n',
                      encoding='utf-8')

    assert llm.system_prompt(str(preset), 'Thai') == 'local Thai'


def test_the_test_button_translates_one_line_like_the_backend(server):
    fake, root = server

    reply = llm.try_translation(root + '/v1', 'qwen2.5:7b', 'You translate manga.', '先輩、待って！', timeout=5,
                                temperature=0.3, key='secret')

    assert reply == 'Senpai, wait!'
    method, path, body = fake.requests[-1]
    assert (method, path, body['model']) == ('POST', '/v1/chat/completions', 'qwen2.5:7b')
    assert body['temperature'] == 0.3 and body['_authorization'] == 'Bearer secret'
    assert body['messages'] == [{'role': 'system', 'content': 'You translate manga.'},
                                {'role': 'user', 'content': '<|1|>先輩、待って！'}]


def test_the_cpu_server_hides_cuda_and_vulkan():
    env = llm.OllamaServer(llm.CPU_HOST, cpu_only=True).env({'PATH': 'x', 'OLLAMA_MODELS': r'D:\models'})

    assert env['OLLAMA_HOST'] == '127.0.0.1:11435' and env['OLLAMA_MODELS'] == r'D:\models'
    assert env['CUDA_VISIBLE_DEVICES'] == '-1' and env['GGML_VK_VISIBLE_DEVICES'] == '-1'
    assert env['OLLAMA_VULKAN'] == '0'


def test_the_gpu_server_keeps_the_gpus():
    env = llm.OllamaServer('localhost:11434', cpu_only=False).env({'OLLAMA_MODELS': r'D:\models'})

    assert 'CUDA_VISIBLE_DEVICES' not in env and 'OLLAMA_VULKAN' not in env


def test_a_running_server_is_used_not_started_again(server, monkeypatch):
    _, root = server
    monkeypatch.setattr(llm.subprocess, 'Popen', lambda *a, **k: pytest.fail('started a second server'))

    assert llm.OllamaServer(root.removeprefix('http://'), cpu_only=True).ensure_running(lambda *a: None)


def test_without_ollama_installed_the_job_is_told_why(monkeypatch):
    monkeypatch.setattr(llm, 'find_ollama', lambda: None)
    logs = []

    assert not llm.OllamaServer('127.0.0.1:9', cpu_only=True).ensure_running(lambda *a: logs.append(a))
    assert logs[0][0] == 'ERROR' and 'not installed' in logs[0][1]


def test_which_servers_the_app_runs():
    servers = llm.Servers()

    cpu = servers.for_settings({'llm_device': 'CPU'})
    assert (cpu.host, cpu.cpu_only) == (llm.CPU_HOST, True)
    assert servers.for_settings({'llm_device': 'CPU'}) is cpu  # one per host, shared by the card and the jobs
    gpu = servers.for_settings({'llm_device': 'GPU', 'llm_url': 'http://localhost:11434/v1'})
    assert (gpu.host, gpu.cpu_only) == ('localhost:11434', False)
    assert servers.for_settings({'llm_server': 'LM Studio'}) is None
    assert servers.for_settings({'llm_url': 'http://192.168.1.5:11434/v1'}) is None  # someone else's PC


def test_a_job_without_a_model_does_not_start():
    logs = []

    assert not llm.Servers().prepare({'translator': 'custom_openai'}, lambda *a: logs.append(a))
    assert 'Pick a model' in logs[0][1]
    assert llm.Servers().prepare({'translator': 'sugoi'}, lambda *a: None)


def run_job(tmp_path, settings, config=None, prepare=True):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=STUDIO_DIR.rsplit(os.sep, 1)[0]), 'python',
                        str(tmp_path / 'temp'))
    runs = []
    pipeline._execute_subprocess = lambda log, command, env=None: runs.append((command, env)) or True
    pipeline._cleanup_memory = lambda log: None
    pipeline.llm_servers.prepare = lambda s, log: prepare
    job = {'id': 'j1', 'source_path': str(tmp_path / 'in'), 'settings': settings}
    ok = pipeline.run(job, str(tmp_path / 'out'), config or {'translator': {}}, lambda *a: None)
    return ok, runs


def test_a_llm_job_hands_the_backend_its_server_model_and_context(tmp_path):
    ok, runs = run_job(tmp_path, {**LLM_JOB, 'llm_context_pages': 2},
                       {'translator': {'translator': 'custom_openai', 'gpt_config': 'manga-ja-en.yaml'}})

    command, env = runs[0]
    assert ok and env['CUSTOM_OPENAI_MODEL'] == 'qwen2.5:7b'
    assert command[command.index('--context-size') + 1] == '2'


def test_the_prompt_file_reaches_the_backend_as_a_full_path(tmp_path):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=os.path.dirname(STUDIO_DIR)), 'python', str(tmp_path))
    config = {'translator': {'gpt_config': 'manga-ja-en.yaml'}}

    pipeline._resolve_gpt_config(config, lambda *a: None)

    assert config['translator']['gpt_config'] == os.path.join(CONFIGS_DIR, 'manga-ja-en.yaml')


def test_a_missing_prompt_file_is_dropped_with_a_warning(tmp_path):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=os.path.dirname(STUDIO_DIR)), 'python', str(tmp_path))
    config, logs = {'translator': {'gpt_config': 'deleted.yaml'}}, []

    pipeline._resolve_gpt_config(config, lambda *a: logs.append(a))

    assert 'gpt_config' not in config['translator'] and logs[0][0] == 'WARNING'


def test_a_job_whose_llm_server_cannot_start_fails_without_running(tmp_path):
    ok, runs = run_job(tmp_path, LLM_JOB, prepare=False)

    assert not ok and runs == []


def test_other_jobs_run_as_before(tmp_path):
    ok, runs = run_job(tmp_path, {'translator': 'sugoi'})

    command, env = runs[0]
    assert ok and env == {} and '--context-size' not in command


@pytest.fixture(scope='module')
def qt_app():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def card(qt_app):
    from app.ui.llm_card import LocalLlmCard

    widget = LocalLlmCard(CONFIGS_DIR, llm.Servers(), 8.0, lambda *a: None, lambda: 'English')
    changes = []
    widget.setting_changed.connect(lambda key, value: changes.append((key, value)))
    widget.changes = changes
    return widget


def test_the_card_shows_a_saved_job_without_reporting_changes(card):
    card.load({'llm_server': 'Ollama', 'llm_device': 'CPU', 'llm_model': 'qwen2.5:7b',
               'gpt_config': 'manga-ja-th.yaml', 'llm_context_pages': 2, 'llm_max_lines': 10})

    values = card.values()
    assert values['llm_device'] == 'CPU' and values['llm_model'] == 'qwen2.5:7b'
    assert values['gpt_config'] == 'manga-ja-th.yaml' and values['llm_context_pages'] == 2
    assert values['llm_max_lines'] == 10 and card.changes == []
    assert not card.url_edit.isEnabled()  # the CPU server's address is the app's


def test_the_card_lists_the_server_models_and_picks_the_first(card):
    card.load({'llm_model': ''})

    card._show_models([llm.Model('qwen2.5:7b', 4_683_087_332), llm.Model('other')], '')

    assert card.values()['llm_model'] == 'qwen2.5:7b'
    assert ('llm_model', 'qwen2.5:7b') in card.changes
    assert 'เชื่อมต่อแล้ว' in card.status.text() and 'ลงการ์ดจอได้ทั้งตัว' in card.fit_label.text()


def test_a_saved_model_the_server_lacks_stays_chosen(card):
    card.load({'llm_model': 'gone:7b'})

    card._show_models([llm.Model('qwen2.5:7b')], '')

    assert card.values()['llm_model'] == 'gone:7b'


def test_lm_studio_runs_where_the_user_put_it(card):
    card.load({'llm_server': 'Ollama'})
    lm_studio = next(b for b in card.server_group.buttons() if b.property('value') == 'LM Studio')
    card.refresh = lambda start_server: None  # no network in this test

    lm_studio.click()

    assert ('llm_server', 'LM Studio') in card.changes and ('llm_url', 'http://localhost:1234/v1') in card.changes
    assert not any(b.isEnabled() for b in card.device_group.buttons())


def test_a_bad_temperature_falls_back_to_the_prompt(card):
    card.temperature_edit.setText('hot')

    card._on_temperature_edited()

    assert card.changes[-1] == ('llm_temperature', '') and card.temperature_edit.text() == ''


def test_the_card_shows_only_for_the_local_llm_and_takes_over_the_prompt_box(card):
    from PySide6.QtWidgets import QComboBox, QWidget
    from app.ui.main_window import TranslatorStudioApp

    translator = QComboBox()
    translator.addItems(['sugoi', 'custom_openai'])
    gpt_row = QWidget()
    owner = SimpleNamespace(llm_card=card, current_settings={},
                            setting_widgets={'translator': translator, 'gpt_config': QWidget(gpt_row)})
    refreshed = []
    card.refresh = lambda start_server: refreshed.append(start_server)
    card.hide()

    translator.setCurrentText('custom_openai')
    TranslatorStudioApp._update_llm_card_visibility(owner)
    assert not card.isHidden() and gpt_row.isHidden()
    assert refreshed == [False]  # it looks for the server, without starting one

    translator.setCurrentText('sugoi')
    TranslatorStudioApp._update_llm_card_visibility(owner)
    assert card.isHidden() and not gpt_row.isHidden()


def test_a_card_change_goes_into_the_job_settings_and_the_prompt_box(qt_app):
    from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QWidget
    from app.ui.main_window import TranslatorStudioApp

    container = QWidget()
    QHBoxLayout(container).addWidget(QLineEdit())
    owner = SimpleNamespace(current_settings={}, setting_widgets={'gpt_config': container})

    TranslatorStudioApp._on_llm_setting_changed(owner, 'llm_model', 'qwen2.5:7b')
    TranslatorStudioApp._on_llm_setting_changed(owner, 'gpt_config', 'manga-ja-th.yaml')

    assert owner.current_settings == {'llm_model': 'qwen2.5:7b', 'gpt_config': 'manga-ja-th.yaml'}
    assert container.findChild(QLineEdit).text() == 'manga-ja-th.yaml'


def test_numbers_show_western_digits_whatever_the_windows_locale(card):
    card.timeout_spin.setValue(300)

    assert card.timeout_spin.text() == '300 s' and card.context_spin.locale().name() == 'C'



@pytest.mark.parametrize('url', ['', 'file:///C:/secret.txt', 'localhost:11434', 'http://localhost:abc/v1'])
def test_a_job_with_an_unusable_server_url_does_not_start(url):
    logs = []

    ok = llm.Servers().prepare({**LLM_JOB, 'llm_server': 'Custom', 'llm_url': url}, lambda *a: logs.append(a))

    assert not ok and 'Server URL' in logs[0][1]


def test_an_answer_that_is_not_a_model_list_is_an_error(monkeypatch):
    monkeypatch.setattr(llm, '_get_json', lambda url, timeout: ['not', 'a', 'dict'])

    with pytest.raises(ValueError):
        llm.list_models('http://localhost:11434/v1')


def test_two_threads_asking_at_once_start_one_server(monkeypatch):
    import time as time_module
    started = []

    class FakeProcess:
        pid = 1

        def poll(self):
            return None

    def popen(*args, **kwargs):
        started.append(args)
        time_module.sleep(0.2)
        return FakeProcess()

    monkeypatch.setattr(llm.subprocess, 'Popen', popen)
    monkeypatch.setattr(llm, 'is_up', lambda root, timeout=1.0: bool(started))
    server = llm.OllamaServer(llm.CPU_HOST, cpu_only=True, exe='ollama.exe')
    threads = [threading.Thread(target=server.ensure_running, args=(lambda *a: None,)) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(started) == 1


def test_stopping_the_server_also_stops_the_model_runner_it_started(monkeypatch):
    runs = []

    class FakeProcess:
        pid = 4321

        def poll(self):
            return None

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(llm.subprocess, 'run', lambda command, **kwargs: runs.append(command))
    monkeypatch.setattr(llm.os, 'name', 'nt')
    server = llm.OllamaServer(llm.CPU_HOST, cpu_only=True)
    server.process = FakeProcess()

    server.stop()

    assert runs == [['taskkill', '/T', '/F', '/PID', '4321']] and server.process is None


def test_the_api_key_comes_from_the_project_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv('CUSTOM_OPENAI_API_KEY', raising=False)
    (tmp_path / '.env').write_text('CUSTOM_OPENAI_API_KEY=from-dotenv\n', encoding='utf-8')

    assert llm.api_key(str(tmp_path)) == 'from-dotenv'
    assert llm.api_key(str(tmp_path / 'nowhere')) == 'ollama'


def test_the_preset_temperature_is_what_the_test_uses():
    assert llm.preset_temperature(os.path.join(CONFIGS_DIR, 'manga-ja-en.yaml')) == 0.3
    assert llm.preset_temperature('missing.yaml') == 0.5


def test_a_failing_model_lookup_shows_why_instead_of_hanging(card):
    shown = []
    card._models_ready.disconnect()
    card._models_ready.connect(lambda models, error, refresh_id: shown.append((models, error)))
    card.servers.for_settings = lambda settings: (_ for _ in ()).throw(RuntimeError('odd URL'))

    card._fetch_models(card.values(), True, 1)

    assert shown == [(None, 'ต่อไม่ได้ (odd URL)')]


def test_a_failing_test_translation_gives_the_button_back(card):
    card.servers.for_settings = lambda settings: (_ for _ in ()).throw(RuntimeError('boom'))
    card.test_button.setEnabled(False)
    done = []
    card._test_done.connect(lambda text, ok: done.append((text, ok)))

    card._translate(card.values(), 'prompt', 'text', 0.3)

    assert done == [('แปลไม่ได้: boom', False)] and card.test_button.isEnabled()


def test_an_answer_from_a_server_the_user_left_is_ignored(card):
    card.load({'llm_model': ''})
    card._refresh_id = 2

    card._show_models([llm.Model('from-the-old-server')], '', 1)

    assert card.model_combo.count() == 0
