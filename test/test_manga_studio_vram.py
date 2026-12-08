"""MangaStudio and VRAM: free what the app holds before a run, one model user at a time, ask when too little is free."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

STUDIO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'MangaStudio_Data')
sys.path.insert(0, STUDIO_DIR)

from app.core import local_llm as llm  # noqa: E402
from app.core import vram  # noqa: E402
from app.core.pipeline import Pipeline  # noqa: E402

CONFIGS_DIR = os.path.join(STUDIO_DIR, 'gpt_configs')
GB = 1_000_000_000


# --- what nvidia-smi says ------------------------------------------------------------------------------------

def test_nvidia_smi_numbers_become_gigabytes():
    memory = vram.parse_nvidia_smi('1843, 8188\n')

    assert round(memory.used_gb, 1) == 1.8 and round(memory.total_gb, 1) == 8.0
    assert round(memory.free_gb, 1) == 6.2


@pytest.mark.parametrize('text', ['', 'N/A, N/A', 'No devices were found'])
def test_an_answer_without_numbers_is_no_reading(text):
    assert vram.parse_nvidia_smi(text) is None


def test_without_nvidia_smi_there_is_no_reading(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError('nvidia-smi')

    monkeypatch.setattr(vram.subprocess, 'run', missing)

    assert vram.gpu_memory() is None


def test_the_reading_comes_from_nvidia_smi(monkeypatch):
    asked = []

    def run(command, **kwargs):
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, stdout='6000, 8188\n', stderr='')

    monkeypatch.setattr(vram.subprocess, 'run', run)

    assert round(vram.gpu_memory().used_gb, 1) == 5.9 and asked[0][0] == 'nvidia-smi'


@pytest.mark.parametrize('settings, on_gpu', [
    ({'processing_device': 'NVIDIA GPU', 'translator': 'sugoi'}, True),
    ({'processing_device': 'CPU', 'translator': 'sugoi'}, False),
    ({'processing_device': 'CPU', 'translator': 'custom_openai', 'llm_device': 'GPU'}, True),
    ({'processing_device': 'CPU', 'translator': 'custom_openai', 'llm_device': 'CPU'}, False),
    ({'processing_device': 'CPU', 'translator': 'custom_openai', 'llm_server': 'LM Studio'}, False),
])
def test_a_job_uses_the_gpu_through_its_image_models_or_its_llm(settings, on_gpu):
    assert vram.uses_gpu(settings) is on_gpu


def test_too_little_is_below_the_room_a_run_needs():
    assert vram.too_little(vram.GpuMemory(used_gb=6.5, total_gb=8.0))
    assert not vram.too_little(vram.GpuMemory(used_gb=1.8, total_gb=8.0))
    assert not vram.too_little(None)  # no reading: nothing to warn about


@pytest.mark.parametrize('running, visual, llm_test, busy', [
    (False, False, False, False), (True, False, False, True), (False, True, False, True), (False, False, True, True),
])
def test_one_thing_loads_models_at_a_time(running, visual, llm_test, busy):
    assert (vram.busy_reason(running, visual, llm_test) is not None) is busy


# --- freeing Ollama ----------------------------------------------------------------------------------------

class FakeOllama(BaseHTTPRequestHandler):
    """/api/ps and unloading, like Ollama: keep_alive 0 drops a model."""
    loaded: list = []
    requests: list = []
    fail_unload = False

    def _reply(self, body: dict, status: int = 200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).requests.append(('GET', self.path, None))
        self._reply({'models': type(self).loaded})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).requests.append(('POST', self.path, body))
        if type(self).fail_unload:
            self._reply({'error': 'busy'}, 500)
            return
        if body.get('keep_alive') == 0:
            type(self).loaded = [m for m in type(self).loaded if m['name'] != body['model']]
        self._reply({'done': True, 'done_reason': 'unload'})

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    FakeOllama.loaded, FakeOllama.requests, FakeOllama.fail_unload = [], [], False
    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield FakeOllama, f'http://127.0.0.1:{server.server_address[1]}'
    server.shutdown()


def loaded(name: str, size_vram: int) -> dict:
    return {'name': name, 'model': name, 'size': 5 * GB, 'size_vram': size_vram}


def posts(fake) -> list:
    return [body for method, _, body in fake.requests if method == 'POST']


def test_freeing_vram_unloads_every_model_on_the_gpu(ollama):
    fake, root = ollama
    fake.loaded = [loaded('qwen2.5:7b', 5 * GB), loaded('llama3:8b', 2 * GB)]

    freed = llm.free_vram(lambda *a: None, roots=(root,))

    assert sorted(freed) == ['llama3:8b', 'qwen2.5:7b'] and fake.loaded == []
    assert {'model': 'qwen2.5:7b', 'keep_alive': 0} in posts(fake)


def test_a_model_in_ram_only_is_left_alone(ollama):
    fake, root = ollama
    fake.loaded = [loaded('qwen2.5:7b', 0)]  # the CPU server

    assert llm.free_vram(lambda *a: None, roots=(root,)) == [] and posts(fake) == []


def test_freeing_with_no_ollama_running_does_nothing():
    assert llm.free_vram(lambda *a: None, roots=('http://127.0.0.1:9',)) == []


def test_a_model_that_will_not_unload_is_not_waited_for(ollama):
    import time

    fake, root = ollama
    fake.loaded, fake.fail_unload = [loaded('qwen2.5:7b', 5 * GB)], True
    logs = []
    began = time.monotonic()

    assert llm.free_vram(lambda *a: logs.append(a), roots=(root,)) == []
    assert time.monotonic() - began < llm.UNLOAD_WAIT_S / 3 and logs[0][0] == 'WARNING'


def test_the_vram_ollama_holds_is_counted_like_nvidia_smi(ollama):
    fake, root = ollama
    fake.loaded = [loaded('qwen2.5:7b', 5 * llm.BYTES_PER_GIB), loaded('in-ram', 0)]

    assert llm.vram_held_gb((root,)) == 5.0


def test_a_job_on_another_local_port_has_its_ollama_freed_too():
    custom = {'translator': 'custom_openai', 'llm_url': 'http://127.0.0.1:12000/v1'}
    remote = {'translator': 'custom_openai', 'llm_url': 'http://192.168.1.5:11434/v1'}

    roots = llm.local_roots([custom, remote])

    assert 'http://127.0.0.1:12000' in roots and not any('192.168' in r for r in roots)
    assert set(llm.LOCAL_OLLAMA_ROOTS) <= set(roots)


def test_a_failure_while_freeing_never_stops_the_run(monkeypatch):
    logs = []
    monkeypatch.setattr(vram.local_llm, 'free_vram', lambda log, roots: (_ for _ in ()).throw(RuntimeError('cut off')))
    monkeypatch.setattr(vram, 'gpu_memory', lambda: vram.GpuMemory(1.8, 8.0))

    memory = vram.free_for_jobs([{'processing_device': 'NVIDIA GPU'}], lambda *a: logs.append(a))

    assert memory.total_gb == 8.0 and logs[0][0] == 'WARNING'


def test_start_counts_what_ollama_holds_as_free_without_unloading(monkeypatch):
    unloaded = []
    monkeypatch.setattr(vram, 'gpu_memory', lambda: vram.GpuMemory(6.5, 8.0))
    monkeypatch.setattr(vram.local_llm, 'vram_held_gb', lambda roots: 5.0)
    monkeypatch.setattr(vram.local_llm, 'free_vram', lambda *a: unloaded.append(a))

    memory = vram.check_before_run([{'processing_device': 'NVIDIA GPU'}], lambda *a: None)

    assert memory.used_gb == 1.5 and not vram.too_little(memory) and unloaded == []


def test_free_model_matches_a_name_without_a_tag(ollama):
    fake, root = ollama
    fake.loaded = [loaded('qwen2.5:latest', 5 * GB)]

    assert llm.free_model(root, 'qwen2.5') and fake.loaded == []


def test_free_model_never_asks_for_a_model_that_is_not_loaded(ollama):
    fake, root = ollama

    assert not llm.free_model(root, 'qwen2.5:7b') and posts(fake) == []  # a POST would load it first


def test_before_a_run_the_app_frees_ollama_then_reads_the_card(monkeypatch):
    calls = []
    monkeypatch.setattr(vram.local_llm, 'free_vram', lambda log, roots: calls.append('free') or [])
    monkeypatch.setattr(vram, 'gpu_memory', lambda: calls.append('read') or vram.GpuMemory(1.8, 8.0))

    memory = vram.free_for_jobs([{'processing_device': 'NVIDIA GPU'}], lambda *a: None)

    assert calls == ['free', 'read'] and memory.total_gb == 8.0


def test_a_cpu_run_frees_ollama_but_does_not_read_the_card(monkeypatch):
    calls = []
    monkeypatch.setattr(vram.local_llm, 'free_vram', lambda log, roots: calls.append('free') or [])
    monkeypatch.setattr(vram, 'gpu_memory', lambda: calls.append('read'))

    assert vram.free_for_jobs([{'processing_device': 'CPU'}], lambda *a: None) is None and calls == ['free']


# --- the card ----------------------------------------------------------------------------------------------

@pytest.fixture(scope='module')
def qt_app():
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QtWidgets = pytest.importorskip('PySide6.QtWidgets')
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def card(qt_app):
    from app.ui.llm_card import LocalLlmCard

    return LocalLlmCard(CONFIGS_DIR, llm.Servers(), 8.0, lambda *a: None, lambda: 'English')


def test_while_busy_the_card_cannot_translate_and_says_why(card):
    card.set_busy('a job is running')

    assert not card.test_button.isEnabled() and not card.busy_note.isHidden()
    assert 'a job is running' in card.busy_note.text()

    card.set_busy(None)

    assert card.test_button.isEnabled() and card.busy_note.isHidden()


def test_while_busy_refresh_lists_models_without_starting_ollama(card, monkeypatch):
    from app.ui import llm_card

    started = []

    class RunNow:
        def __init__(self, target, args, daemon):
            self.target, self.args = target, args

        def start(self):
            started.append(self.args[1])  # start_server

    monkeypatch.setattr(llm_card.threading, 'Thread', RunNow)
    card.set_busy('a job is running')
    card.refresh(start_server=True)
    card.set_busy(None)
    card.refresh(start_server=True)

    assert started == [False, True]


def test_the_card_reports_its_test_so_the_window_can_hold_start(card, monkeypatch):
    from app.ui import llm_card

    running = []
    card.test_running.connect(running.append)
    monkeypatch.setattr(llm_card.threading, 'Thread', lambda **kwargs: SimpleNamespace(start=lambda: None))
    card.model_combo.addItem('qwen2.5:7b', 'qwen2.5:7b')

    card.run_test()
    card._on_test_done('Senpai, wait!', True)

    assert running == [True, False] and card.test_button.isEnabled()


@pytest.mark.parametrize('free_vram, server, freed', [
    (True, 'Ollama', True), (False, 'Ollama', False), (True, 'LM Studio', False),
])
def test_after_a_test_the_model_leaves_memory_when_the_job_would_free_it(card, monkeypatch, free_vram, server, freed):
    asked = []
    monkeypatch.setattr(llm, 'try_translation', lambda *a, **k: 'Senpai, wait!')
    monkeypatch.setattr(llm, 'free_model', lambda root, model: asked.append((root, model)) or True)
    card.servers.for_settings = lambda settings: None
    settings = {**card.values(), 'llm_model': 'qwen2.5:7b', 'llm_free_vram': free_vram, 'llm_server': server,
                'llm_url': 'http://localhost:11434/v1'}
    done = []
    card._test_done.connect(lambda text, ok: done.append(ok))

    card._translate(settings, 'prompt', 'text', 0.3)

    assert done == [True] and asked == ([('http://localhost:11434', 'qwen2.5:7b')] if freed else [])


def test_a_failing_free_still_gives_the_button_back(card, monkeypatch):
    monkeypatch.setattr(llm, 'try_translation', lambda *a, **k: 'ok')
    monkeypatch.setattr(llm, 'free_model', lambda root, model: (_ for _ in ()).throw(OSError('gone')))
    card.servers.for_settings = lambda settings: None
    done = []
    card._test_done.connect(lambda text, ok: done.append((text, ok)))

    card._translate({**card.values(), 'llm_model': 'm', 'llm_free_vram': True}, 'prompt', 'text', 0.3)

    assert done == [('ok', True)]


# --- the window --------------------------------------------------------------------------------------------

def window(qt_app, card, **state):
    from PySide6.QtWidgets import QPushButton

    owner = SimpleNamespace(is_running_pipeline=False, _visual_test_running=False, _llm_test_running=False,
                            test_image_path='page.png', start_button=QPushButton(), stop_button=QPushButton(),
                            run_test_button=QPushButton(), llm_card=card)
    for key, value in state.items():
        setattr(owner, key, value)
    return owner


@pytest.mark.parametrize('state, start, run_test, card_busy', [
    ({}, True, True, False),
    ({'is_running_pipeline': True}, False, False, True),
    ({'_visual_test_running': True}, False, False, True),
    ({'_llm_test_running': True}, False, False, False),  # the card holds its own button while it tests
    ({'test_image_path': None}, True, False, False),
])
def test_start_run_test_and_translate_follow_who_is_using_the_gpu(qt_app, card, state, start, run_test, card_busy):
    from app.ui.main_window import TranslatorStudioApp

    owner = window(qt_app, card, **state)

    TranslatorStudioApp._refresh_busy_state(owner)

    assert owner.start_button.isEnabled() is start and owner.run_test_button.isEnabled() is run_test
    assert (card.busy_reason is not None) is card_busy
    assert owner.stop_button.isEnabled() is owner.is_running_pipeline


def start_owner(qt_app, card, monkeypatch, memory, answer):
    from app.ui import main_window

    started, asked = [], []
    monkeypatch.setattr(main_window.vram, 'check_before_run', lambda settings, log: memory)
    monkeypatch.setattr(main_window.threading, 'Thread',
                        lambda target, daemon: SimpleNamespace(start=lambda: started.append(target)))
    monkeypatch.setattr(main_window.QMessageBox, 'question', lambda *a, **k: asked.append(a[1]) or answer)
    monkeypatch.setattr(main_window.QMessageBox, 'information', lambda *a, **k: asked.append(a[1]))
    owner = window(qt_app, card, job_queue=[{'status': 'Ready', 'settings': {'processing_device': 'NVIDIA GPU'}}],
                   _stopped_by_user=True, _run_pipeline='run', log=lambda *a: None)
    owner._toggle_ui_state = lambda running, job_id=None: setattr(owner, 'is_running_pipeline', running)
    owner._refresh_busy_state = lambda: None
    owner._vram_ok_to_start = lambda settings: main_window.TranslatorStudioApp._vram_ok_to_start(owner, settings)
    return owner, started, asked


def test_with_enough_vram_start_runs_without_asking(qt_app, card, monkeypatch):
    from app.ui.main_window import TranslatorStudioApp

    owner, started, asked = start_owner(qt_app, card, monkeypatch, vram.GpuMemory(1.8, 8.0), None)

    TranslatorStudioApp._start_pipeline_thread(owner)

    assert started == ['run'] and asked == []


@pytest.mark.parametrize('answer, runs', [('yes', True), ('no', False)])
def test_with_too_little_vram_start_asks_first(qt_app, card, monkeypatch, answer, runs):
    from PySide6.QtWidgets import QMessageBox
    from app.ui.main_window import TranslatorStudioApp

    reply = QMessageBox.StandardButton.Yes if answer == 'yes' else QMessageBox.StandardButton.No
    owner, started, asked = start_owner(qt_app, card, monkeypatch, vram.GpuMemory(6.5, 8.0), reply)

    TranslatorStudioApp._start_pipeline_thread(owner)

    assert len(asked) == 1 and (started == ['run']) is runs and owner.is_running_pipeline is runs


def test_start_waits_while_a_test_holds_the_gpu(qt_app, card, monkeypatch):
    from app.ui.main_window import TranslatorStudioApp

    owner, started, asked = start_owner(qt_app, card, monkeypatch, vram.GpuMemory(1.8, 8.0), None)
    owner._llm_test_running = True

    TranslatorStudioApp._start_pipeline_thread(owner)

    assert started == [] and len(asked) == 1


def test_a_card_test_still_running_keeps_start_held_after_a_run(qt_app, card):
    from app.ui.main_window import TranslatorStudioApp

    owner = window(qt_app, card, _llm_test_running=True)
    owner._toggle_ui_state = lambda running, job_id=None: owner.start_button.setEnabled(not running)
    owner._refresh_busy_state = lambda: TranslatorStudioApp._refresh_busy_state(owner)

    TranslatorStudioApp._unlock_after_run(owner)

    assert not owner.start_button.isEnabled()


def test_a_visual_test_that_breaks_still_gives_the_buttons_back(qt_app, card):
    from app.ui.main_window import TranslatorStudioApp

    finished, logs = [], []
    owner = SimpleNamespace(_run_visual_test=lambda: 1 / 0, log=lambda *a: logs.append(a),
                            visual_test_finished_signal=SimpleNamespace(emit=lambda: finished.append(True)))

    TranslatorStudioApp._visual_test_worker(owner)

    assert finished == [True] and logs[0][0] == 'ERROR'


def test_stop_while_models_are_freed_never_starts_the_backend(qt_app, card, tmp_path):
    from app.ui.main_window import TranslatorStudioApp

    source = tmp_path / 'Manga'
    source.mkdir()
    (source / '001.png').write_bytes(b'')
    runs = []
    job = {'id': 'j1', 'name': 'Manga', 'status': 'Ready', 'job_type': 'T', 'source_path': str(source),
           'settings': {'processing_mode': 'Page by page', 'target_lang': 'ENG'}}
    owner = SimpleNamespace(
        job_queue=[job], history_queue=[], is_running_pipeline=True, _stopped_by_user=False, detected_vram_gb=8.0,
        currently_processing_job_id=None, temp_dir=str(tmp_path / 'temp'), log=lambda *a: None,
        _update_job_list_ui=lambda: None, _update_history_list_ui=lambda: None,
        _toggle_ui_state=lambda running, job_id=None: None, _build_final_config_for_job=lambda job: {},
        pipeline=SimpleNamespace(run=lambda *a, **k: runs.append(a) or True),
        pipeline_finished_signal=SimpleNamespace(emit=lambda: None))
    owner._free_vram_for_job = lambda settings: setattr(owner, '_stopped_by_user', True)  # Stop pressed meanwhile

    TranslatorStudioApp._run_pipeline(owner)

    assert runs == [] and job['status'] == 'Stopped' and owner.history_queue == [job]


# --- the pipeline ------------------------------------------------------------------------------------------

def test_a_run_waits_for_its_own_process_even_if_another_takes_the_slot(tmp_path):
    pipeline = Pipeline(SimpleNamespace(project_base_dir=os.path.dirname(STUDIO_DIR)), 'python', str(tmp_path))
    other = SimpleNamespace(poll=lambda: None)

    def log(level, text):
        if level == 'RAW':
            pipeline.process = other  # what a second run used to do

    ok = pipeline._execute_subprocess(log, [sys.executable, '-c', 'print("page 1 done")'])

    assert ok and pipeline.process is other  # its own run ended; the other one is still the one to stop
