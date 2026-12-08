"""custom_openai with a local LLM server: request size, settings from the environment, context, freeing the model."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from manga_translator import manga_translator as mt
from manga_translator.config import Config
from manga_translator.translators import custom_openai as co
from manga_translator.translators import translator_cache
from manga_translator.mode.local import MangaTranslatorLocal


def llm(monkeypatch, **env) -> co.CustomOpenAiTranslator:
    """A translator built with these CUSTOM_OPENAI_* settings (timeout, max_lines, temperature, unload)."""
    for name in ('TIMEOUT', 'MAX_LINES', 'TEMPERATURE', 'UNLOAD'):
        monkeypatch.setattr(co, f'CUSTOM_OPENAI_{name}', str(env.get(name.lower(), '')))
    return co.CustomOpenAiTranslator()


def test_requests_hold_at_most_max_lines_lines(monkeypatch):
    translator = llm(monkeypatch, max_lines=2)

    assert list(translator._request_spans(['a', 'b', 'c', 'd', 'e'])) == [(0, 2), (2, 4), (4, 5)]


def test_a_long_round_is_split_into_full_requests_not_one_line_each(monkeypatch):
    translator = llm(monkeypatch)
    lines = ['あ' * 20] * 400  # 8000 characters: a 50-page round

    spans = list(translator._request_spans(lines))

    assert [end - start for start, end in spans] == [204, 196]  # 204 * 20 = 4080 characters, the most that fit
    assert spans[0][0] == 0 and spans[-1][1] == 400


def test_every_request_is_numbered_from_one(monkeypatch):
    translator = llm(monkeypatch, max_lines=2)

    prompts = list(translator._assemble_prompts('JPN', 'English', ['一', '二', '三']))

    assert prompts == [('<|1|>一\n<|2|>二', 2), ('<|1|>三', 1)]


def test_settings_come_from_the_environment(monkeypatch):
    translator = llm(monkeypatch, timeout=300, temperature=0.1, unload=1)

    assert translator._TIMEOUT == 300
    assert translator.temperature == 0.1
    assert translator.unload_after_translating


@pytest.mark.parametrize('timeout', ['', 'abc', '0', '-5'])
def test_an_unusable_timeout_keeps_the_default(monkeypatch, timeout):
    translator = llm(monkeypatch, timeout=timeout)

    assert translator._TIMEOUT == co.CustomOpenAiTranslator._TIMEOUT


def test_without_a_temperature_the_prompt_preset_decides(monkeypatch):
    translator = llm(monkeypatch)
    translator.config = OmegaConf.create({'temperature': 0.25})  # as loaded from a gpt_config file

    assert translator.temperature_override is None and translator.max_lines is None
    assert translator.temperature == 0.25


@pytest.mark.parametrize('base, root', [
    ('http://localhost:11434/v1', 'http://localhost:11434'),
    ('http://127.0.0.1:11435/v1/', 'http://127.0.0.1:11435'),
    ('http://localhost:1234', 'http://localhost:1234'),
])
def test_ollama_root(base, root):
    assert co.ollama_root(base) == root


@pytest.mark.asyncio
async def test_earlier_pages_go_with_each_request(monkeypatch):
    translator = llm(monkeypatch)
    sent = []

    async def create(**kwargs):
        sent.append(kwargs['messages'])
        message = SimpleNamespace(content='<|1|>Hello')
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=5))

    monkeypatch.setattr(translator.client.chat.completions, 'create', create)
    translator.set_prev_context('Here are the previous translation results for reference:\n<|1|>Senpai!')

    assert await translator._translate('JPN', 'English', ['こんにちは']) == ['Hello']
    assert {'role': 'system', 'content': translator.prev_context} in sent[0]


def test_the_translator_gets_the_earlier_pages_when_context_is_on():
    translator = MangaTranslatorLocal({'kernel_size': 3, 'context_size': 1})
    translator.all_page_translations = [{'a': 'Old page'}, {'b': 'Senpai, wait!'}]
    config = Config.model_validate({'translator': {'translator': 'custom_openai'}})

    translator._give_llm_prev_context(config)

    prev = translator_cache[config.translator.translator].prev_context
    assert 'Senpai, wait!' in prev and 'Old page' not in prev


class FakeOllama(BaseHTTPRequestHandler):
    loaded: list = []
    requests: list = []

    def _reply(self, body: dict):
        data = json.dumps(body).encode()
        self.send_response(200 if self.path.startswith('/api/') else 404)  # LM Studio has no /api/...
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        type(self).requests.append(('GET', self.path, None))
        self._reply({'models': [{'name': m, 'model': m} for m in type(self).loaded]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        type(self).requests.append(('POST', self.path, body))
        self._reply({'done': True})

    def log_message(self, *args):
        pass


@pytest.fixture
def ollama():
    FakeOllama.loaded, FakeOllama.requests = [], []
    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeOllama)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield FakeOllama, f'http://127.0.0.1:{server.server_address[1]}/v1'
    server.shutdown()


@pytest.mark.asyncio
async def test_unload_frees_a_loaded_model_from_ollama(monkeypatch, ollama):
    fake, base = ollama
    fake.loaded = ['qwen2.5:7b']
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = base
    translator.model = 'qwen2.5:7b'

    await translator.unload()

    assert fake.requests == [('GET', '/api/ps', None),
                             ('POST', '/api/generate', {'model': 'qwen2.5:7b', 'keep_alive': 0})]


@pytest.mark.asyncio
async def test_unload_leaves_a_model_that_is_not_loaded_alone(monkeypatch, ollama):
    fake, base = ollama
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = base
    translator.model = 'qwen2.5:7b'

    await translator.unload()

    assert [r[0] for r in fake.requests] == ['GET']  # a POST would make Ollama load it first


@pytest.mark.asyncio
async def test_without_the_setting_unload_does_not_contact_the_server(monkeypatch, ollama):
    fake, base = ollama
    fake.loaded = ['qwen2.5:7b']
    translator = llm(monkeypatch)
    translator.client.base_url = base

    await translator.unload()

    assert fake.requests == []


@pytest.mark.asyncio
async def test_unload_on_a_server_that_cannot_unload_only_warns(monkeypatch):
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = 'http://127.0.0.1:9/v1'  # nothing listens there

    await translator.unload()  # no exception: a missing server must not stop the job


@pytest.mark.asyncio
async def test_stage_by_stage_frees_the_llm_through_its_own_unload(monkeypatch, ollama):
    fake, base = ollama
    fake.loaded = ['qwen2.5:7b']
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = base
    translator.model = 'qwen2.5:7b'
    monkeypatch.setitem(mt.MODEL_CACHES['translation'], 'fake-custom-openai', translator)

    await MangaTranslatorLocal({'kernel_size': 3})._unload_stage_models(('translation',))

    assert ('POST', '/api/generate', {'model': 'qwen2.5:7b', 'keep_alive': 0}) in fake.requests



@pytest.mark.asyncio
async def test_a_model_named_without_a_tag_matches_ollamas_latest(monkeypatch, ollama):
    fake, base = ollama
    fake.loaded = ['qwen2.5:latest']
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = base
    translator.model = 'qwen2.5'

    await translator.unload()

    assert fake.requests[-1] == ('POST', '/api/generate', {'model': 'qwen2.5', 'keep_alive': 0})


@pytest.mark.asyncio
async def test_a_server_that_cannot_unload_is_asked_only_once(monkeypatch, ollama):
    fake, base = ollama
    translator = llm(monkeypatch, unload=1)
    translator.client.base_url = base + '/missing'  # every request fails, like LM Studio's /api/ps

    await translator.unload()
    await translator.unload()

    assert not translator.unload_after_translating and len(fake.requests) == 1
