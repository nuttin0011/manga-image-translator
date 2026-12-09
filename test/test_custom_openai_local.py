"""custom_openai with a local LLM server: request size, settings from the environment, context, freeing the model."""

import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from manga_translator import manga_translator as mt
from manga_translator.config import Config, Translator, TranslatorChain
from manga_translator.translators import custom_openai as co
from manga_translator.translators import dispatch as dispatch_translation, get_translator
from manga_translator.translators import prepare as prepare_translation, translator_cache
from manga_translator.mode.local import MangaTranslatorLocal

REFINE_PRESET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                             'MangaStudio_Data', 'gpt_configs', 'refine-ja-en.yaml')


def llm(monkeypatch, **env) -> co.CustomOpenAiTranslator:
    """A translator built with these CUSTOM_OPENAI_* settings (timeout, max_lines, temperature, unload, mode)."""
    for name in ('TIMEOUT', 'MAX_LINES', 'TEMPERATURE', 'UNLOAD', 'MODE'):
        monkeypatch.setattr(co, f'CUSTOM_OPENAI_{name}', str(env.get(name.lower(), '')))
    return co.CustomOpenAiTranslator()


def answer_with(monkeypatch, translator: co.CustomOpenAiTranslator, reply: str) -> list:
    """Every request the translator sends gets this reply; the messages of each request are returned."""
    sent = []

    async def create(**kwargs):
        sent.append(kwargs['messages'])
        message = SimpleNamespace(content=reply)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(total_tokens=5))

    monkeypatch.setattr(translator.client.chat.completions, 'create', create)
    return sent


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


def test_a_chain_step_on_the_llm_gets_the_earlier_pages_too():
    translator = MangaTranslatorLocal({'kernel_size': 3, 'context_size': 1})
    translator.all_page_translations = [{'b': 'Senpai, wait!'}]
    config = Config.model_validate({'translator': {'translator_chain': 'sugoi:ENG;custom_openai:ENG'}})
    get_translator(Translator.custom_openai).set_prev_context('')

    translator._give_llm_prev_context(config)

    assert config.translator.translator == Translator.sugoi  # MangaStudio leaves the default there with a chain
    assert 'Senpai, wait!' in get_translator(Translator.custom_openai).prev_context


def test_earlier_pages_go_as_plain_lines_so_they_are_not_answered(monkeypatch):
    translator = llm(monkeypatch)

    translator.set_prev_context('Here are the previous translation results for reference:\n<|1|>Senpai!\n<|2|>Wait.')

    assert translator.prev_context == f'{co.CONTEXT_HEADER}\n- Senpai!\n- Wait.'


# --- Refine: polish the draft of the chain step before, with the source beside it -------------------------------

@pytest.mark.asyncio
async def test_refine_sends_each_draft_line_beside_its_source(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    sent = answer_with(monkeypatch, translator, "<|1|>Senpai, wait!\n<|2|>She's late again.")
    translator.set_source(['先輩、待って！', '…', '彼女、また遅刻'], 'ENG')

    result = await translator.translate('auto', 'ENG', ['Senior, wait!', '', 'He is late again.'])

    assert result == ['Senpai, wait!', '', "She's late again."]  # the empty draft line is not sent
    messages = sent[0]
    assert messages[0] == {'role': 'system', 'content': co.REFINE_SYSTEM_TEMPLATE.format(to_lang='English')}
    assert {'role': 'user', 'content': co.REFINE_CHAT_SAMPLE['English'][0]} in messages
    assert messages[-1] == {'role': 'user', 'content': (
        'Source text, for reference:\n1. 先輩、待って！\n2. 彼女、また遅刻\n\n'
        'Draft to polish:\n<|1|>Senior, wait!\n<|2|>He is late again.')}


@pytest.mark.asyncio
async def test_a_line_the_llm_leaves_out_keeps_its_draft(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    answer_with(monkeypatch, translator, "<|1|>Senpai, wait!\n<|2|>She's late again.")
    translator.set_source(['先輩、待って！', '彼女、また遅刻', 'うん'], 'ENG')

    result = await translator.translate('auto', 'ENG', ['Senior, wait!', 'He is late again.', 'Yeah.'])

    assert result == ['Senpai, wait!', "She's late again.", 'Yeah.']


@pytest.mark.asyncio
async def test_a_source_that_does_not_match_the_draft_stops(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    translator.set_source(['先輩', '彼女'], 'ENG')

    with pytest.raises(ValueError):
        await translator.translate('auto', 'ENG', ['Senior'])


@pytest.mark.asyncio
async def test_a_prompt_file_of_the_other_mode_warns_once(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    translator.config = OmegaConf.create({'chat_system_template': 'Translate into {to_lang}.'})
    answer_with(monkeypatch, translator, '<|1|>Senpai!')
    warnings = []
    monkeypatch.setattr(translator.logger, 'warning', lambda text, *a, **k: warnings.append(text))
    translator.set_source(['先輩'], 'ENG')

    for _ in range(2):
        await translator.translate('auto', 'ENG', ['Senior'])

    assert len([w for w in warnings if 'prompt file is for translate mode' in w]) == 1


@pytest.mark.asyncio
async def test_refine_with_nothing_before_it_stops_and_says_why(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    translator.set_source(None)

    with pytest.raises(ValueError, match='no translator comes before it'):
        await translator.translate('auto', 'ENG', ['先輩'])


@pytest.mark.asyncio
async def test_refine_into_another_language_than_the_draft_stops(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    translator.set_source(['先輩'], 'ENG')

    with pytest.raises(ValueError, match='into ENG and custom_openai into THA'):
        await translator.translate('auto', 'THA', ['Senior'])


@pytest.mark.parametrize('mode, steps, problem', [
    ('refine', [('custom_openai', 'ENG')], 'no translator comes before it'),
    ('refine', [('sugoi', 'ENG'), ('custom_openai', 'THA')], 'into ENG and custom_openai into THA'),
    ('refine', [('sugoi', 'ENG'), ('custom_openai', 'ENG')], ''),
    ('refine', [('sugoi', 'ENG')], ''),
    ('', [('custom_openai', 'ENG')], ''),
    ('', [('sugoi', 'ENG'), ('custom_openai', 'THA')], ''),
])
def test_which_chains_can_refine(monkeypatch, mode, steps, problem):
    monkeypatch.setattr(co, 'CUSTOM_OPENAI_MODE', mode)

    found = co.refine_chain_problem(steps)

    assert problem in found if problem else found == ''


@pytest.mark.asyncio
async def test_a_chain_where_refine_cannot_work_stops_before_any_page(monkeypatch):
    monkeypatch.setattr(co, 'CUSTOM_OPENAI_MODE', 'refine')

    with pytest.raises(ValueError, match='no translator comes before it'):
        await prepare_translation(TranslatorChain('custom_openai:ENG'))


@pytest.mark.asyncio
@pytest.mark.parametrize('from_chain_option', [False, True])  # True: as --translator-chain builds it
async def test_the_chain_hands_the_llm_the_source_beside_the_draft(monkeypatch, from_chain_option):
    translator = llm(monkeypatch, mode='refine')
    sent = answer_with(monkeypatch, translator, '<|1|>Senpai, wait!')
    monkeypatch.setitem(translator_cache, Translator.custom_openai, translator)
    chain = TranslatorChain('original:ENG;custom_openai:ENG')  # original: the draft is the source as it is
    if from_chain_option:
        chain.target_lang = chain.langs[0]

    result = await dispatch_translation(chain, ['先輩、待って！'])

    assert result == ['Senpai, wait!']
    assert sent[0][-1]['content'] == co.refine_prompt(['先輩、待って！'], ['先輩、待って！'])
    assert translator.draft_lang == 'ENG'


def test_a_prompt_file_serves_only_the_mode_it_is_for(monkeypatch):
    refine_file = OmegaConf.create({'mode': 'refine', 'chat_system_template': 'Polish into {to_lang}.'})
    translate_file = OmegaConf.create({'chat_system_template': 'Translate into {to_lang}.'})
    refiner = llm(monkeypatch, mode='refine')
    translator = llm(monkeypatch)

    refiner.config, translator.config = refine_file, refine_file
    assert refiner._system_template() == 'Polish into {to_lang}.'
    assert translator._system_template() == translator._CHAT_SYSTEM_TEMPLATE
    refiner.config, translator.config = translate_file, translate_file
    assert refiner._system_template() == co.REFINE_SYSTEM_TEMPLATE
    assert translator._system_template() == 'Translate into {to_lang}.'


def test_the_refine_preset_shows_the_format_custom_openai_sends(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    translator.config = OmegaConf.load(REFINE_PRESET)

    question, reply = translator._chat_sample('English')

    assert translator._uses_preset()
    assert question.startswith(co.REFINE_SOURCE_HEADER + '\n1. ')
    assert f'\n\n{co.REFINE_DRAFT_HEADER}\n<|1|>' in question and reply.startswith('<|1|>')


def test_the_studio_card_tests_refine_with_the_backend_request_and_prompt(monkeypatch):
    """MangaStudio's Test button (Refine) keeps its own copy of the request and the built-in prompt: the same."""
    monkeypatch.syspath_prepend(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                             'MangaStudio_Data'))
    from app.core import local_llm

    sources, drafts = ['先輩、\n待って！', '彼女  また'], ['Senior, wait!', 'He again']
    assert local_llm.refine_request(sources, drafts) == co.refine_prompt(sources, drafts)
    assert local_llm.BUILT_IN_REFINE_PROMPT == co.REFINE_SYSTEM_TEMPLATE
    assert (local_llm.MODE_TRANSLATE, local_llm.MODE_REFINE) == (co.MODE_TRANSLATE, co.MODE_REFINE)


def test_refine_counts_the_source_in_the_size_of_a_request(monkeypatch):
    translator = llm(monkeypatch, mode='refine')
    drafts, sources = ['a' * 1500] * 4, ['あ' * 1500] * 4

    assert list(translator._request_spans(drafts, sources)) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert list(translator._request_spans(drafts)) == [(0, 2), (2, 4)]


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
