"""Stage by stage: OCR every page, translate them all, then inpaint and render, freeing each stage's models."""

import os
from types import SimpleNamespace

import pytest
from PIL import Image

from manga_translator import manga_translator as mt
from manga_translator.args import reparse
from manga_translator.config import Config
from manga_translator.mode.local import MangaTranslatorLocal
from manga_translator.translators.common import CommonTranslator
from manga_translator.utils import Context
from manga_translator.utils.inference import ModelWrapper


def make_translator(**params) -> MangaTranslatorLocal:
    return MangaTranslatorLocal({'kernel_size': 3, **params})


def page(color: int) -> Image.Image:
    return Image.new('RGB', (32, 24), (color, color, color))


def stub_stages(translator, events):
    """Replace the model work of each stage with a record of what ran, in order."""

    async def pre(image, config):
        events.append(('ocr', image.getpixel((0, 0))[0]))
        ctx = Context()
        ctx.input = image
        ctx.text_regions = [SimpleNamespace(text='こんにちは', translation='')]
        return ctx

    async def translate(contexts, batch_size):
        events.append(('translate', len(contexts)))
        return contexts

    async def post(ctx, config):
        events.append(('render', ctx.input.getpixel((0, 0))[0]))
        ctx.result = ctx.input
        return ctx

    async def unload(tools):
        events.append(('unload', tuple(tools)))

    translator._translate_until_translation = pre
    translator._batch_translate_contexts = translate
    translator._complete_translation_pipeline = post
    translator._unload_stage_models = unload


def test_unload_between_stages_is_a_command_line_option():
    assert reparse(['--batch-size', '50', '--unload-between-stages']).unload_between_stages is True
    assert reparse([]).unload_between_stages is False
    assert make_translator(unload_between_stages=True).unload_between_stages is True
    assert make_translator().unload_between_stages is False


@pytest.mark.asyncio
async def test_each_stage_runs_for_every_page_and_frees_its_models_before_the_next():
    translator = make_translator(batch_size=3, unload_between_stages=True)
    events = []
    stub_stages(translator, events)
    done = []

    async def page_done(index, ctx):
        events.append(('saved', index))
        done.append(ctx)

    pages = [(page(10), Config()), (page(20), Config()), (page(30), Config())]
    results = await translator.translate_batch(pages, 3, page_done=page_done)

    assert events == [
        ('ocr', 10), ('ocr', 20), ('ocr', 30),
        ('unload', mt.IMAGE_TOOLS),
        ('translate', 3),
        ('unload', ('translation',)),
        ('render', 10), ('saved', 0), ('render', 20), ('saved', 1), ('render', 30), ('saved', 2),
    ]
    assert [ctx.result.getpixel((0, 0))[0] for ctx in results] == [10, 20, 30]
    assert done == results


@pytest.mark.asyncio
async def test_a_one_page_round_still_goes_stage_by_stage():
    translator = make_translator(batch_size=50, unload_between_stages=True)
    events = []
    stub_stages(translator, events)

    await translator.translate_batch([(page(10), Config())], 1)  # the last page of a folder of 51

    assert events == [('ocr', 10), ('unload', mt.IMAGE_TOOLS), ('translate', 1), ('unload', ('translation',)),
                      ('render', 10)]


def test_the_inpainter_is_freed_before_translating():
    # pre-processing preloads the inpainter, so it would share the GPU with a local LLM
    assert 'inpainting' in mt.IMAGE_TOOLS and 'translation' not in mt.IMAGE_TOOLS


@pytest.mark.asyncio
async def test_without_the_option_models_stay_loaded():
    translator = make_translator(batch_size=2)
    events = []
    stub_stages(translator, events)

    await translator.translate_batch([(page(10), Config()), (page(20), Config())], 2)

    assert not [e for e in events if e[0] == 'unload']


@pytest.mark.asyncio
async def test_page_by_page_reports_each_page_too(monkeypatch):
    translator = make_translator()
    done = []

    async def translate(image, config, *args, **kwargs):
        ctx = Context()
        ctx.input = image
        return ctx

    monkeypatch.setattr(translator, 'translate', translate)

    async def page_done(index, ctx):
        done.append(index)

    await translator.translate_batch([(page(10), Config()), (page(20), Config())], 1, page_done=page_done)

    assert done == [0, 1]


class FakeModel(ModelWrapper):
    def __init__(self):
        self._loaded = True

    async def _load(self, device, *args, **kwargs):
        self._loaded = True

    async def _unload(self):
        pass

    async def _infer(self, *args, **kwargs):
        return None


class FakeLlm(CommonTranslator):
    def __init__(self):
        self.released = False

    async def _translate(self, from_lang, to_lang, queries):
        return queries

    async def unload(self, device=None):
        self.released = True


@pytest.mark.asyncio
async def test_unloading_a_stage_frees_and_forgets_its_cached_models(monkeypatch):
    detector, ocr, inpainter, llm = FakeModel(), FakeModel(), FakeModel(), FakeLlm()
    monkeypatch.setitem(mt.MODEL_CACHES['detection'], 'fake-detector', detector)
    monkeypatch.setitem(mt.MODEL_CACHES['ocr'], 'fake-ocr', ocr)
    monkeypatch.setitem(mt.MODEL_CACHES['inpainting'], 'fake-inpainter', inpainter)
    monkeypatch.setitem(mt.MODEL_CACHES['translation'], 'fake-llm', llm)

    await make_translator()._unload_stage_models(('detection', 'ocr', 'inpainting', 'translation'))

    assert not detector.is_loaded() and not ocr.is_loaded() and not inpainter.is_loaded() and llm.released
    for tool, key in (('detection', 'fake-detector'), ('ocr', 'fake-ocr'), ('inpainting', 'fake-inpainter'),
                      ('translation', 'fake-llm')):
        assert key not in mt.MODEL_CACHES[tool]


@pytest.mark.asyncio
async def test_folder_batch_saves_each_page_as_soon_as_it_is_rendered(tmp_path, monkeypatch):
    src, dest = tmp_path / 'in', tmp_path / 'out'
    src.mkdir()
    for i, color in enumerate((10, 20, 30), start=1):
        page(color).save(src / f'{i:02d}.png')
    translator = make_translator(batch_size=3)
    seen_when_saving = []

    async def translate_batch(images_with_configs, batch_size, page_done=None):
        results = []
        for index, (image, _) in enumerate(images_with_configs):
            ctx = Context()
            ctx.result = image.convert('RGB')
            ctx.text_regions = [SimpleNamespace(text='a', translation='b')]
            await page_done(index, ctx)
            seen_when_saving.append(sorted(os.listdir(dest)))
            results.append(ctx)
        return results

    monkeypatch.setattr(translator, 'translate_batch', translate_batch)

    await translator._translate_folder_batch(str(src), str(dest), {}, Config(), 'png')

    assert seen_when_saving == [['01.png'], ['01.png', '02.png'], ['01.png', '02.png', '03.png']]


def test_a_page_gone_since_the_scan_is_skipped_not_fatal(tmp_path):
    page(10).save(tmp_path / '01.png')
    page(20).save(tmp_path / '03.png')
    tasks = [(str(tmp_path / name), str(tmp_path / 'out' / name)) for name in ('01.png', '02.png', '03.png')]

    batch = MangaTranslatorLocal._open_batch(tasks, Config())

    assert [os.path.basename(file_path) for _, _, file_path, _ in batch] == ['01.png', '03.png']
    for img, *_ in batch:
        img.close()


@pytest.mark.asyncio
async def test_one_page_per_round_still_runs_stage_by_stage(tmp_path, monkeypatch):
    (tmp_path / 'in').mkdir()
    page(10).save(tmp_path / 'in' / '01.png')
    translator = make_translator(batch_size=1, unload_between_stages=True)
    calls = []

    async def folder_batch(path, dest, params, config, file_ext):
        calls.append(path)

    monkeypatch.setattr(translator, '_translate_folder_batch', folder_batch)

    await translator.translate_path(str(tmp_path / 'in'), str(tmp_path / 'out'), {})

    assert calls == [str(tmp_path / 'in')]
