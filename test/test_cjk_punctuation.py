import pytest

from manga_translator.config import TranslatorConfig
from manga_translator.manga_translator import correct_cjk_punctuation, translation_output_lang


@pytest.mark.parametrize('target_lang', ['ENG', 'THA', 'KOR', 'FRA'])
def test_other_languages_keep_apostrophes_quotes_and_brackets(target_lang):
    source = '「完璧な計画ですよ？」（本当に）[注]'
    translation = 'It’s a “perfect” plan, isn’t it? (Really) [note] ‘yes’'

    assert correct_cjk_punctuation(source, translation, target_lang) == translation


def test_english_keeps_straight_quotes_around_a_quoted_source():
    source = '「ばか」と言った'
    translation = 'He said "idiot" and didn’t mean it'

    assert correct_cjk_punctuation(source, translation, 'ENG') == translation


@pytest.mark.parametrize('target_lang', ['CHS', 'CHT', 'JPN'])
def test_cjk_languages_get_corner_quotes(target_lang):
    assert correct_cjk_punctuation('「こんにちは」', '“你好”', target_lang) == '「你好」'


def test_chinese_gets_double_corner_quotes_like_the_source():
    assert correct_cjk_punctuation('『剣』を抜いた', '拔出了“剑”', 'CHS') == '拔出了『剑』'


def test_chinese_gets_full_width_brackets_like_the_source():
    assert correct_cjk_punctuation('（笑）', '(笑)', 'CHS') == '（笑）'


def test_chinese_always_swaps_curly_quotes_and_square_brackets():
    assert correct_cjk_punctuation('こんにちは', '他说‘好’[注]', 'CHS') == '他说「好」【注】'


@pytest.mark.parametrize('text, translation', [('', 'Hi'), ('こんにちは', ''), (None, None)])
def test_empty_text_or_translation_is_returned_as_is(text, translation):
    assert correct_cjk_punctuation(text, translation, 'CHS') == translation


@pytest.mark.parametrize('settings, lang', [
    ({'target_lang': 'ENG'}, 'ENG'),
    ({'target_lang': 'ENG', 'translator_chain': 'sugoi:ENG;nllb_big:CHS'}, 'CHS'),
    ({'target_lang': 'CHS', 'translator_chain': 'nllb_big:CHS;sugoi:ENG'}, 'ENG'),
    ({'target_lang': 'JPN', 'selective_translation': 'sugoi:ENG;nllb_big:CHS'}, 'JPN'),
])
def test_output_language_is_the_last_step_of_a_chain(settings, lang):
    assert translation_output_lang(TranslatorConfig(**settings)) == lang
