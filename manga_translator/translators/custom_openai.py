import re

from ..config import TranslatorConfig
from .config_gpt import ConfigGPT  # Import the `gpt_config` parsing parent class

try:
    import openai
except ImportError:
    openai = None
import asyncio
import time
from typing import Iterator, List, Optional, Sequence, Tuple

import httpx

from ..utils import is_valuable_text
from .common import CommonTranslator, VALID_LANGUAGES
from .keys import (CUSTOM_OPENAI_API_KEY, CUSTOM_OPENAI_API_BASE, CUSTOM_OPENAI_MODEL, CUSTOM_OPENAI_MODEL_CONF,
                   CUSTOM_OPENAI_MAX_LINES, CUSTOM_OPENAI_MODE, CUSTOM_OPENAI_TEMPERATURE, CUSTOM_OPENAI_TIMEOUT,
                   CUSTOM_OPENAI_UNLOAD)

LLM_NAME = 'custom_openai'
MODE_TRANSLATE, MODE_REFINE = 'translate', 'refine'
REFINE_SOURCE_HEADER = 'Source text, for reference:'
REFINE_DRAFT_HEADER = 'Draft to polish:'
CONTEXT_HEADER = 'Earlier pages, for reference only (do not translate or repeat them):'
NUMBERED_LINE = re.compile(r'^<\|\d+\|>')
NO_DRAFT_PROBLEM = ('custom_openai is in Refine mode (CUSTOM_OPENAI_MODE=refine) but no translator comes before it: '
                    'put one first in the chain, e.g. --translator-chain "sugoi:ENG;custom_openai:ENG".')

# Refine without a prompt file of its own (one with "mode: refine"); MangaStudio's card tests with the same text
REFINE_SYSTEM_TEMPLATE = (
    'You are an editor for manga that another translator has already translated into {to_lang}.\n'
    'Each request has the source lines, numbered 1. 2. ..., and the draft lines in {to_lang}, numbered <|1|> <|2|> ...; '
    'each line is one speech bubble or caption.\n'
    'Rewrite each draft line as natural {to_lang} that fits the character speaking, keeping the meaning of its source line.\n'
    'The draft is already in {to_lang}: do not translate it into any other language. Do not add or leave out anything.\n'
    'Fix pronouns the draft got wrong (he/she, I/you) from the source and from the other lines.\n'
    'Keep names and honorifics as they are.\n'
    'Reply with exactly the draft\'s numbered lines, one for each draft line, and nothing else.'
)
REFINE_CHAT_SAMPLE = {
    'English': [
        f'{REFINE_SOURCE_HEADER}\n1. 先輩、待ってください！\n2. 彼女、また遅刻だって。\n\n'
        f'{REFINE_DRAFT_HEADER}\n<|1|>Senior, please wait!\n<|2|>He is late again, they say.',
        "<|1|>Senpai, wait!\n<|2|>She's late again, apparently.",
    ],
}


def refine_mode() -> bool:
    """CUSTOM_OPENAI_MODE=refine: polish the draft of the chain step before custom_openai, with the source beside it."""
    return CUSTOM_OPENAI_MODE.strip().lower() == MODE_REFINE


def refine_prompt(sources: Sequence[str], drafts: Sequence[str]) -> str:
    """One Refine request: the source lines numbered 1. 2. ..., then the draft lines <|1|> <|2|> ... to polish.

    The source is numbered unlike the draft, so a source line the model repeats is not read as one of its answers.
    """
    source_lines = '\n'.join(f'{i}. {" ".join(str(text).split())}' for i, text in enumerate(sources, 1))
    draft_lines = '\n'.join(f'<|{i}|>{text}' for i, text in enumerate(drafts, 1))
    return f'{REFINE_SOURCE_HEADER}\n{source_lines}\n\n{REFINE_DRAFT_HEADER}\n{draft_lines}'


def plain_context(text: str) -> str:
    """--context-size's earlier pages as plain reference lines.

    They come numbered <|1|> <|2|> ... like the lines to translate; a small model answers those too, and every
    translation after them shifts by that many lines.
    """
    lines = [NUMBERED_LINE.sub('', line).strip() for line in (text or '').splitlines() if NUMBERED_LINE.match(line)]
    lines = [line for line in lines if line]
    if not lines:
        return text or ''
    return CONTEXT_HEADER + '\n' + '\n'.join(f'- {line}' for line in lines)


def _language_problem(draft_lang: str, lang: str) -> str:
    return (f'custom_openai in Refine mode polishes the draft in its own language, but the step before it translates '
            f'into {draft_lang} and custom_openai into {lang}: give both the same language, or use translate mode '
            f'(CUSTOM_OPENAI_MODE=translate).')


def refine_chain_problem(steps: Sequence[Tuple[str, str]]) -> str:
    """Why custom_openai cannot refine in this chain of (translator, language) steps; '' when it can or does not refine."""
    names = [str(getattr(name, 'value', name)) for name, _ in steps]
    if not refine_mode() or LLM_NAME not in names:
        return ''
    i = names.index(LLM_NAME)
    if i == 0:
        return NO_DRAFT_PROBLEM
    draft_lang, lang = steps[i - 1][1], steps[i][1]
    return _language_problem(draft_lang, lang) if draft_lang != lang else ''


def _env_number(text, kind, minimum):
    """An env setting as a number, or None when it is empty, not a number, or below minimum."""
    try:
        value = kind(str(text).strip())
    except (TypeError, ValueError):
        return None
    return value if value >= minimum else None


def ollama_root(base_url: str) -> str:
    """http://host:11434/v1/ -> http://host:11434, where Ollama's own API lives."""
    root = str(base_url).rstrip('/')
    return root[:-3] if root.endswith('/v1') else root


class CustomOpenAiTranslator(ConfigGPT, CommonTranslator):
    _INVALID_REPEAT_COUNT = 2  # 如果检测到"无效"翻译，最多重复 2 次
    _MAX_REQUESTS_PER_MINUTE = 40  # 每分钟最大请求次数
    _TIMEOUT = 40  # 在重试之前等待服务器响应的时间（秒）
    _RETRY_ATTEMPTS = 3  # 在放弃之前重试错误请求的次数
    _TIMEOUT_RETRY_ATTEMPTS = 3  # 在放弃之前重试超时请求的次数
    _RATELIMIT_RETRY_ATTEMPTS = 3  # 在放弃之前重试速率限制请求的次数

    # 最大令牌数量，用于控制处理的文本长度
    _MAX_TOKENS = 4096

    # 是否返回原始提示，用于控制输出内容
    _RETURN_PROMPT = False

    # 是否包含模板，用于决定是否使用预设的提示模板
    _INCLUDE_TEMPLATE = False

    def __init__(self, model=None, api_base=None, api_key=None, check_openai_key=False):
        # If the user has specified a nested key to use for the model, append the key
        #   Otherwise: Use the `ollama` defaults.
        _CONFIG_KEY='ollama'
        if CUSTOM_OPENAI_MODEL_CONF:
            _CONFIG_KEY+=f".{CUSTOM_OPENAI_MODEL_CONF}"

        ConfigGPT.__init__(self, config_key=_CONFIG_KEY)
        self.model = model
        CommonTranslator.__init__(self)
        self.client = openai.AsyncOpenAI(api_key=api_key or CUSTOM_OPENAI_API_KEY or "ollama") # required, but unused for ollama
        self.client.base_url = api_base or CUSTOM_OPENAI_API_BASE
        self.token_count = 0
        self.token_count_last = 0
        self._TIMEOUT = _env_number(CUSTOM_OPENAI_TIMEOUT, float, 1) or type(self)._TIMEOUT
        self.max_lines = _env_number(CUSTOM_OPENAI_MAX_LINES, int, 1)  # None: no limit
        self.temperature_override = _env_number(CUSTOM_OPENAI_TEMPERATURE, float, 0)
        self.unload_after_translating = CUSTOM_OPENAI_UNLOAD.strip().lower() in ('1', 'true', 'yes')
        self.prev_context = ''
        self.mode = MODE_REFINE if refine_mode() else MODE_TRANSLATE
        self.source: Optional[List[str]] = None  # the chain's source text, for Refine
        self.draft_lang: Optional[str] = None    # the language the step before this one translates into
        self._request_sources: List[str] = []
        self._warned_about_prompt = False

    @property
    def temperature(self) -> float:
        if self.temperature_override is not None:
            return self.temperature_override
        return ConfigGPT.temperature.fget(self)

    def set_prev_context(self, text: str = '') -> None:
        """Earlier pages' translations, sent along so names and tone stay the same (--context-size)."""
        self.prev_context = plain_context(text)

    def set_source(self, texts: Optional[Sequence[str]], draft_lang: Optional[str] = None) -> None:
        """The chain's source text, one per query, and the draft's language; None when this is the first step."""
        self.source = list(texts) if texts is not None else None
        self.draft_lang = draft_lang

    def parse_args(self, args: TranslatorConfig):
        self.config = args.chatgpt_config

    async def translate(self, from_lang: str, to_lang: str, queries: List[str], use_mtpe: bool = False) -> List[str]:
        self._warn_about_prompt()
        if self.mode == MODE_REFINE:
            self._request_sources = self._sources_for(to_lang, queries)
        return await super().translate(from_lang, to_lang, queries, use_mtpe)

    def _sources_for(self, to_lang: str, queries: List[str]) -> List[str]:
        """The source line of each draft line CommonTranslator sends on: it skips lines with nothing to translate."""
        if self.source is None:
            raise ValueError(NO_DRAFT_PROBLEM)
        if self.draft_lang and self.draft_lang != to_lang:
            raise ValueError(_language_problem(self.draft_lang, to_lang))
        if len(self.source) != len(queries):
            raise ValueError(f'custom_openai got {len(queries)} draft lines for {len(self.source)} source lines')
        return [source for source, query in zip(self.source, queries) if is_valuable_text(query)]

    # --- prompts: a prompt file serves the mode it is for ---------------------------------------------------

    def _preset_mode(self) -> str:
        """The mode the prompt file is for: "mode: refine" in it, else translate."""
        refines = str(self._config_get('mode', '') or '').strip().lower() == MODE_REFINE
        return MODE_REFINE if refines else MODE_TRANSLATE

    def _uses_preset(self) -> bool:
        return self._preset_mode() == self.mode

    def _warn_about_prompt(self) -> None:
        if self._warned_about_prompt or not self.config or self._uses_preset():
            return
        self._warned_about_prompt = True
        self.logger.warning(f'The prompt file is for {self._preset_mode()} mode but custom_openai is in {self.mode} '
                            f'mode (CUSTOM_OPENAI_MODE); it uses its built-in {self.mode} prompt instead '
                            f'(the file\'s temperature and top_p still apply).')

    def _system_template(self) -> str:
        if self._uses_preset():
            return self.chat_system_template
        return REFINE_SYSTEM_TEMPLATE if self.mode == MODE_REFINE else self._CHAT_SYSTEM_TEMPLATE

    def _keep_drafts(self, drafts: List[str], polished: List[str]) -> List[str]:
        """Refine: a line the LLM left out keeps its draft, which is already a translation, instead of going blank."""
        kept = [line or draft for draft, line in zip(drafts, polished)]
        missing = sum(1 for draft, line in zip(drafts, polished) if draft and not line)
        if missing:
            self.logger.warning(f'The LLM left out {missing} of {len(drafts)} lines; they keep the draft translation.')
        return kept

    def _chat_sample(self, to_lang: str) -> List[str]:
        if self._uses_preset():
            return self.get_chat_sample(to_lang)
        if self.mode == MODE_REFINE:
            return list(REFINE_CHAT_SAMPLE.get(to_lang, []))
        return self._closest_sample_match(self._CHAT_SAMPLE, to_lang)


    def extract_capture_groups(self, text, regex=r"(.*)"):
        """
        Extracts all capture groups from matches and concatenates them into a single string.
        
        :param text: The multi-line text to search.
        :param regex: The regex pattern with capture groups.
        :return: A concatenated string of all matched groups.
        """
        pattern = re.compile(regex, re.DOTALL)  # DOTALL to match across multiple lines
        matches = pattern.findall(text)  # Find all matches
        
        # Ensure matches are concatonated (handles multiple groups per match)
        extracted_text = "\n".join(
            "\n".join(m) if isinstance(m, tuple) else m for m in matches
        )
        
        return extracted_text.strip() if extracted_text else None

    def _request_spans(self, queries: List[str], beside: Optional[List[str]] = None) -> Iterator[Tuple[int, int]]:
        """(start, end) of each request: at most max_lines lines and about _MAX_TOKENS characters.

        beside: what goes with each line (Refine's source lines), counted in the characters too.
        """
        start, chars = 0, 0
        for i, query in enumerate(queries):
            size = len(query) + (len(beside[i]) if beside else 0)
            full = bool(self.max_lines and i - start >= self.max_lines) or chars + size > self._MAX_TOKENS
            if i > start and full:
                yield start, i
                start, chars = i, 0
            chars += size
        if start < len(queries):
            yield start, len(queries)

    def _assemble_prompts(self, from_lang: str, to_lang: str, queries: List[str]):
        # Every request is numbered from 1 and built the same way
        sources = self._request_sources if self.mode == MODE_REFINE else None
        for start, end in self._request_spans(queries, sources):
            if sources is not None:
                yield refine_prompt(sources[start:end], queries[start:end]), end - start
                continue
            prompt = self.prompt_template.format(to_lang=to_lang) if self._INCLUDE_TEMPLATE else ''
            if self._RETURN_PROMPT:
                prompt += '\nOriginal:'
            for i, query in enumerate(queries[start:end]):
                prompt += f'\n<|{i + 1}|>{query}'
            if self._RETURN_PROMPT:
                prompt += '\n<|1|>'
            yield prompt.lstrip(), end - start

    def _format_prompt_log(self, to_lang: str, prompt: str) -> str:
        parts = ['System:', self._system_template().format(to_lang=to_lang)]
        sample = self._chat_sample(to_lang)
        if sample:
            parts += ['User:', sample[0], 'Assistant:', sample[1]]
        return '\n'.join(parts + ['User:', prompt])

    async def _translate(self, from_lang: str, to_lang: str, queries: List[str]) -> List[str]:
        translations = []
        self.logger.debug(f'Temperature: {self.temperature}, TopP: {self.top_p}')

        for prompt, query_size in self._assemble_prompts(from_lang, to_lang, queries):
            self.logger.debug('-- GPT Prompt --\n' + self._format_prompt_log(to_lang, prompt))

            ratelimit_attempt = 0
            server_error_attempt = 0
            timeout_attempt = 0
            while True:
                request_task = asyncio.create_task(self._request_translation(to_lang, prompt))
                started = time.time()
                while not request_task.done():
                    await asyncio.sleep(0.1)
                    if time.time() - started > self._TIMEOUT + (timeout_attempt * self._TIMEOUT / 2):
                        # Server takes too long to respond
                        if timeout_attempt >= self._TIMEOUT_RETRY_ATTEMPTS:
                            raise Exception(f'The LLM server did not answer within {self._TIMEOUT:.0f} s, '
                                            f'{timeout_attempt + 1} tries; raise the request timeout.')
                        timeout_attempt += 1
                        self.logger.warning(f'Restarting request due to timeout. Attempt: {timeout_attempt}')
                        request_task.cancel()
                        request_task = asyncio.create_task(self._request_translation(to_lang, prompt))
                        started = time.time()
                try:
                    response = await request_task
                    break
                except openai.RateLimitError:  # Server returned ratelimit response
                    ratelimit_attempt += 1
                    if ratelimit_attempt >= self._RATELIMIT_RETRY_ATTEMPTS:
                        raise
                    self.logger.warning(
                        f'Restarting request due to ratelimiting by Ollama servers. Attempt: {ratelimit_attempt}')
                    await asyncio.sleep(2)
                except openai.APIError:  # Server returned 500 error (probably server load)
                    server_error_attempt += 1
                    if server_error_attempt >= self._RETRY_ATTEMPTS:
                        self.logger.error(
                            'Ollama encountered a server error, possibly due to high server load. Use a different translator or try again later.')
                        raise
                    self.logger.warning(f'Restarting request due to a server error. Attempt: {server_error_attempt}')
                    await asyncio.sleep(1)

            # self.logger.debug('-- GPT Response --\n' + response)
            

            # Use regex to extract response 
            response=self.extract_capture_groups(response, rf"{self.rgx_capture}")


            # Sometimes it will return line like "<|9>demo", and we need to fix it.
            def add_pipe(match):
                number = match.group(1)
                return f"<|{number}|>"
            response = re.sub(r"<\|?(\d+)\|?>", add_pipe, response)
            

            # self.logger.debug('-- GPT Response (filtered) --\n' + response)

            # @NOTE: This should *should* be superflous now, due to `extract_capture_groups`:
            # 
            # Remove any text preceeding the first translation.
            new_translations = re.split(r'<\|\d+\|>', 'pre_1\n' + response)[1:]
            # new_translations = re.split(r'<\|\d+\|>', response)

            # When there is only one query LLMs likes to exclude the <|1|>
            if not new_translations:
                new_translations = [response]

            # Immediately clean leading and trailing whitespace from each translation text
            new_translations = [t.strip() for t in new_translations]

            # When there is only one query LLMs likes to exclude the <|1|> # Maybe it can be removed, but it causes no errors
            if not new_translations[0].strip():
                new_translations = new_translations[1:]

            if len(new_translations) <= 1 and query_size > 1:
                # Try splitting by newlines instead
                new_translations = re.split(r'\n', response)

            if len(new_translations) > query_size:
                new_translations = new_translations[: query_size]
            elif len(new_translations) < query_size:
                new_translations = new_translations + [''] * (query_size - len(new_translations))

            translations.extend([t.strip() for t in new_translations])

        if self.mode == MODE_REFINE:
            translations = self._keep_drafts(queries, translations)
        for t in translations:
            if "I'm sorry, but I can't assist with that request" in t:
                raise Exception('translations contain error text')
        self.logger.debug(translations)
        if self.token_count_last:
            self.logger.info(f'Used {self.token_count_last} tokens (Total: {self.token_count})')
        if self.unload_after_translating:
            await self.unload()

        return translations

    async def unload(self, device: Optional[str] = None) -> None:
        """With CUSTOM_OPENAI_UNLOAD, free the model from an Ollama server now, so inpainting gets the GPU."""
        if not self.unload_after_translating:
            return
        model = self.model or CUSTOM_OPENAI_MODEL
        names = {model, model if ':' in model else f'{model}:latest'}  # Ollama lists 'qwen2.5' as 'qwen2.5:latest'
        root = ollama_root(self.client.base_url)
        try:
            async with httpx.AsyncClient(timeout=15) as client:
                running = (await client.get(f'{root}/api/ps')).raise_for_status().json().get('models', [])
                if not any(names & {m.get('name'), m.get('model')} for m in running):
                    return  # asking Ollama to unload a model it does not hold would load it first
                (await client.post(f'{root}/api/generate', json={'model': model, 'keep_alive': 0})).raise_for_status()
            self.logger.info(f'Freed {model} from the LLM server')
        except Exception as e:
            self.unload_after_translating = False  # once is enough: LM Studio and others cannot do it
            self.logger.warning(f'Could not free {model} from {root} (only Ollama supports this); '
                                f'not trying again this run: {e}')

    async def _request_translation(self, to_lang: str, prompt: str) -> str:
        messages = [{'role': 'system', 'content': self._system_template().format(to_lang=to_lang)}]
        if self.prev_context:
            messages.append({'role': 'system', 'content': self.prev_context})

        # Add chat samples if available
        lang_chat_samples = self._chat_sample(to_lang)
        if lang_chat_samples:
            messages.append({'role': 'user', 'content': lang_chat_samples[0]})
            messages.append({'role': 'assistant', 'content': lang_chat_samples[1]})

        messages.append({'role': 'user', 'content': prompt})

        response = await self.client.chat.completions.create(
            model=self.model or CUSTOM_OPENAI_MODEL,
            messages=messages,
            max_tokens=self._MAX_TOKENS // 2,
            temperature=self.temperature,
            top_p=self.top_p,
        )

        self.logger.debug('\n-- GPT Response (raw) --')
        self.logger.debug(response.choices[0].message.content)
        self.logger.debug('------------------------\n')


        self.token_count += response.usage.total_tokens
        self.token_count_last = response.usage.total_tokens

        return response.choices[0].message.content
