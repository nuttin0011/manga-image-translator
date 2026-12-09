"""Processing Mode: how a job walks through its pages, and which way Automatic picks."""

from dataclasses import dataclass

AUTOMATIC = 'Automatic'
PAGE_BY_PAGE = 'Page by page'      # one backend run; every model stays loaded (was "High VRAM")
PAGE_GROUPS = 'Page groups'        # a fresh backend run every N pages (was "Low VRAM")
STAGE_BY_STAGE = 'Stage by stage'  # OCR all, translate all, inpaint all; each stage frees its models
MODES = (AUTOMATIC, PAGE_BY_PAGE, PAGE_GROUPS, STAGE_BY_STAGE)

LEGACY_MODES = {'High VRAM': PAGE_BY_PAGE, 'Low VRAM': PAGE_GROUPS}
# Translators that run an LLM on this PC: they need the GPU that inpainting also needs
LOCAL_LLM_TRANSLATORS = frozenset({'custom_openai', 'qwen2', 'qwen2_big', 'sakura'})
LOW_VRAM_GB = 6
DEFAULT_PAGES_PER_ROUND = 50


def normalize_mode(value) -> str:
    """Jobs and presets saved before the rename still say 'High VRAM' or 'Low VRAM'."""
    text = str(value) if value else AUTOMATIC
    return LEGACY_MODES.get(text, text)


@dataclass(frozen=True)
class Step:
    """One translation step of a job: a translator and the language it translates into (a code: ENG)."""
    translator: str
    lang: str


def job_steps(settings: dict) -> list[Step]:
    """A job's translation steps: the chain's when the chain is on, else the one translator into the target language."""
    chain = settings.get('translator_chain') or ''
    if settings.get('enable_translator_chain') and chain:
        parts = [step.partition(':') for step in chain.split(';') if step.strip()]
        return [Step(name.strip(), lang.strip()) for name, _, lang in parts]
    return [Step(str(settings.get('translator') or ''), str(settings.get('target_lang') or 'ENG'))]


def job_translators(settings: dict) -> list[str]:
    """The translators a job uses: the chain's steps when the chain is on, else the one translator."""
    return [step.translator for step in job_steps(settings)]


def resolve_mode(selected, settings: dict, vram_gb: float) -> str:
    """The mode a job really runs in; Automatic picks one from the translator and the GPU."""
    mode = normalize_mode(selected)
    if mode != AUTOMATIC:
        return mode
    if LOCAL_LLM_TRANSLATORS.intersection(job_translators(settings)):
        return STAGE_BY_STAGE
    if 0 < vram_gb <= LOW_VRAM_GB:
        return PAGE_GROUPS
    return PAGE_BY_PAGE


def pages_per_round(setting, file_count: int) -> int:
    """Pages per backend run (Page groups) or per round of stages (Stage by stage); 0 means all."""
    try:
        pages = int(str(setting).strip())
    except ValueError:
        pages = DEFAULT_PAGES_PER_ROUND
    return pages if pages > 0 else max(file_count, 1)
