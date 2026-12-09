"""LLM mode on the LOCAL LLM card: what each mode says, and what the job's translator chain means for it."""

import html
from dataclasses import dataclass

from app.core import local_llm
from app.core.constants import LANGUAGES
from app.core.local_llm import MODE_REFINE, MODE_TRANSLATE

MODE_LABELS = {MODE_TRANSLATE: 'Translate · แปลเอง', MODE_REFINE: 'Refine · ขัดเกลาคำแปล'}
MODE_NAMES = {MODE_TRANSLATE: 'Translate', MODE_REFINE: 'Refine'}
BUILT_IN_LABELS = {MODE_TRANSLATE: '(built-in prompt)', MODE_REFINE: '(built-in refine prompt)'}
CONTEXT_HINTS = {
    MODE_TRANSLATE: 'ส่งคำแปลของหน้าก่อน ๆ ให้ LLM ดูด้วย',
    MODE_REFINE: 'ส่งคำแปลสุดท้าย (หลังขัดเกลา) ของหน้าก่อน ๆ ให้ LLM ดูด้วย',
}
TEST_BUTTONS = {MODE_TRANSLATE: 'Translate', MODE_REFINE: 'Refine'}
OK, WARN, TIP = 'ok', 'warn', 'tip'


@dataclass(frozen=True)
class ChainStatus:
    """What the card says under LLM mode about the job's steps; kind '' says nothing."""
    kind: str = ''
    title: str = ''
    text: str = ''


def language_name(code: str) -> str:
    """English for ENG; a code the app does not list stays as it is."""
    return next((name for name, value in LANGUAGES.items() if value == code), code)


def mode_hint(mode: str, out_lang: str) -> str:
    if mode == MODE_REFINE:
        return 'LLM ได้ต้นฉบับ + คำแปลร่างจากขั้นก่อนหน้า แล้วปรับคำและประโยคให้เป็นธรรมชาติ ไม่แปลเป็นภาษาอื่น'
    return f'LLM แปลข้อความที่ได้รับเป็น {out_lang} เอง · ใช้เมื่อมีโมเดลที่แปลเก่ง'


def prompt_hint(mode: str) -> str:
    other = MODE_REFINE if mode == MODE_TRANSLATE else MODE_TRANSLATE
    return f'แสดงเฉพาะ prompt ของโหมด {MODE_NAMES[mode]} · จำแยกจากโหมด {MODE_NAMES[other]} สลับไปมาแล้วไม่หาย'


def out_language(settings: dict, fallback: str = 'English') -> str:
    """The language name the LLM writes in: its chain step's language, else the job's target language."""
    _, llm = local_llm.llm_steps(settings)
    return language_name(llm.lang) if llm is not None and llm.lang else fallback


def chain_status(settings: dict) -> ChainStatus:
    """Refine: ready, or why the job will not start (the same checks as local_llm.refine_problem).

    Translate: a tip when a same-language step comes before the LLM, which then never sees the source text.
    """
    draft, llm = local_llm.llm_steps(settings)
    if llm is None:
        return ChainStatus()
    llm_name = local_llm.LLM_TRANSLATOR
    if local_llm.llm_mode(settings) == MODE_REFINE:
        if draft is None:
            return ChainStatus(WARN, f'โหมดขัดเกลาต้องมีตัวแปลก่อน {llm_name}',
                               'เปิด Translator Chain แล้วใส่ตัวแปลร่าง เช่น sugoi เป็นขั้นแรก · งานจะยังไม่เริ่มจนกว่าจะแก้')
        draft_lang, llm_lang = language_name(draft.lang), language_name(llm.lang)
        if draft.lang != llm.lang:
            return ChainStatus(WARN, 'ขัดเกลาต้องใช้ภาษาเดียวกับขั้นก่อนหน้า',
                               f'{draft.translator} แปลเป็น {draft_lang} แต่ LLM ตั้งเป็น {llm_lang} ซึ่งคือการแปล · '
                               f'ใช้โหมด Translate หรือเปลี่ยนเป็น {draft_lang} · งานจะยังไม่เริ่มจนกว่าจะแก้')
        return ChainStatus(OK, f'ต้นฉบับ → {draft.translator} · ร่าง → {llm_name} · ขัดเกลา → {llm_lang}',
                           f'พร้อม · LLM ได้ทั้งต้นฉบับและร่างจาก {draft.translator} แล้วตอบเป็น {llm_lang} ภาษาเดียว')
    if draft is not None and draft.lang == llm.lang:
        return ChainStatus(TIP, '', f'LLM จะเห็นแค่คำแปลของ {draft.translator} ไม่เห็นต้นฉบับ · '
                                    'ถ้าจะให้ปรับคำและประโยค เลือกโหมด Refine')
    return ChainStatus()


STATUS_STYLES = {
    OK: ('#a8e3e7', 'border: 1px solid #2f5f62; background: #182a2b;', '#a8e3e7'),
    WARN: ('#f5c77e', 'border: 1px solid #6b5326; background: #2a2418;', '#d9c7a3'),
    TIP: ('#c8c8c8', 'border: 1px solid #3a3a3a; background: #232323;', '#c8c8c8'),
}


def status_html(status: ChainStatus) -> str:
    """The status as the label's rich text: a bold title line, then the text."""
    title_color, _, text_color = STATUS_STYLES[status.kind]
    title = f'<b style="color:{title_color}">{html.escape(status.title)}</b><br>' if status.title else ''
    return f'{title}<span style="color:{text_color}">{html.escape(status.text)}</span>'


def status_style(status: ChainStatus) -> str:
    return f'QLabel {{ {STATUS_STYLES[status.kind][1]} border-radius: 4px; padding: 6px 8px; font-size: 9pt; }}'
