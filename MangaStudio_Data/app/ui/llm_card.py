"""The LOCAL LLM card: server, model, CPU or GPU, prompt and test, under Translator Model when it is custom_openai."""

import os
import shutil
import subprocess
import threading
from typing import Callable, Optional

from PySide6.QtCore import QLocale, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFrame, QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMessageBox,
    QPushButton, QSpinBox, QToolButton, QVBoxLayout, QWidget,
)

from app.core import local_llm

BUILT_IN_PROMPT = '(built-in prompt)'
DEFAULT_TEST_LINE = '先輩、待ってください！'
FALLBACK_PROMPT = ('Translate each numbered line into natural {to_lang}. '
                   'Reply with exactly the same numbered lines and nothing else.')
OK_COLOR, BAD_COLOR, WAIT_COLOR, BUSY_COLOR = '#71d4db', '#e57373', '#a0a0a0', '#e0a84f'
START_HINT = ' · กด Check เพื่อเปิด Ollama'
BUSY_HINT = ' · เปิด Ollama ได้เมื่องานเสร็จ'


def _number_box(low: int, high: int) -> QSpinBox:
    """A spin box with Western digits: a Thai Windows locale would show ๓๐๐ for 300."""
    box = QSpinBox()
    box.setLocale(QLocale.c())
    box.setRange(low, high)
    return box


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet('color: #999; font-size: 9pt;')
    return label


class LocalLlmCard(QFrame):
    """Every widget writes one llm_* setting (or gpt_config) through setting_changed."""

    setting_changed = Signal(str, object)
    test_running = Signal(bool)  # a test loads the model: the window holds Start and Run Test meanwhile
    _models_ready = Signal(object, str, int)
    _test_done = Signal(str, bool)

    def __init__(self, configs_dir: str, servers: local_llm.Servers, vram_gb: float,
                 log: Callable[[str, str], None], target_language: Callable[[], str], parent=None):
        super().__init__(parent)
        self.configs_dir, self.servers, self.vram_gb = configs_dir, servers, vram_gb
        self.log, self.target_language = log, target_language
        self.project_dir = os.path.dirname(os.path.dirname(configs_dir))
        self.models = []
        self._refresh_id = 0  # a slow answer from a server the user has left is ignored
        self.busy_reason: Optional[str] = None  # set while a job or the visual test uses the GPU
        self._testing = False
        self.setObjectName('localLlmCard')
        self.setStyleSheet('#localLlmCard { border: 1px solid #3a3a3a; border-radius: 6px; }')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(6)
        layout.addLayout(self._build_header())
        self._build_server(layout)
        self._build_model(layout)
        self._build_device(layout)
        self._build_prompt(layout)
        self._build_advanced(layout)
        self._build_test(layout)
        self._models_ready.connect(self._show_models)
        self._test_done.connect(self._on_test_done)

    # --- building -------------------------------------------------------------------------------------------

    def _row(self, layout: QVBoxLayout, label: str, *widgets: QWidget, tooltip: str = '') -> None:
        row = QHBoxLayout()
        title = QLabel(label)
        if tooltip:
            title.setToolTip(tooltip)
        row.addWidget(title, stretch=1)
        box = QHBoxLayout()
        for widget in widgets:
            box.addWidget(widget, stretch=1 if isinstance(widget, (QComboBox, QLineEdit)) else 0)
        row.addLayout(box, stretch=2)
        layout.addLayout(row)

    def _segmented(self, values: list, labels: dict = None) -> tuple:
        container, group = QWidget(), QButtonGroup(self)
        box = QHBoxLayout(container)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(0)
        for value in values:
            button = QPushButton((labels or {}).get(value, value))
            button.setCheckable(True)
            button.setProperty('value', value)
            group.addButton(button)
            box.addWidget(button)
        return container, group

    def _build_header(self) -> QHBoxLayout:
        header = QHBoxLayout()
        title = QLabel('<b>LOCAL LLM</b>')
        title.setStyleSheet(f'color: {OK_COLOR};')
        self.status = QLabel('')
        self.check_button = QPushButton('Check')
        self.check_button.setToolTip('ต่อเซิร์ฟเวอร์ (เปิด Ollama ให้ถ้ายังไม่เปิด) แล้วอ่านรายชื่อโมเดล')
        self.check_button.clicked.connect(lambda: self.refresh(start_server=True))
        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.status)
        header.addWidget(self.check_button)
        return header

    def _build_server(self, layout: QVBoxLayout) -> None:
        container, self.server_group = self._segmented(list(local_llm.SERVERS))
        self.server_group.buttonClicked.connect(self._on_server_clicked)
        self._row(layout, 'Server:', container, tooltip='โปรแกรมที่รัน LLM ในเครื่อง')
        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText('http://localhost:11434/v1')
        self.url_edit.editingFinished.connect(lambda: self._emit('llm_url', self.url_edit.text().strip()))
        self._row(layout, 'Server URL:', self.url_edit)

    def _build_model(self, layout: QVBoxLayout) -> None:
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_chosen)
        refresh = QPushButton('⟳ Refresh')
        refresh.clicked.connect(lambda: self.refresh(start_server=True))
        self._row(layout, 'Model:', self.model_combo, refresh, tooltip='โมเดลที่โหลดไว้ในเซิร์ฟเวอร์ (ollama pull ...)')
        self.fit_label = _hint('')
        layout.addWidget(self.fit_label)

    def _build_device(self, layout: QVBoxLayout) -> None:
        container, self.device_group = self._segmented(['GPU', 'CPU'], {'CPU': 'CPU (เล่นเกมไปด้วย)'})
        self.device_group.buttonClicked.connect(self._on_device_clicked)
        self._row(layout, 'Run LLM on:', container,
                  tooltip='CPU: โปรแกรมเปิด Ollama อีกตัวที่มองไม่เห็นการ์ดจอ (พอร์ต 11435) · ช้ากว่าแต่ไม่แย่งเกม')
        self.free_vram = QCheckBox('ปลด LLM ออกจากหน่วยความจำทันทีเมื่อแปลเสร็จ')
        self.free_vram.toggled.connect(lambda on: self._emit('llm_free_vram', on))
        self._row(layout, 'Free VRAM:', self.free_vram,
                  tooltip='ได้ผลเต็มที่กับ Processing Mode = Stage by stage (Automatic เลือกให้เอง) · '
                          'Page by page จะปลดและโหลดใหม่ทุกหน้า (ช้าลง) · ใช้ได้กับ Ollama')

    def _build_prompt(self, layout: QVBoxLayout) -> None:
        self.prompt_combo = QComboBox()
        self.prompt_combo.currentIndexChanged.connect(self._on_prompt_chosen)
        edit, new = QPushButton('Edit'), QPushButton('＋ New')
        edit.clicked.connect(self._edit_prompt)
        new.clicked.connect(self._new_prompt)
        self._row(layout, 'Prompt:', self.prompt_combo, edit, new,
                  tooltip='คำสั่งที่ส่งให้ LLM ก่อนข้อความ · ไฟล์ .yaml ใน MangaStudio_Data/gpt_configs')
        self.context_spin = _number_box(0, 3)
        self.context_spin.valueChanged.connect(lambda v: self._emit('llm_context_pages', v))
        self._row(layout, 'Context pages:', self.context_spin, _hint('ส่งคำแปลของหน้าก่อน ๆ ให้ LLM ดูด้วย'))

    def _build_advanced(self, layout: QVBoxLayout) -> None:
        toggle = QToolButton()
        toggle.setText('LLM advanced')
        toggle.setCheckable(True)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(toggle)
        self.advanced = QWidget()
        inner = QVBoxLayout(self.advanced)
        inner.setContentsMargins(12, 0, 0, 0)
        self.timeout_spin = _number_box(10, 3600)
        self.timeout_spin.setSuffix(' s')
        self.timeout_spin.valueChanged.connect(lambda v: self._emit('llm_timeout', v))
        self._row(inner, 'Request timeout:', self.timeout_spin, _hint('บน CPU ต้องรอนาน'))
        self.lines_spin = _number_box(0, 200)
        self.lines_spin.setSpecialValueText('no limit')
        self.lines_spin.valueChanged.connect(lambda v: self._emit('llm_max_lines', v))
        self._row(inner, 'Lines per request:', self.lines_spin, _hint('น้อย = แม่นกว่า แต่ช้ากว่า'))
        self.temperature_edit = QLineEdit()
        self.temperature_edit.setPlaceholderText('ตาม Prompt')
        self.temperature_edit.editingFinished.connect(self._on_temperature_edited)
        self._row(inner, 'Temperature:', self.temperature_edit, _hint('ต่ำ = แปลตรง คงที่'))
        inner.addWidget(_hint('API key: ใส่ CUSTOM_OPENAI_API_KEY ในไฟล์ .env (Extra Settings › Manage API Keys) · '
                              'Ollama และ LM Studio ไม่ต้องใช้'))
        self.advanced.setVisible(False)
        layout.addWidget(self.advanced)

        def show_advanced(on: bool) -> None:
            toggle.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
            self.advanced.setVisible(on)

        toggle.toggled.connect(show_advanced)

    def _build_test(self, layout: QVBoxLayout) -> None:
        self.test_edit = QLineEdit(DEFAULT_TEST_LINE)
        self.test_button = QPushButton('Translate')
        self.test_button.clicked.connect(self.run_test)
        self._row(layout, 'Test:', self.test_edit, self.test_button, tooltip='ลองแปลหนึ่งบรรทัดก่อนรันทั้งโฟลเดอร์')
        self.busy_note = _hint('')
        self.busy_note.setStyleSheet(f'color: {BUSY_COLOR}; font-size: 9pt;')
        self.busy_note.hide()
        layout.addWidget(self.busy_note)
        self.test_result = _hint('')
        self.test_result.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.test_result)

    # --- values ---------------------------------------------------------------------------------------------

    def _inputs(self) -> list:
        return [self.server_group, self.device_group, self.url_edit, self.model_combo, self.free_vram,
                self.prompt_combo, self.context_spin, self.timeout_spin, self.lines_spin, self.temperature_edit]

    def load(self, settings: dict) -> None:
        """Show a job's settings without sending them back as changes."""
        s = local_llm.llm_settings(settings)
        for widget in self._inputs():
            widget.blockSignals(True)
        try:
            self._check(self.server_group, s['llm_server'])
            self._check(self.device_group, s['llm_device'])
            self.url_edit.setText(str(s['llm_url']))
            self._fill_models(self.models, str(s['llm_model']))
            self.free_vram.setChecked(bool(s['llm_free_vram']))
            self._fill_prompts(str(settings.get('gpt_config') or ''))
            self.context_spin.setValue(int(s['llm_context_pages']))
            self.timeout_spin.setValue(int(s['llm_timeout']))
            self.lines_spin.setValue(int(s['llm_max_lines']))
            self.temperature_edit.setText(str(s['llm_temperature']))
        finally:
            for widget in self._inputs():
                widget.blockSignals(False)
        self._update_device_choice()
        self._update_fit()

    def values(self) -> dict:
        """The settings as the card shows them."""
        model = self.model_combo.currentData()
        return {
            'llm_server': self._checked(self.server_group), 'llm_url': self.url_edit.text().strip(),
            'llm_model': model if model is not None else '', 'llm_device': self._checked(self.device_group),
            'llm_free_vram': self.free_vram.isChecked(), 'llm_context_pages': self.context_spin.value(),
            'llm_timeout': self.timeout_spin.value(), 'llm_max_lines': self.lines_spin.value(),
            'llm_temperature': self.temperature_edit.text().strip(),
            'gpt_config': self.prompt_combo.currentData() or '',
        }

    @staticmethod
    def _check(group: QButtonGroup, value: str) -> None:
        for button in group.buttons():
            button.setChecked(button.property('value') == value)

    @staticmethod
    def _checked(group: QButtonGroup) -> str:
        button = group.checkedButton()
        return button.property('value') if button else ''

    def _emit(self, key: str, value) -> None:
        self.setting_changed.emit(key, value)

    # --- reactions ------------------------------------------------------------------------------------------

    def _on_server_clicked(self, button: QPushButton) -> None:
        server = button.property('value')
        url = local_llm.SERVERS.get(server, '')
        if url:
            self.url_edit.setText(url)
        self._emit('llm_server', server)
        self._emit('llm_url', self.url_edit.text().strip())
        self._update_device_choice()
        self.refresh(start_server=False)

    def _on_device_clicked(self, button: QPushButton) -> None:
        self._emit('llm_device', button.property('value'))
        self._update_fit()
        self.refresh(start_server=False)

    def _update_device_choice(self) -> None:
        """Only Ollama can be started on the CPU by the app; other servers run where the user put them."""
        is_ollama = self._checked(self.server_group) == 'Ollama'
        for button in self.device_group.buttons():
            button.setEnabled(is_ollama)
        self.url_edit.setEnabled(not (is_ollama and self._checked(self.device_group) == 'CPU'))

    def _on_model_chosen(self, _index: int) -> None:
        self._emit('llm_model', self.model_combo.currentData() or '')
        self._update_fit()

    def _on_prompt_chosen(self, _index: int) -> None:
        self._emit('gpt_config', self.prompt_combo.currentData() or '')

    def _on_temperature_edited(self) -> None:
        text = self.temperature_edit.text().strip()
        try:
            if text and not 0 <= float(text) <= 2:
                raise ValueError
        except ValueError:
            self.log('WARNING', f"Temperature must be a number from 0 to 2, not '{text}'; the prompt's is used.")
            self.temperature_edit.setText('')
            text = ''
        self._emit('llm_temperature', text)

    def _update_fit(self) -> None:
        chosen = next((m for m in self.models if m.name == self.model_combo.currentData()), None)
        self.fit_label.setText(local_llm.fit_text(chosen, self.vram_gb, self._checked(self.device_group)))

    # --- models -----------------------------------------------------------------------------------------------

    def _fill_models(self, models: list, chosen: str) -> None:
        self.model_combo.clear()
        for model in models:
            self.model_combo.addItem(model.label, model.name)
        if chosen and self.model_combo.findData(chosen) < 0:
            self.model_combo.addItem(f'{chosen} (ไม่พบในเซิร์ฟเวอร์)', chosen)
        if chosen:
            self.model_combo.setCurrentIndex(self.model_combo.findData(chosen))

    def refresh(self, start_server: bool) -> None:
        """Read the server's models in the background; start the app's Ollama first if asked, unless the GPU is busy."""
        settings = self.values()
        allowed = start_server and self.busy_reason is None  # a starting Ollama probes the GPU
        hint = BUSY_HINT if start_server and not allowed else START_HINT
        self._refresh_id += 1
        self._set_status('● กำลังเชื่อมต่อ...', WAIT_COLOR)
        threading.Thread(target=self._fetch_models, args=(settings, allowed, self._refresh_id, hint),
                         daemon=True).start()

    def _fetch_models(self, settings: dict, start_server: bool, refresh_id: int, hint: str = START_HINT) -> None:
        """Worker thread: whatever goes wrong comes back as a status, never as a card stuck on 'connecting'."""
        server = None
        try:
            server = self.servers.for_settings(settings)
            if start_server and server is not None and not server.ensure_running(self.log):
                self._models_ready.emit(None, 'เปิด Ollama ไม่ได้ (ดู Log)', refresh_id)
                return
            self._models_ready.emit(local_llm.list_models(local_llm.server_url(settings)), '', refresh_id)
        except OSError as error:
            hint = hint if server is not None else ''
            self._models_ready.emit(None, f'ต่อไม่ได้{hint} ({error})', refresh_id)
        except Exception as error:  # a bad URL, an odd answer: show it
            self._models_ready.emit(None, f'ต่อไม่ได้ ({error})', refresh_id)

    def _show_models(self, models, error: str, refresh_id: int = 0) -> None:
        if refresh_id and refresh_id != self._refresh_id:
            return
        if models is None:
            self._set_status(f'● {error}', BAD_COLOR)
            return
        self.models = models
        chosen = self.model_combo.currentData() or ''
        self.model_combo.blockSignals(True)
        self._fill_models(models, chosen)
        self.model_combo.blockSignals(False)
        if not chosen and models:
            self._on_model_chosen(0)  # adding the first item selected it, but without a signal
        server = self._checked(self.server_group)
        where = ' · CPU' if server == 'Ollama' and self._checked(self.device_group) == 'CPU' else ''
        self._set_status(f'● เชื่อมต่อแล้ว · {server}{where} · {len(models)} โมเดล', OK_COLOR)
        self._update_fit()

    def _set_status(self, text: str, color: str) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(f'color: {color};')

    # --- prompts ----------------------------------------------------------------------------------------------

    def _fill_prompts(self, chosen: str) -> None:
        """List the prompt files and select one, quietly: the caller decides whether it is a change."""
        blocked = self.prompt_combo.blockSignals(True)
        self.prompt_combo.clear()
        self.prompt_combo.addItem(BUILT_IN_PROMPT, '')
        for name in local_llm.prompt_presets(self.configs_dir):
            self.prompt_combo.addItem(name, name)
        if chosen and self.prompt_combo.findData(chosen) < 0:
            self.prompt_combo.addItem(f'{chosen} (ไม่พบไฟล์)', chosen)
        self.prompt_combo.setCurrentIndex(max(0, self.prompt_combo.findData(chosen)))
        self.prompt_combo.blockSignals(blocked)

    def _prompt_path(self, name: str) -> str:
        return os.path.join(self.configs_dir, name)

    def _open_in_editor(self, path: str) -> None:
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(path)) and os.name == 'nt':
            subprocess.Popen(['notepad.exe', path])

    def _edit_prompt(self) -> None:
        name = self.prompt_combo.currentData()
        if not name or not os.path.isfile(self._prompt_path(name)):
            QMessageBox.information(self, 'Prompt', 'เลือกไฟล์ Prompt ก่อน หรือกด ＋ New เพื่อสร้าง')
            return
        self._open_in_editor(self._prompt_path(name))

    def _new_prompt(self) -> None:
        name, ok = QInputDialog.getText(self, 'New prompt', 'ชื่อไฟล์ (เช่น my-manga.yaml):')
        name = os.path.basename(name.strip())
        if not ok or not name:
            return
        if not name.endswith(('.yaml', '.yml')):
            name += '.yaml'
        path = self._prompt_path(name)
        if os.path.exists(path):
            QMessageBox.warning(self, 'New prompt', f'มีไฟล์ {name} อยู่แล้ว')
            return
        template = self._prompt_path(self.prompt_combo.currentData() or 'manga-ja-en.yaml')
        os.makedirs(self.configs_dir, exist_ok=True)
        if os.path.isfile(template):
            shutil.copyfile(template, path)
        else:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(f'chat_system_template: >\n  {FALLBACK_PROMPT}\n')
        self._fill_prompts(name)
        self._emit('gpt_config', name)
        self._open_in_editor(path)

    # --- test -------------------------------------------------------------------------------------------------

    def set_busy(self, reason: Optional[str]) -> None:
        """While a job or the visual test uses the GPU, Translate waits: it would load the LLM beside their models."""
        self.busy_reason = reason
        self.busy_note.setText(reason or '')
        self.busy_note.setVisible(bool(reason))
        self.test_button.setEnabled(reason is None and not self._testing)

    def _set_testing(self, testing: bool) -> None:
        self._testing = testing
        self.test_button.setEnabled(not testing and self.busy_reason is None)
        self.test_running.emit(testing)

    def run_test(self) -> None:
        if self.busy_reason:
            self._show_test_result(self.busy_reason, False)
            return
        settings, text = self.values(), self.test_edit.text().strip()
        if not settings['llm_model'] or not text:
            self._show_test_result('เลือกโมเดล (กด Check) และพิมพ์ข้อความก่อน', False)
            return
        to_lang = self.target_language() or 'English'
        name = settings['gpt_config']
        try:
            prompt = local_llm.system_prompt(self._prompt_path(name), to_lang) if name else ''
        except (OSError, ValueError) as error:
            self._show_test_result(f'อ่านไฟล์ Prompt ไม่ได้: {error}', False)
            return
        prompt = prompt or FALLBACK_PROMPT.replace('{to_lang}', to_lang)
        temperature = self._test_temperature(settings)
        self._set_testing(True)
        self._show_test_result('กำลังแปล... (ต้องโหลดโมเดลก่อน)', True)  # the button comes back when it is done
        threading.Thread(target=self._translate, args=(settings, prompt, text, temperature), daemon=True).start()

    def _test_temperature(self, settings: dict) -> float:
        """The temperature a job would use: the box, else the prompt file's, else the backend default."""
        try:
            return float(settings['llm_temperature'])
        except ValueError:
            name = settings['gpt_config']
            return local_llm.preset_temperature(self._prompt_path(name)) if name else 0.5

    def _translate(self, settings: dict, prompt: str, text: str, temperature: float) -> None:
        """Worker thread: always answers through _test_done, so the button comes back; frees the model first."""
        try:
            reply, ok = self._test_translation(settings, prompt, text, temperature)
        except Exception as error:
            reply, ok = f'แปลไม่ได้: {error}', False
        self._free_after_test(settings)
        self._test_done.emit(reply, ok)

    def _test_translation(self, settings: dict, prompt: str, text: str, temperature: float) -> tuple:
        server = self.servers.for_settings(settings)
        if server is not None and not server.ensure_running(self.log):
            return 'เปิด Ollama ไม่ได้ (ดู Log)', False
        reply = local_llm.try_translation(
            local_llm.server_url(settings), settings['llm_model'], prompt, text,
            timeout=float(settings['llm_timeout']), temperature=temperature, key=local_llm.api_key(self.project_dir))
        return reply, True

    def _free_after_test(self, settings: dict) -> None:
        """Drop the model when the job would free VRAM too, so it does not sit in memory for Ollama's 5 minutes."""
        s = local_llm.llm_settings(settings)
        if s['llm_server'] != 'Ollama' or not s['llm_free_vram']:
            return
        try:
            local_llm.free_model(local_llm.ollama_root(local_llm.server_url(s)), str(s['llm_model']))
        except Exception as error:  # the test answer still counts; the next run frees it anyway
            self.log('WARNING', f"Could not free {s['llm_model']} from Ollama after the test: {error}")

    def _on_test_done(self, text: str, ok: bool) -> None:
        self._set_testing(False)
        self._show_test_result(text, ok)

    def _show_test_result(self, text: str, ok: bool) -> None:
        self.test_result.setText(text)
        self.test_result.setStyleSheet(f"color: {'#ddd' if ok else BAD_COLOR}; font-size: 10pt;")
