"""The Font Size Preview window: a sample page at the size the user types in, and a button to save it."""

import os
from typing import Tuple

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QScrollArea, QSpinBox, QVBoxLayout)

from app.core import font_sample as fs

REDRAW_DELAY_MS = 250   # wait for the typing to stop before drawing a page again
REFIT_DELAY_MS = 120    # wait for the window to stop resizing before scaling the page again
PAPER_CHOICES = (('ขาว · พื้นในลูกโป่ง', 'white'), ('เทา · เห็นขอบตัวอักษร', 'tone'))
SAVE_FILTERS = 'PNG (*.png);;JPEG (*.jpg *.jpeg)'
SAVE_SUFFIXES = ('.png', '.jpg', '.jpeg')


def _timer(parent, delay_ms: int, slot) -> QTimer:
    timer = QTimer(parent, singleShot=True, interval=delay_ms)
    timer.timeout.connect(slot)
    return timer


class FontSampleDialog(QDialog):
    def __init__(self, style: fs.SampleStyle, page_size: Tuple[int, int], text: str, save_dir: str, parent=None):
        super().__init__(parent)
        self.style, self.save_dir = style, save_dir or ''
        self.setWindowTitle('Font Size Preview · ตัวอย่างขนาดฟอนต์')
        self.resize(1000, 820)

        self.width_box, self.height_box = self._page_box(page_size[0]), self._page_box(page_size[1])
        self.text_edit = QLineEdit(text)
        self.paper_box = QComboBox()
        for label, key in PAPER_CHOICES:
            self.paper_box.addItem(label, key)
        self.fit_box = QCheckBox('พอดีหน้าต่าง')
        self.fit_box.setChecked(True)
        self.view = QLabel(alignment=Qt.AlignmentFlag.AlignCenter)
        self.scroll = QScrollArea(widgetResizable=True)
        self.scroll.setWidget(self.view)
        self.status = QLabel(wordWrap=True)
        save_button, close_button = QPushButton('Save to disk…'), QPushButton('ปิด')
        save_button.clicked.connect(lambda _checked=False: self.save())
        close_button.clicked.connect(self.accept)
        self._lay_out(save_button, close_button)

        self._redraw_timer = _timer(self, REDRAW_DELAY_MS, self.refresh)
        self._refit_timer = _timer(self, REFIT_DELAY_MS, self._show)
        for signal in (self.width_box.valueChanged, self.height_box.valueChanged, self.text_edit.textChanged,
                       self.paper_box.currentIndexChanged):
            signal.connect(lambda *_: self._redraw_timer.start())
        self.fit_box.toggled.connect(lambda _on: self._show())
        self.image = None
        self.refresh()

    @staticmethod
    def _page_box(value: int) -> QSpinBox:
        box = QSpinBox()
        box.setRange(fs.MIN_PAGE, fs.MAX_PAGE)
        box.setValue(value)
        box.setSuffix(' px')
        return box

    def _lay_out(self, save_button: QPushButton, close_button: QPushButton) -> None:
        controls = QHBoxLayout()
        for widget in (QLabel('ขนาดหน้า:'), self.width_box, QLabel('×'), self.height_box,
                       QLabel('ข้อความ:'), self.text_edit, QLabel('พื้น:'), self.paper_box, self.fit_box):
            controls.addWidget(widget)
        controls.setStretchFactor(self.text_edit, 1)
        buttons = QHBoxLayout()
        buttons.addWidget(self.status, 1)
        buttons.addWidget(save_button)
        buttons.addWidget(close_button)
        layout = QVBoxLayout(self)
        layout.addLayout(controls)
        layout.addWidget(self.scroll, 1)
        layout.addLayout(buttons)

    def page_size(self) -> Tuple[int, int]:
        return self.width_box.value(), self.height_box.value()

    def page(self) -> fs.Page:
        width, height = self.page_size()
        return fs.Page(width, height, self.text_edit.text(), self.paper_box.currentData())

    def refresh(self) -> None:
        """Draw the page again at its full size, then show it; keep the last page when there is no memory."""
        self._redraw_timer.stop()
        try:
            self.image = fs.render_page(self.style, self.page())
        except MemoryError:
            width, height = self.page_size()
            self.status.setText(f'วาดหน้า {width} × {height} px ไม่ได้: หน่วยความจำไม่พอ ลองลดขนาดหน้า')
            return
        self._show()

    def _show(self) -> None:
        if self.image is None:
            return
        pixmap = QPixmap.fromImage(self.image)
        if self.fit_box.isChecked():
            room = self.scroll.viewport().size()
            pixmap = pixmap.scaled(max(1, room.width() - 4), max(1, room.height() - 4),
                                   Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.view.setPixmap(pixmap)
        shown = round(100 * pixmap.width() / max(1, self.image.width()))
        self.status.setText(f'{self.image.width()} × {self.image.height()} px · แสดงที่ {shown}% · '
                            f'บันทึกได้ขนาดเต็ม')

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self._show)   # the scroll area has its real size only once the window is laid out

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.fit_box.isChecked():
            self._refit_timer.start()

    def done(self, result: int) -> None:
        self._redraw_timer.stop()
        self._refit_timer.stop()
        super().done(result)

    def save(self) -> None:
        """Save the page at its full size where the user picks; say where it went, or why it did not."""
        width, height = self.page_size()
        suggested = os.path.join(self.save_dir, f'font-sample-{width}x{height}.png')
        path, chosen_filter = QFileDialog.getSaveFileName(self, 'Save font sample', suggested, SAVE_FILTERS)
        if not path:
            return
        suffix = os.path.splitext(path)[1].lower()
        if not suffix:
            path += '.jpg' if chosen_filter.startswith('JPEG') else '.png'
        elif suffix not in SAVE_SUFFIXES:
            self.status.setText(f'บันทึกไม่ได้: {os.path.basename(path)} · ใช้นามสกุล .png หรือ .jpg')
            return
        if self._redraw_timer.isActive():  # a change not drawn yet: save what the boxes say
            self.refresh()
        if self.image is not None and self.image.save(path):
            self.save_dir = os.path.dirname(path)
            self.status.setText(f'บันทึกแล้ว: {path}')
        else:
            self.status.setText(f'บันทึกไม่ได้: {path} (โฟลเดอร์มีอยู่จริงไหม และเขียนได้ไหม)')
