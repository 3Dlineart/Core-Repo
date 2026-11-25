"""Reusable LineForge UI atoms."""

from __future__ import annotations

from typing import Iterable

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from . import theme


class Panel(QFrame):
    def __init__(self, title: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 13)
        outer.setSpacing(11)

        header = QHBoxLayout()
        header.setSpacing(6)
        self.title_label = QLabel(title.upper())
        self.title_label.setObjectName("panelTitle")
        header.addWidget(self.title_label)
        header.addStretch(1)
        self.header = header
        outer.addLayout(header)

        self.body = QVBoxLayout()
        self.body.setSpacing(9)
        outer.addLayout(self.body)
        self._outer = outer

    def add(self, widget: QWidget) -> QWidget:
        self.body.addWidget(widget)
        return widget

    def add_layout(self, layout) -> None:
        self.body.addLayout(layout)

    def add_stretch(self) -> None:
        self.body.addStretch(1)


class SliderRow(QWidget):
    """Label + slider + live numeric readout with reliable float precision."""

    valueChanged = Signal(float)
    editingStarted = Signal()
    editingFinished = Signal()

    def __init__(self, label: str, minimum: float, maximum: float, value: float,
                 suffix: str = "", step: float = 1.0, decimals: int = 0,
                 parent=None, tooltip: str = "") -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = float(step)
        self._decimals = int(decimals)
        self._suffix = suffix
        self._value = float(value)
        self._block = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        head = QHBoxLayout()
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.label = QLabel(label)
        self.label.setObjectName("sectionLabel")
        self.value_label = QLabel()
        self.value_label.setObjectName("value")
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        head.addWidget(self.label, 1)
        head.addWidget(self.value_label)
        layout.addLayout(head)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(max(1, round((self._max - self._min) / self._step)))
        self.slider.setSingleStep(1)
        self.slider.setPageStep(max(1, self.slider.maximum() // 10))
        self.slider.setValue(self._to_slider(self._value))
        self.slider.setCursor(Qt.PointingHandCursor)
        if tooltip:
            self.setToolTip(tooltip)
        layout.addWidget(self.slider)

        self.slider.valueChanged.connect(self._on_slider)
        self.slider.sliderPressed.connect(self.editingStarted.emit)
        self.slider.sliderReleased.connect(self._on_release)
        self.slider.actionTriggered.connect(self._on_action)
        self._update_text()

    def _to_slider(self, value: float) -> int:
        return int(round((value - self._min) / self._step))

    def _from_slider(self, raw: int) -> float:
        value = self._min + raw * self._step
        return max(self._min, min(self._max, round(value, 4)))

    def _on_slider(self, raw: int) -> None:
        self._value = self._from_slider(raw)
        self._update_text()
        if not self._block:
            self.valueChanged.emit(self._value)

    def _on_release(self) -> None:
        self.editingFinished.emit()

    def _on_action(self, _action: int) -> None:
        # Keyboard/arrow interaction still commits a usable history state.
        if not self.slider.isSliderDown():
            self.editingStarted.emit()
            self.editingFinished.emit()

    def _update_text(self) -> None:
        if self._decimals:
            text = f"{self._value:.{self._decimals}f}"
        else:
            text = f"{int(round(self._value))}"
        self.value_label.setText(f"{text}{self._suffix}")

    def value(self) -> float:
        return self._value

    def set_value(self, value: float) -> None:
        value = max(self._min, min(self._max, float(value)))
        self._block = True
        self._value = value
        self.slider.setValue(self._to_slider(value))
        self._update_text()
        self._block = False

    def set_suffix(self, suffix: str) -> None:
        self._suffix = suffix
        self._update_text()


class ToggleRow(QWidget):
    toggled = Signal(bool)

    def __init__(self, label: str, checked: bool = False, hint: str = "", parent=None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.box = QCheckBox(label)
        self.box.setChecked(checked)
        self.box.toggled.connect(self.toggled.emit)
        layout.addWidget(self.box)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setObjectName("hint")
            hint_label.setWordWrap(True)
            hint_label.setContentsMargins(24, 0, 0, 0)
            layout.addWidget(hint_label)

    def isChecked(self) -> bool:
        return self.box.isChecked()

    def setChecked(self, value: bool) -> None:
        self.box.setChecked(bool(value))


class SegmentedControl(QFrame):
    changed = Signal(int)

    def __init__(self, options: Iterable[str], parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("toolbar")
        self.setStyleSheet(
            "QFrame#toolbar { background: #0F141B; border: 1px solid #242D39;"
            " border-radius: 9px; }"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self.buttons: list[QPushButton] = []
        for index, text in enumerate(options):
            button = QPushButton(text)
            button.setObjectName("segment")
            button.setCheckable(True)
            button.setCursor(Qt.PointingHandCursor)
            button.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
            self._group.addButton(button, index)
            layout.addWidget(button)
            self.buttons.append(button)
        if self.buttons:
            self.buttons[0].setChecked(True)
        self._group.idClicked.connect(self.changed.emit)

    def set_index(self, index: int) -> None:
        if 0 <= index < len(self.buttons):
            self.buttons[index].setChecked(True)

    def index(self) -> int:
        return self._group.checkedId()


class StatusBadge(QLabel):
    def __init__(self, text: str = "", state: str = "idle", parent=None) -> None:
        super().__init__(text, parent)
        self.setObjectName("badge")
        self.setAlignment(Qt.AlignCenter)
        self.set_state(text, state)

    def set_state(self, text: str, state: str) -> None:
        self.setText(text)
        self.setProperty("state", state)
        self.style().unpolish(self)
        self.style().polish(self)


class Divider(QFrame):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setFixedHeight(1)
        self.setStyleSheet(f"background: {theme.PANEL_EDGE}; border: none;")


class LogoMark(QWidget):
    def __init__(self, size: int = 34, parent=None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(1, 1, self.width() - 2, self.height() - 2)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#171D26"))
        p.drawRoundedRect(rect, 10, 10)
        p.setPen(QPen(QColor(theme.ACCENT), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), 10, 10)

        # One unbroken stroke, forming a stylised "L" wave.
        path = QPainterPath(QPointF(9, 24))
        path.cubicTo(11, 10, 18, 10, 19, 16)
        path.cubicTo(20, 22, 13, 25, 16, 13)
        path.cubicTo(17.5, 7, 22, 9, 25, 20)
        pen = QPen(QColor(theme.ACCENT), 1.7)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        p.drawPath(path)
        p.end()


class BrandHeader(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(LogoMark(36))
        text = QVBoxLayout()
        text.setContentsMargins(0, 0, 0, 0)
        text.setSpacing(0)
        name = QLabel("LINEFORGE")
        name.setObjectName("brand")
        sub = QLabel("PHOTO  →  CONTINUOUS LINE")
        sub.setObjectName("brandSub")
        text.addWidget(name)
        text.addWidget(sub)
        layout.addLayout(text)


def small_label(text: str, object_name: str = "hint") -> QLabel:
    label = QLabel(text)
    label.setObjectName(object_name)
    label.setWordWrap(True)
    return label


def make_button(text: str, kind: str = "", tooltip: str = "") -> QPushButton:
    button = QPushButton(text)
    if kind:
        button.setObjectName(kind)
    button.setCursor(Qt.PointingHandCursor)
    if tooltip:
        button.setToolTip(tooltip)
    return button


def elide_label(label: QLabel, text: str, max_chars: int = 34) -> None:
    if len(text) > max_chars:
        text = "…" + text[-(max_chars - 1):]
    label.setText(text)
    label.setToolTip(text)
