"""Общие элементы окна."""
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout, QWidget


class Worker(QThread):
    """Запускает долгую функцию вне окна: fn(progress) -> result."""
    progress = Signal(int, int)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def run(self):
        try:
            self.done.emit(self.fn(self.progress.emit))
        except Exception as e:
            self.failed.emit(str(e))


def label(text: str, name: str = "") -> QLabel:
    w = QLabel(text)
    w.setWordWrap(True)
    if name:
        w.setObjectName(name)
    return w


def button(text: str, primary: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setCursor(Qt.PointingHandCursor)
    if primary:
        b.setObjectName("primary")
    return b


class Card(QFrame):
    def __init__(self, caption: str):
        super().__init__()
        self.setObjectName("card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 10)
        self.value = label("—", "cardValue")
        lay.addWidget(self.value)
        lay.addWidget(label(caption, "cardLabel"))


class Page(QWidget):
    def __init__(self, title: str, subtitle: str):
        super().__init__()
        self.setObjectName("page")
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(32, 28, 32, 24)
        self.lay.setSpacing(12)
        self.lay.addWidget(label(title, "title"))
        self.lay.addWidget(label(subtitle, "muted"))
        self.lay.addSpacing(4)
