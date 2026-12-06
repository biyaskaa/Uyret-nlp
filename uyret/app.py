"""Главное окно Uyret."""
import json
import os
import sys
from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QThread, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from . import __version__, dataset, theme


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


class PlaceholderPage(Page):
    def __init__(self, title: str, subtitle: str):
        super().__init__(title, subtitle)
        self.lay.addStretch()
        note = label("Появится на следующем этапе.", "muted")
        note.setAlignment(Qt.AlignCenter)
        self.lay.addWidget(note)
        self.lay.addStretch()


class DataPage(Page):
    def __init__(self, settings: QSettings):
        super().__init__("Данные", "Папки с записями из terk-rec: аудио и тексты к ним.")
        self.settings = settings
        self.items: list[dataset.Item] = []
        self.worker: Worker | None = None

        self.sources = QListWidget()
        self.sources.setMaximumHeight(90)
        self.lay.addWidget(self.sources)

        row = QHBoxLayout()
        self.add_btn, self.del_btn = button("Добавить папки…"), button("Убрать")
        self.check_btn = button("Проверить", primary=True)
        for b in (self.add_btn, self.del_btn):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.check_btn)
        self.lay.addLayout(row)

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.hide()
        self.lay.addWidget(self.bar)

        cards = QHBoxLayout()
        self.c_files, self.c_hours = Card("записей годны"), Card("длительность")
        self.c_speakers, self.c_issues = Card("дикторы"), Card("ошибки / замечания")
        for c in (self.c_files, self.c_hours, self.c_speakers, self.c_issues):
            cards.addWidget(c)
        self.lay.addLayout(cards)

        self.hint = label("Добавьте папки и нажмите «Проверить».", "hint")
        self.lay.addWidget(self.hint)

        filt = QHBoxLayout()
        caption = label("Проблемные записи — двойной щелчок откроет файл", "muted")
        caption.setWordWrap(False)
        filt.addWidget(caption)
        filt.addStretch()
        self.filter = QButtonGroup(self)  # сегментный переключатель как в macOS
        seg = QHBoxLayout()
        seg.setSpacing(0)
        for i, (name, pos) in enumerate([("Все", "left"), ("Ошибки", "mid"), ("Замечания", "right")]):
            b = button(name)
            b.setCheckable(True)
            b.setChecked(i == 0)
            b.setProperty("seg", pos)
            self.filter.addButton(b, i)
            seg.addWidget(b)
        filt.addLayout(seg)
        self.lay.addLayout(filt)

        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Файл", "Проблема", "Текст"])
        self.table.verticalHeader().hide()
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setColumnWidth(1, 300)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.table.setTextElideMode(Qt.ElideRight)
        self.lay.addWidget(self.table, 1)

        bottom = QHBoxLayout()
        bottom.addStretch()
        self.prep_btn = button("Подготовить датасет…", primary=True)
        self.prep_btn.setEnabled(False)
        bottom.addWidget(self.prep_btn)
        self.lay.addLayout(bottom)

        self.add_btn.clicked.connect(self.add_source)
        self.del_btn.clicked.connect(self.remove_source)
        self.check_btn.clicked.connect(self.check)
        self.prep_btn.clicked.connect(self.prepare)
        self.filter.idClicked.connect(self.fill_table)
        self.table.cellDoubleClicked.connect(self.open_audio)

        for audio, text in json.loads(settings.value("sources", "[]")):
            self.add_source_item(audio, text)

    # --- источники ---
    def source_pairs(self) -> list[tuple[str, str]]:
        return [tuple(self.sources.item(i).data(Qt.UserRole)) for i in range(self.sources.count())]

    def save_sources(self):
        self.settings.setValue("sources", json.dumps(self.source_pairs(), ensure_ascii=False))

    def add_source_item(self, audio: str, text: str):
        it = QListWidgetItem(f"{audio}   →   {text}")
        it.setData(Qt.UserRole, [audio, text])
        self.sources.addItem(it)

    def add_source(self):
        audio = QFileDialog.getExistingDirectory(self, "Папка с аудио")
        if not audio:
            return
        text = QFileDialog.getExistingDirectory(self, "Папка с текстами", str(Path(audio).parent))
        if not text:
            return
        if [audio, text] in [list(p) for p in self.source_pairs()]:
            return
        self.add_source_item(audio, text)
        self.save_sources()

    def remove_source(self):
        for it in self.sources.selectedItems():
            self.sources.takeItem(self.sources.row(it))
        self.save_sources()

    # --- проверка ---
    def busy(self, on: bool):
        for b in (self.add_btn, self.del_btn, self.check_btn):
            b.setEnabled(not on)
        self.prep_btn.setEnabled(not on and any(it.ok for it in self.items))
        self.bar.setVisible(on)
        self.bar.setValue(0)

    def run(self, fn, on_done):
        self.busy(True)
        self.worker = Worker(fn)
        self.worker.progress.connect(lambda i, n: (self.bar.setMaximum(n), self.bar.setValue(i)))
        self.worker.done.connect(on_done)
        self.worker.failed.connect(lambda msg: QMessageBox.warning(self, "Ошибка", msg))
        self.worker.finished.connect(lambda: self.busy(False))
        self.worker.start()

    def check(self):
        pairs = self.source_pairs()
        missing = [p for pair in pairs for p in pair if not Path(p).is_dir()]
        if not pairs:
            QMessageBox.information(self, "Uyret", "Сначала добавьте папки с записями.")
            return
        if missing:
            QMessageBox.warning(self, "Uyret", "Папка не найдена:\n" + "\n".join(missing))
            return
        self.items = []
        self.run(lambda progress: dataset.analyze_all(dataset.scan(pairs), progress), self.show_result)

    def show_result(self, items):
        self.items = items
        s = dataset.summarize(items)
        self.c_files.value.setText(f"{s['good']} из {s['total']}")
        h = s["hours"]
        self.c_hours.value.setText(f"{h:.1f} ч" if h >= 1 else f"{h * 60:.0f} мин" if h >= 1 / 60 else f"{h * 3600:.0f} с")
        self.c_speakers.value.setText(str(len(s["speakers"])))
        self.c_speakers.setToolTip(", ".join(s["speakers"]))
        self.c_issues.value.setText(f"{s['errors']} / {s['warnings']}")
        self.hint.setText(s["hint"] + ("  Записи с ошибками в датасет не попадут." if s["errors"] else ""))
        self.fill_table()

    def fill_table(self):
        mode = self.filter.checkedId()
        c = theme.colors()
        rows = [(it, level, msg) for it in self.items for level, msg in it.issues
                if mode == 0 or (mode == 1) == (level == dataset.ERROR)]
        self.table.setRowCount(len(rows))
        for r, (it, level, msg) in enumerate(rows):
            name = QTableWidgetItem(it.id)
            name.setData(Qt.UserRole, str(it.audio) if it.audio else "")
            problem = QTableWidgetItem(msg)
            problem.setToolTip(msg)
            problem.setForeground(QColor(c["err"] if level == dataset.ERROR else c["warn"]))
            self.table.setItem(r, 0, name)
            self.table.setItem(r, 1, problem)
            self.table.setItem(r, 2, QTableWidgetItem(it.text))

    def open_audio(self, row: int, _col: int):
        path = self.table.item(row, 0).data(Qt.UserRole)
        if path and sys.platform == "win32":
            os.startfile(path)

    # --- подготовка ---
    def prepare(self):
        out = QFileDialog.getExistingDirectory(self, "Куда сохранить датасет")
        if not out:
            return
        out_dir = Path(out)
        if any(out_dir.iterdir()):
            out_dir = out_dir / "uyret_dataset"
            if out_dir.exists() and any(out_dir.iterdir()):
                if QMessageBox.question(self, "Uyret", f"{out_dir} уже есть. Перезаписать?") != QMessageBox.Yes:
                    return
        items = self.items
        self.run(lambda progress: dataset.prepare(items, out_dir, progress=progress),
                 lambda n: QMessageBox.information(self, "Готово", f"Подготовлено записей: {n}\n{out_dir}"))


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Uyret")
        self.resize(1040, 700)
        self.setMinimumSize(820, 560)
        self.settings = QSettings("Uyret", "Uyret")

        self.nav = QListWidget()
        self.nav.setObjectName("sidebar")
        self.nav.setFixedWidth(190)
        self.pages = QStackedWidget()
        for name, page in [
            ("Данные", DataPage(self.settings)),
            ("Обучение", PlaceholderPage("Обучение", "Дообучение или обучение с нуля, график и примеры голоса.")),
            ("Проверка", PlaceholderPage("Проверка", "Напишите текст и послушайте модель.")),
            ("Экспорт", PlaceholderPage("Экспорт", "Модель .onnx для Piper.")),
        ]:
            self.nav.addItem(name)
            self.pages.addWidget(page)
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)

        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self.nav)
        lay.addWidget(self.pages, 1)
        self.setCentralWidget(central)
        self.statusBar().hide()

    def closeEvent(self, event):
        worker = self.pages.widget(0).worker
        if worker and worker.isRunning():
            worker.wait()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Uyret")
    app.setApplicationVersion(__version__)
    theme.apply(app)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
