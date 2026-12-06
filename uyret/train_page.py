"""Экран «Обучение»: установка компонентов, настройки, запуск и прогресс."""
import os
import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QPointF, QProcess, QSettings, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog,
    QFormLayout, QHBoxLayout, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit,
    QProgressBar, QSpinBox, QVBoxLayout, QWidget,
)

from . import env, theme, training
from .training import Settings
from .widgets import Page, Worker, button, label


def fmt_duration(sec: float) -> str:
    sec = int(sec)
    if sec < 3600:
        return f"{max(1, sec // 60)} мин"
    h, m = divmod(sec // 60, 60)
    return f"{h} ч {m} мин" if h < 48 else f"{h // 24} дн {h % 24} ч"


class Chart(QWidget):
    """Минимальный график ошибки по эпохам."""

    def __init__(self):
        super().__init__()
        self.points: list[tuple[float, float]] = []
        self.setMinimumHeight(150)

    def clear(self):
        self.points = []
        self.update()

    def add(self, x: float, y: float):
        self.points.append((x, y))
        self.update()

    def paintEvent(self, _):
        c = theme.colors()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect().adjusted(44, 22, -12, -22)
        p.setPen(QColor(c["muted"]))
        p.drawText(self.rect().adjusted(0, 0, 0, 0), Qt.AlignLeft | Qt.AlignTop,
                   "Ошибка на проверочных записях (val_mel) — чем ниже, тем лучше")
        p.setPen(QPen(QColor(c["line"]), 1))
        p.drawLine(r.bottomLeft(), r.bottomRight())
        if len(self.points) < 2:
            p.setPen(QColor(c["muted"]))
            p.drawText(r, Qt.AlignCenter, "График появится после первых эпох")
            return
        xs, ys = [x for x, _ in self.points], [y for _, y in self.points]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        if x1 == x0:
            x1 += 1
        if y1 == y0:
            y1 += 1e-6
        def pt(x, y):
            return QPointF(r.left() + (x - x0) / (x1 - x0) * r.width(),
                           r.bottom() - (y - y0) / (y1 - y0) * r.height())
        path = QPainterPath(pt(*self.points[0]))
        for x, y in self.points[1:]:
            path.lineTo(pt(x, y))
        p.setPen(QPen(QColor(c["accent"]), 2))
        p.drawPath(path)
        p.setPen(QColor(c["muted"]))
        p.drawText(4, r.top() + 4, f"{y1:.3f}")
        p.drawText(4, r.bottom(), f"{y0:.3f}")
        p.drawText(r.left(), r.bottom() + 16, f"эпоха {x0:.0f}")
        p.drawText(r.adjusted(0, 0, 0, 18), Qt.AlignRight | Qt.AlignBottom, f"{x1:.0f}")


class SettingsDialog(QDialog):
    def __init__(self, parent, s: Settings, rec_epochs: int, rec_batch: int):
        super().__init__(parent)
        self.setWindowTitle("Расширенные настройки")
        self.setMinimumWidth(680)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 16)
        form = QFormLayout()
        form.setVerticalSpacing(4)
        form.setLabelAlignment(Qt.AlignRight)

        def row(title, widget, hint):
            if hasattr(widget, "setButtonSymbols"):
                widget.setButtonSymbols(QSpinBox.NoButtons)
            widget.setToolTip(hint)
            form.addRow(title, widget)
            if hint:
                h = label(hint, "muted")
                h.setWordWrap(False)
                form.addRow("", h)

        self.base = QComboBox()
        for key, title, _ in training.BASE_MODELS:
            self.base.addItem(title, key)
        self.base.setCurrentIndex(max(0, self.base.findData(s.base)))
        row("Основа для дообучения", self.base,
            "Турецкий ближе всего по звукам. Лучше голос того же пола.")
        self.epochs = QSpinBox()
        self.epochs.setRange(0, 20000)
        self.epochs.setSpecialValueText(f"авто ({rec_epochs})")
        self.epochs.setValue(s.epochs)
        row("Эпохи", self.epochs, "Проходов по всем записям. Больше — лучше, но дольше.")
        self.batch = QSpinBox()
        self.batch.setRange(0, 64)
        self.batch.setSpecialValueText(f"авто ({rec_batch})")
        self.batch.setValue(s.batch_size)
        row("Размер батча", self.batch, "Записей за шаг. Мало памяти видеокарты — уменьшите.")
        self.lr = QDoubleSpinBox()
        self.lr.setDecimals(5)
        self.lr.setRange(0.00001, 0.01)
        self.lr.setSingleStep(0.00005)
        self.lr.setValue(s.learning_rate)
        row("Скорость обучения", self.lr, "Шаг изменения весов. Обычно не трогают (0.0002).")
        self.val = QDoubleSpinBox()
        self.val.setRange(1, 30)
        self.val.setSuffix(" %")
        self.val.setValue(s.validation_split * 100)
        row("Проверочная часть", self.val, "Доля записей, на которых модель не учится, а проверяется.")
        self.tests = QSpinBox()
        self.tests.setRange(1, 20)
        self.tests.setValue(s.test_examples)
        row("Примеров голоса", self.tests, "Сколько фраз модель озвучивает для прослушивания.")
        self.every = QSpinBox()
        self.every.setRange(1, 500)
        self.every.setValue(s.sample_every)
        row("Сохранять примеры каждые", self.every, "Эпох между сохранёнными примерами.")
        self.device = QComboBox()
        for key, title in (("auto", "Автоматически"), ("gpu", "Видеокарта"), ("cpu", "Процессор (очень медленно)")):
            self.device.addItem(title, key)
        self.device.setCurrentIndex(max(0, self.device.findData(s.device)))
        row("Устройство", self.device, "")
        self.bucket = QCheckBox("Группировать записи по длине (быстрее)")
        self.bucket.setChecked(s.length_bucketing)
        self.trim = QCheckBox("Обрезать тишину по краям")
        self.trim.setChecked(s.trim_silence)
        self.mos = QCheckBox("Оценивать естественность голоса (MOS, +400 МБ)")
        self.mos.setChecked(s.mos)
        for cb in (self.bucket, self.trim, self.mos):
            form.addRow("", cb)
        lay.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults)
        buttons.button(QDialogButtonBox.Ok).setText("Сохранить")
        buttons.button(QDialogButtonBox.Cancel).setText("Отмена")
        buttons.button(QDialogButtonBox.RestoreDefaults).setText("По умолчанию")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self.restore)
        lay.addWidget(buttons)
        self.mode = s.mode

    def restore(self):
        d = Settings()
        self.base.setCurrentIndex(self.base.findData(d.base))
        self.epochs.setValue(d.epochs)
        self.batch.setValue(d.batch_size)
        self.lr.setValue(d.learning_rate)
        self.val.setValue(d.validation_split * 100)
        self.tests.setValue(d.test_examples)
        self.every.setValue(d.sample_every)
        self.device.setCurrentIndex(self.device.findData(d.device))
        self.bucket.setChecked(d.length_bucketing)
        self.trim.setChecked(d.trim_silence)
        self.mos.setChecked(d.mos)

    def result_settings(self) -> Settings:
        return Settings(
            mode=self.mode, base=self.base.currentData(), epochs=self.epochs.value(),
            batch_size=self.batch.value(), learning_rate=self.lr.value(),
            validation_split=self.val.value() / 100, test_examples=self.tests.value(),
            sample_every=self.every.value(), length_bucketing=self.bucket.isChecked(),
            trim_silence=self.trim.isChecked(), mos=self.mos.isChecked(), device=self.device.currentData(),
        )


class TrainPage(Page):
    def __init__(self, settings: QSettings):
        super().__init__("Обучение", "Дообучение готового голоса или обучение с нуля на подготовленном датасете.")
        self.settings = settings
        self.s = Settings.from_json(settings.value("train_settings", ""))
        self.data: training.DatasetInfo | None = None
        self.phrases: dict[str, str] = {}
        self.gpu = env.detect_gpu()
        self.proc: QProcess | None = None
        self.task = ""  # install | train
        self.worker: Worker | None = None
        self.reader: training.EventReader | None = None
        self.max_epochs = 0
        self.speed_ref: tuple[float, float] | None = None
        self.stopping = False
        self.got_error = False

        # датасет
        row = QHBoxLayout()
        self.data_label = label("Датасет не выбран", "hint")
        row.addWidget(self.data_label, 1)
        self.pick_btn = button("Выбрать…")
        row.addWidget(self.pick_btn)
        self.lay.addLayout(row)

        # компоненты и видеокарта
        row = QHBoxLayout()
        self.env_label = label("", "muted")
        row.addWidget(self.env_label, 1)
        self.install_btn = button("Установить компоненты")
        row.addWidget(self.install_btn)
        self.lay.addLayout(row)

        # режим
        row = QHBoxLayout()
        self.mode = QButtonGroup(self)
        for i, (name, pos) in enumerate([("Дообучение", "left"), ("С нуля", "right")]):
            b = button(name)
            b.setCheckable(True)
            b.setProperty("seg", pos)
            self.mode.addButton(b, i)
            row.addWidget(b)
        row.setSpacing(0)
        row.addSpacing(16)
        self.base = QComboBox()
        for key, title, _ in training.BASE_MODELS:
            self.base.addItem(title, key)
        row.addWidget(self.base)
        row.addStretch()
        self.adv_btn = button("Расширенные настройки…")
        row.addWidget(self.adv_btn)
        self.lay.addLayout(row)
        self.summary = label("", "muted")
        self.lay.addWidget(self.summary)

        # запуск
        row = QHBoxLayout()
        self.start_btn = button("Начать обучение", primary=True)
        self.stop_btn = button("Остановить")
        self.stop_btn.setToolTip("Сохранит чекпойнт; потом можно продолжить с того же места")
        row.addWidget(self.start_btn)
        row.addWidget(self.stop_btn)
        self.status = label("", "")
        row.addSpacing(8)
        row.addWidget(self.status, 1)
        self.lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setRange(0, 1000)
        self.lay.addWidget(self.bar)

        self.chart = Chart()
        self.lay.addWidget(self.chart, 1)

        row = QHBoxLayout()
        row.addWidget(label("Примеры голоса — двойной щелчок, чтобы послушать", "muted"), 1)
        self.log_btn = button("Журнал")
        self.log_btn.setCheckable(True)
        row.addWidget(self.log_btn)
        self.lay.addLayout(row)
        self.samples = QListWidget()
        self.samples.setMaximumHeight(110)
        self.lay.addWidget(self.samples)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        self.log.setMinimumHeight(160)
        self.log.hide()
        self.lay.addWidget(self.log)

        self.timer = QTimer(self)
        self.timer.setInterval(1000)
        self.timer.timeout.connect(self.poll)

        self.pick_btn.clicked.connect(self.pick_dataset)
        self.install_btn.clicked.connect(self.install)
        self.mode.idClicked.connect(self.mode_changed)
        self.base.currentIndexChanged.connect(self.base_changed)
        self.adv_btn.clicked.connect(self.advanced)
        self.start_btn.clicked.connect(self.start)
        self.stop_btn.clicked.connect(self.stop)
        self.log_btn.toggled.connect(self.log.setVisible)
        self.samples.itemDoubleClicked.connect(self.play_sample)

        self.mode.button(0 if self.s.mode == "finetune" else 1).setChecked(True)
        self.base.setCurrentIndex(max(0, self.base.findData(self.s.base)))
        saved = settings.value("dataset", "")
        if saved and Path(saved).is_dir():
            self.set_dataset(saved, quiet=True)
        self.refresh()

    # --- состояние ---
    def running(self) -> bool:
        return self.proc is not None and self.proc.state() != QProcess.NotRunning

    def refresh(self):
        busy = self.running() or (self.worker is not None and self.worker.isRunning())
        ok = env.installed()
        gpu = f"Видеокарта: {self.gpu}" if self.gpu else "Видеокарта NVIDIA не найдена — обучение пойдёт на процессоре (очень медленно)"
        self.env_label.setText(("Компоненты установлены. " if ok else "Нужно один раз установить компоненты (~3 ГБ). ") + gpu)
        self.install_btn.setVisible(not ok or self.task == "install")
        self.install_btn.setEnabled(not busy)
        for w in (self.pick_btn, self.adv_btn, self.base, *self.mode.buttons()):
            w.setEnabled(not busy)
        self.base.setVisible(self.s.mode == "finetune")
        self.start_btn.setEnabled(not busy and ok and self.data is not None)
        self.stop_btn.setEnabled(self.running() and self.task == "train" and not self.stopping)
        has_last = self.data is not None and training.last_checkpoint(training.run_dir(self.data))
        self.start_btn.setText("Продолжить обучение" if has_last and not busy else "Начать обучение")
        if self.data:
            epochs, batch = training.resolved(self.s, self.data, self.gpu)
            dev = {"cpu": "процессор"}.get(self.s.device, "видеокарта" if self.gpu else "процессор")
            extra = ""
            if self.s.mode == "finetune" and not training.base_ckpt_path(self.s.base).exists():
                extra = " · основа скачается при запуске (~850 МБ)"
            self.summary.setText(f"{epochs} эпох · батч {batch} · {dev}{extra}")

    def save(self):
        self.settings.setValue("train_settings", self.s.to_json())
        self.refresh()

    def mode_changed(self, i: int):
        self.s.mode = "finetune" if i == 0 else "scratch"
        if self.s.mode == "scratch" and self.data and self.data.hours < 5:
            self.status.setText("Для обучения с нуля мало данных: нужно 5+ часов, иначе голос будет невнятным.")
        self.save()

    def base_changed(self, _):
        self.s.base = self.base.currentData()
        self.save()

    def advanced(self):
        if not self.data:
            QMessageBox.information(self, "Uyret", "Сначала выберите датасет.")
            return
        rec_e = training.recommend_epochs(self.s.mode, self.data.hours, self.data.mean_sec)
        rec_b = training.recommend_batch(self.gpu)
        dlg = SettingsDialog(self, self.s, rec_e, rec_b)
        if dlg.exec():
            self.s = dlg.result_settings()
            self.base.setCurrentIndex(max(0, self.base.findData(self.s.base)))
            self.save()

    # --- датасет ---
    def pick_dataset(self):
        path = QFileDialog.getExistingDirectory(self, "Папка подготовленного датасета")
        if path:
            self.set_dataset(path)

    def set_dataset(self, path: str, quiet: bool = False):
        try:
            self.data = training.read_dataset(Path(path))
        except (ValueError, OSError) as e:
            self.data = None
            self.data_label.setText("Датасет не выбран")
            if not quiet:
                QMessageBox.warning(self, "Uyret", str(e))
            self.refresh()
            return
        d = self.data
        h = f"{d.hours:.1f} ч" if d.hours >= 1 else f"{d.hours * 60:.0f} мин"
        self.data_label.setText(f"{d.path}\n{d.count} записей · {h} · дикторов: {len(d.speakers)}")
        self.settings.setValue("dataset", str(d.path))
        self.phrases = {row[2]: row[1] for row in training.read_rows(d.path)}  # фонемы -> текст
        self.load_history()
        self.refresh()

    def load_history(self):
        """Показать график и примеры прошлого обучения этого датасета."""
        self.chart.clear()
        self.samples.clear()
        self.reader = training.EventReader(training.run_dir(self.data) / "events.jsonl")
        for e in self.reader.read():
            self.handle(e, history=True)
        self.status.setText("")

    # --- установка компонентов ---
    def install(self):
        self.task = "install"
        self.log_btn.setChecked(True)
        self.status.setText("Готовлю установку…")
        self.worker = Worker(lambda progress: env.install_steps(self.gpu))
        self.worker.done.connect(self.run_steps)
        self.worker.failed.connect(lambda m: self.fail(f"Не удалось скачать установщик: {m}"))
        self.worker.finished.connect(self.refresh)
        self.worker.start()
        self.refresh()

    def run_steps(self, steps):
        self.steps = list(steps)
        self.next_step()

    def next_step(self):
        if not self.steps:
            env.mark_installed()
            self.task = ""
            self.status.setText("Компоненты установлены.")
            self.refresh()
            return
        title, cmd = self.steps.pop(0)
        self.status.setText(f"Установка: {title}…")
        self.append_log(f"$ {' '.join(cmd)}")
        self.launch(cmd, self.step_done)

    def step_done(self, code: int):
        if code == 0:
            self.next_step()
        else:
            self.task = ""
            self.fail("Установка не удалась — подробности в журнале. Проверьте интернет и попробуйте ещё раз.")

    # --- процесс ---
    def launch(self, cmd: list[str], on_finish):
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_output)
        self.proc.finished.connect(lambda code, _status: (self.read_output(), on_finish(code), self.refresh()))
        self.proc.errorOccurred.connect(lambda err: self.append_log(f"Ошибка запуска: {err}"))
        envs = self.proc.processEnvironment()
        envs.insert("PYTHONIOENCODING", "utf-8")
        envs.insert("PYTHONUNBUFFERED", "1")
        envs.insert("NUMBA_CACHE_DIR", str(env.home() / "numba"))
        self.proc.setProcessEnvironment(envs)
        self.proc.start(cmd[0], cmd[1:])
        self.refresh()

    def read_output(self):
        if self.proc:
            text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", "replace")
            for line in text.replace("\r", "\n").splitlines():
                if line.strip():
                    self.append_log(line)

    def append_log(self, line: str):
        self.log.appendPlainText(line)
        if self.data and self.task == "train":
            with (training.run_dir(self.data) / "log.txt").open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def fail(self, message: str):
        self.status.setText(message)
        self.log_btn.setChecked(True)
        QMessageBox.warning(self, "Uyret", message)
        self.refresh()

    # --- обучение ---
    def start(self):
        run = training.run_dir(self.data)
        resume = training.last_checkpoint(run)
        if resume:
            box = QMessageBox(QMessageBox.Question, "Uyret", "Есть незаконченное обучение этого датасета.",
                              parent=self)
            cont = box.addButton("Продолжить", QMessageBox.AcceptRole)
            anew = box.addButton("Начать заново", QMessageBox.DestructiveRole)
            box.addButton("Отмена", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() == anew:
                if QMessageBox.question(self, "Uyret", "Удалить прошлые чекпойнты и примеры и начать заново?") \
                        != QMessageBox.Yes:
                    return
                resume = None
            elif box.clickedButton() != cont:
                return
        if not resume and run.exists():
            for name in ("checkpoints", "samples", "cache"):
                shutil.rmtree(run / name, ignore_errors=True)
            for name in ("events.jsonl", "log.txt"):
                (run / name).unlink(missing_ok=True)
            self.load_history()
        if self.s.mode == "finetune" and not resume and not training.base_ckpt_path(self.s.base).exists():
            self.task = "train"
            self.status.setText("Скачиваю основу для дообучения…")
            self.bar.setRange(0, 0)
            self.worker = Worker(lambda progress: training.download_base(self.s.base, progress))
            self.worker.progress.connect(lambda i, n: (self.bar.setRange(0, n), self.bar.setValue(i),
                                                       self.status.setText(f"Скачиваю основу: {i} из {n} МБ")))
            self.worker.done.connect(lambda _: self.launch_training(None))
            self.worker.failed.connect(lambda m: (setattr(self, "task", ""), self.bar.setRange(0, 1000),
                                                  self.fail(f"Не удалось скачать основу: {m}")))
            self.worker.finished.connect(self.refresh)
            self.worker.start()
            self.refresh()
            return
        self.launch_training(resume)

    def launch_training(self, resume: Path | None):
        self.task, self.stopping, self.got_error = "train", False, False
        self.speed_ref = None
        self.bar.setRange(0, 1000)
        self.status.setText("Запуск… первая эпоха начнётся после подготовки данных")
        cmd = training.command(self.s, self.data, self.gpu, resume)
        self.append_log("$ " + " ".join(cmd))
        self.launch(cmd, self.training_done)
        self.timer.start()

    def stop(self):
        if not self.running():
            return
        self.stopping = True
        if self.max_epochs:
            (training.run_dir(self.data) / "stop").write_text("stop", encoding="utf-8")
            self.status.setText("Останавливаю: сохраняю чекпойнт…")
        else:  # ещё идёт подготовка данных, сохранять нечего
            self.proc.kill()
        self.refresh()

    def training_done(self, code: int):
        self.poll()
        self.timer.stop()
        self.task = ""
        if code != 0 and not self.got_error and not self.stopping:
            self.fail("Обучение прервалось с ошибкой — подробности в журнале.")
        elif self.stopping and not self.got_error:
            self.status.setText("Остановлено. Нажмите «Продолжить обучение», чтобы продолжить с того же места.")
        self.stopping = False

    def poll(self):
        if self.reader:
            for e in self.reader.read():
                self.handle(e)

    def handle(self, e: dict, history: bool = False):
        kind = e.get("type")
        if kind == "start":
            self.max_epochs = e.get("max_epochs") or 0
            self.speed_ref = None
        elif kind == "device" and not history:
            self.status.setText(f"Обучение на: {e.get('name')}. Подготовка данных…")
        elif kind == "progress":
            self.progress(e, history)
        elif kind == "metrics" and "val_mel" in e and "epoch" in e:
            self.chart.add(e["epoch"] + 1, e["val_mel"])
        elif kind == "sample":
            text = self.phrases.get(e.get("text", ""), e.get("text", ""))
            item = QListWidgetItem(f"Эпоха {e['epoch']} · {text}")
            item.setData(Qt.UserRole, e["path"])
            item.setToolTip(e["path"])
            self.samples.insertItem(0, item)
        elif kind == "epoch" and self.max_epochs:
            self.bar.setValue(int(1000 * e["epoch"] / self.max_epochs))
        elif kind == "finished" and not history:
            self.bar.setValue(1000)
            self.status.setText("Обучение завершено. Модель — в папке training/checkpoints датасета.")
        elif kind == "error" and not history:
            self.got_error = True
            if e.get("kind") == "oom":
                _, batch = training.resolved(self.s, self.data, self.gpu)
                if batch > 1:
                    self.fail(f"Не хватило памяти видеокарты. Уменьшите размер батча в расширенных настройках "
                              f"(сейчас {batch}), например до {batch // 2}.")
                else:
                    self.fail("Не хватило памяти видеокарты даже с батчем 1. Закройте другие программы "
                              "или выберите устройство «Процессор» в расширенных настройках.")
            elif e.get("kind") != "interrupted":
                self.fail(f"Ошибка обучения: {e.get('message')}")

    def progress(self, e: dict, history: bool):
        epoch, batch, batches = e["epoch"], e["batch"], max(1, e["batches"])
        if not self.max_epochs:
            return
        done = (epoch - 1 + batch / batches) / self.max_epochs
        self.bar.setValue(int(1000 * done))
        if history:
            return
        now = e["t"]
        if self.speed_ref is None:
            self.speed_ref = (now, done)
            eta = ""
        else:
            t0, d0 = self.speed_ref
            eta = f" · осталось ≈ {fmt_duration((now - t0) / (done - d0) * (1 - done))}" if done > d0 else ""
        self.status.setText(f"Эпоха {epoch} из {self.max_epochs}{eta}")

    def play_sample(self, item: QListWidgetItem):
        path = item.data(Qt.UserRole)
        if path and Path(path).exists() and sys.platform == "win32":
            os.startfile(path)

    def can_close(self) -> bool:
        if not self.running():
            return True
        what = "обучение" if self.task == "train" else "установка"
        if QMessageBox.question(self, "Uyret", f"Идёт {what}. Остановить и закрыть программу?") != QMessageBox.Yes:
            return False
        if self.task == "train" and self.max_epochs:
            (training.run_dir(self.data) / "stop").write_text("stop", encoding="utf-8")
            self.stopping = True
            if self.proc.waitForFinished(120_000):
                return True
        self.proc.kill()
        self.proc.waitForFinished(5000)
        return True
