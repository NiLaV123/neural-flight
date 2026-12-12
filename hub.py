"""Neural Flight desktop application."""

import json
import sys
import threading
import time

from PySide6.QtCore import QPointF, QProcess, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import jobs
from flight_view import FlightView

STYLE = """
QWidget { background:#101923; color:#e4edf5; font-size:13px }
QLabel#brand { font-size:21px; font-weight:700 }
QLabel#section { color:#82dacb; font-weight:600; font-size:12px }
QLabel#muted { color:#a5b8c9 }
QPushButton, QComboBox, QLineEdit, QSpinBox, QPlainTextEdit {
 background:#1b2b3b; border:1px solid #314557; border-radius:6px; padding:7px; }
QPushButton:hover, QComboBox:hover {background:#294153}
QPushButton:pressed {background:#36536a}
QPushButton#primary { background:#67dfc4; color:#092827; font-weight:600; border:none; padding:10px }
QPushButton#primary:hover {background:#94efd9}
QPushButton:disabled, QComboBox:disabled, QLineEdit:disabled {color:#738596; background:#172330}
QTabWidget::pane, QScrollArea {border:0}
QTabBar::tab {padding:10px 19px; color:#a5b8c9; border-bottom:2px solid #253747}
QTabBar::tab:selected {color:#75e3cd; border-color:#75e3cd}
QSlider::groove:horizontal {height:4px; background:#304859}
QSlider::sub-page:horizontal {background:#65dec4}
QSlider::handle:horizontal {background:#a2f6e5; width:12px; margin:-4px 0; border-radius:6px}
"""


def combo(values=()):
    box = QComboBox()
    box.addItems(list(values))
    box.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(4)
    return box


def button(text, action, primary=False):
    b = QPushButton(text)
    b.clicked.connect(action)
    if primary:
        b.setObjectName("primary")
    return b


def label(text, style="muted"):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setWordWrap(True)
    return widget


def row(*items):
    layout = QHBoxLayout()
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def number(value, maximum):
    widget = QSpinBox()
    widget.setRange(1, maximum)
    widget.setValue(value)
    return widget


def item_index(box, value):
    # Qt compares opaque Python objects such as pathlib paths by identity.
    return next((i for i in range(box.count()) if box.itemData(i) == value), -1)


def replace_items(box, items, selected=None):
    if selected is None:
        selected = box.currentData()
    if (
        box.count() == len(items)
        and box.currentData() == selected
        and all((box.itemText(i), box.itemData(i)) == item for i, item in enumerate(items))
    ):
        return
    box.blockSignals(True)
    box.clear()
    for name, value in items:
        box.addItem(name, value)
    box.setCurrentIndex(max(0, item_index(box, selected)))
    box.blockSignals(False)


def recording(path):
    data = path.read_text(encoding="utf-8")
    if path.suffix == ".html":
        # Legacy Three.js exports embed the same object. Never execute their scripts.
        data = data.partition("const DATA = ")[2]
    result = json.JSONDecoder().raw_decode(data.lstrip())[0]
    if not result["birds"] or not all(b["frames"] and b["rings"] for b in result["birds"]):
        raise ValueError("This recording contains no frames.")
    return result


class Progress(QWidget):
    points = ()
    metrics = (
        ("rings", "Rings / episode"),
        ("ret", "Return"),
        ("ring_r", "Ring radius (m)"),
        ("len", "Episode steps"),
    )

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width() / 4, self.height()
        for i, (key, name) in enumerate(self.metrics):
            x = i * w
            p.setPen(QColor("#a5b8c9"))
            p.drawText(QPointF(x + 4, 17), name)
            values = [pt[key] for pt in self.points]
            if not values:
                continue
            lo, hi = min(values), max(values)
            p.setPen(QColor("#edf7ff"))
            p.drawText(QPointF(x + 4, 39), f"{values[-1]:,.2f}")
            p.setPen(QPen(QColor("#68e1c6"), 2))
            pts = [
                QPointF(
                    x + 5 + j * (w - 20) / max(1, len(values) - 1),
                    h - 7 - (v - lo) * (h - 55) / max(1e-8, hi - lo),
                )
                for j, v in enumerate(values)
            ]
            p.drawPolyline(QPolygonF(pts))
            p.drawEllipse(pts[-1], 2, 2)
        p.end()


class Window(QWidget):
    process = None
    replay = None
    playing = False
    closing = False

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Neural Flight")
        self.resize(1190, 780)
        self.setStyleSheet(STYLE)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 16, 22, 18)
        root.setSpacing(14)
        self.device = label("Checking device…", "section")
        self.status = label("Ready")
        root.addLayout(row(label("Neural Flight", "brand"), None, self.status, self.device))
        main = QHBoxLayout()
        main.setSpacing(22)
        root.addLayout(main, 1)
        self.tabs = QTabWidget()
        self.tabs.setFixedWidth(302)
        main.addWidget(self.tabs)
        self.fly_panel()
        self.train_panel()
        self.jobs_panel()
        right = QVBoxLayout()
        right.setSpacing(10)
        main.addLayout(right, 1)
        self.source = label("Flight", "section")
        self.camera = combo(["Chase", "Side", "Overview", "First person"])
        self.camera.setFixedWidth(132)
        self.camera.currentTextChanged.connect(self.camera_changed)
        self.details = QCheckBox("Joints")
        self.details.toggled.connect(self.camera_changed)
        self.view = FlightView()
        toolbar = row(self.source, self.details, self.camera, button("Reset view", self.view.reset_camera))
        toolbar.setStretch(0, 1)
        right.addLayout(toolbar)
        right.addWidget(self.view, 1)
        self.play = button("Pause", self.toggle)
        self.seek = QSlider(Qt.Horizontal)
        self.seek.valueChanged.connect(self.scrub)
        self.clock = QLabel()
        self.rate = combo(["0.25×", "0.5×", "1×", "2×", "4×"])
        self.rate.setCurrentIndex(2)
        self.bird = combo()
        self.bird.currentIndexChanged.connect(self.select_bird)
        self.transport = QWidget()
        controls = row(self.play, self.seek, self.clock, self.rate, self.bird)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setStretch(1, 1)
        self.transport.setLayout(controls)
        self.transport.hide()
        right.addWidget(self.transport)
        self.stats = label("")
        self.stats.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.progress = Progress()
        self.progress.setFixedHeight(100)
        header = row(label("Training progress", "section"), self.stats)
        header.setStretch(1, 1)
        right.addLayout(header)
        right.addWidget(self.progress)
        self.stop_view.setEnabled(False)
        self.refresh()
        self.tick = QTimer(self)
        self.tick.timeout.connect(self.advance)
        self.tick.start(16)
        self.poll = QTimer(self)
        self.poll.timeout.connect(self.refresh)
        self.poll.start(1000)
        threading.Thread(target=jobs.check_env, daemon=True).start()
        if self.checkpoint.count():
            self.watch()
        else:
            self.view.message = "Start training to see your first flight."
            self.tabs.setCurrentIndex(1)

    def panel(self, name):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        pane = QWidget()
        scroll.setWidget(pane)
        self.tabs.addTab(scroll, name)
        layout = QVBoxLayout(pane)
        layout.setContentsMargins(1, 16, 12, 4)
        layout.setSpacing(10)
        return layout

    def fly_panel(self):
        layout = self.panel("Fly")
        self.run = combo()
        self.run.currentIndexChanged.connect(self.change_run)
        self.checkpoint = combo()
        self.config = label("")
        layout.addWidget(label("Training run", "section"))
        layout.addWidget(self.run)
        layout.addWidget(self.config)
        layout.addWidget(self.checkpoint)
        self.watch_button = button("Watch flight", self.watch, True)
        self.resume_button = button("Continue training", self.resume)
        self.stop_view = button("Stop", self.stop_viewing)
        controls = row(self.watch_button, self.stop_view)
        controls.setStretch(0, 1)
        layout.addLayout(controls)
        layout.addWidget(self.resume_button)
        layout.addSpacing(10)
        layout.addWidget(label("Record a replay", "section"))
        self.count, self.seconds, self.seed = number(1, 64), number(30, 600), number(1, 2147483647)
        form = QFormLayout()
        form.addRow("Birds", self.count)
        form.addRow("Seconds", self.seconds)
        form.addRow("Seed", self.seed)
        layout.addLayout(form)
        self.record_button = button("Record selected checkpoint", self.record)
        layout.addWidget(self.record_button)
        layout.addSpacing(10)
        layout.addWidget(label("Saved replays", "section"))
        self.saved = combo()
        self.saved.setPlaceholderText("No recordings yet")
        layout.addWidget(self.saved)
        self.open_button = button("Play recording", self.open_saved)
        layout.addWidget(self.open_button)
        layout.addStretch()

    def train_panel(self):
        layout = self.panel("Train")
        self.resume_path = None
        self.origin = label("New policy", "section")
        layout.addWidget(self.origin)
        self.fresh = button("Start from scratch", self.clear_resume)
        self.fresh.hide()
        layout.addWidget(self.fresh)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Automatic name")
        self.species = combo(jobs.SPECIES)
        self.species.setCurrentText("hawk")
        self.network = combo(["Standard", "Compact", "Shallow"])
        self.network.setToolTip(
            "Compact has three smaller layers. Shallow has one layer and trains fastest. Both can change flight quality."
        )
        self.physics = combo(["wings-v2", "wings-v1", "massless"])
        self.physics.currentTextChanged.connect(self.physics_changed)
        self.budget, self.soaring = QCheckBox("Energy budget"), QCheckBox("Soaring")
        self.cost = QLineEdit("0")
        self.preset = combo(["Quick test", "Standard", "Long", "High throughput"])
        self.network.activated.connect(self.network_changed)
        self.iterations, self.envs = number(30, 1000000), number(1024, 1000000)
        self.preset.activated.connect(self.preset_changed)
        self.hardware = combo(["auto", "cpu", "mps", "cuda"])
        self.steps = number(32, 100000)
        self.lr, self.snapshots = QLineEdit(), QLineEdit()
        self.lr.setPlaceholderText("Automatic")
        self.snapshots.setPlaceholderText("0,10,50,100")
        self.compile_off = QCheckBox("Disable torch.compile")
        self.follow = QCheckBox("Watch while training")
        self.follow.setChecked(True)
        form = QFormLayout()
        form.setVerticalSpacing(7)
        for title, widget in [
            ("Run name", self.name),
            ("Species", self.species),
            ("Physics", self.physics),
            ("Network", self.network),
            ("", self.budget),
            ("", self.soaring),
            ("Energy cost", self.cost),
            ("Preset", self.preset),
            ("Iterations", self.iterations),
            ("Parallel birds", self.envs),
            ("Device", self.hardware),
            ("Rollout steps", self.steps),
            ("Learning rate", self.lr),
            ("Snapshots", self.snapshots),
        ]:
            form.addRow(title, widget)
        layout.addLayout(form)
        layout.addWidget(self.compile_off)
        layout.addWidget(self.follow)
        self.train_button = button("Start training", self.train, True)
        layout.insertWidget(1, self.train_button)
        layout.addStretch()

    def jobs_panel(self):
        layout = self.panel("Jobs")
        self.job_list = combo()
        self.job_list.currentIndexChanged.connect(self.output)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.stop_button = button("Stop selected job", self.stop_job)
        layout.addWidget(self.job_list)
        layout.addWidget(self.log, 1)
        layout.addWidget(self.stop_button)

    def output(self):
        index = self.job_list.currentData()
        job = jobs.JOBS[index] if index is not None else None
        self.stop_button.setEnabled(bool(job and job.status == "running"))
        text = "\n".join(job.lines.copy()) if job else "Training and recording output will appear here."
        if text != self.log.toPlainText():
            self.log.setPlainText(text)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def stop_job(self):
        jobs.JOBS[self.job_list.currentData()].stop()
        self.refresh()

    def change_run(self):
        path = self.run.currentData()
        if path:
            cfg = jobs.run_config(path)
            self.config.setText(f"{cfg['species'].title()}   ·   {cfg['physics']}")
        files = sorted(path.glob("*.pt"), key=jobs.ckpt_sort_key, reverse=True) if path else []
        replace_items(self.checkpoint, [(f.name, f) for f in files])
        for b in (self.watch_button, self.resume_button, self.record_button):
            b.setEnabled(bool(files))
        pts = jobs.parse_log(jobs.log_path(path)) if path else []
        self.progress.points = pts
        self.progress.update()
        name = path.name if path else "New run"
        self.stats.setText(
            f"{name}    /    Iteration {pts[-1]['it']}    /    {pts[-1]['sps']:,.0f} steps/s"
            if pts
            else f"{name}    /    Waiting for episode data"
        )

    def refresh(self):
        info = jobs.ENV_INFO
        if "device" in info:
            self.device.setText(
                info["device"].upper() + ("  ·  NVIDIA GPU unused" if "unused_gpu" in info else "")
            )
        elif "error" in info:
            self.device.setText(info["error"])
        replace_items(
            self.run,
            [
                (path.name if name != "checkpoints" else "Original · checkpoints", path)
                for name, path in jobs.run_dirs()
            ],
        )
        self.change_run()
        paths = sorted(
            [
                *jobs.REPLAY_DIR.glob("*.json"),
                *jobs.REPLAY_DIR.glob("*.html"),
                *jobs.RUNS_DIR.glob("*/replay_iter_*.html"),
            ],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        replace_items(self.saved, [(p.stem, p) for p in paths])
        self.saved.setToolTip(self.saved.currentText())
        self.open_button.setEnabled(bool(paths))
        replace_items(
            self.job_list,
            [(f"{job.status} · {job.title}", i) for i, job in reversed(list(enumerate(jobs.JOBS)))],
        )
        self.output()
        self.train_button.setEnabled(not any(j.kind == "train" and j.proc.poll() is None for j in jobs.JOBS))
        for job in jobs.JOBS:
            if job.status != "running" and not job.meta.get("reported"):
                job.meta["reported"] = True
                self.status.setText(f"{job.title} · {job.status}")
                if job.status == "failed":
                    self.tabs.setCurrentIndex(2)
                    self.job_list.setCurrentIndex(self.job_list.findData(jobs.JOBS.index(job)))
                if (
                    job.kind == "train"
                    and job.status in ("stopped", "failed")
                    and self.process
                    and not (jobs.ROOT / job.meta["run"] / "latest.pt").exists()
                    and self.process.arguments()[-1] == str(jobs.ROOT / job.meta["run"] / "latest.pt")
                ):
                    self.stop_viewing()
                if job.kind == "replay" and job.status == "done" and not self.closing:
                    path = jobs.REPLAY_DIR / job.meta["out"]
                    self.saved.setCurrentIndex(item_index(self.saved, path))
                    self.open_saved()
        if self.closing and all(j.proc.poll() is not None for j in jobs.JOBS):
            self.close()

    def camera_changed(self):
        self.view.mode = self.camera.currentText()
        self.view.detail = self.details.isChecked()
        self.view.update()

    def clear_resume(self):
        self.resume_path = None
        self.origin.setText("New policy")
        self.fresh.hide()
        self.name.clear()
        self.physics_changed()

    def resume(self):
        self.resume_path = self.checkpoint.currentData()
        self.origin.setText(f"Continue from {self.resume_path.relative_to(jobs.ROOT)}")
        self.fresh.show()
        cfg = jobs.run_config(self.resume_path.parent)
        self.species.setCurrentText(cfg["species"])
        self.physics.setCurrentText(cfg["physics"])
        self.network.setCurrentText(cfg["network"].title())
        self.network_changed()
        self.budget.setChecked(cfg["energy_budget"])
        self.soaring.setChecked(cfg["soaring"])
        self.cost.setText(str(cfg["energy_cost"]))
        self.name.clear()
        self.physics_changed()
        self.tabs.setCurrentIndex(1)

    def physics_changed(self):
        fresh = self.resume_path is None
        self.preset.model().item(3).setEnabled(fresh or self.network.currentText() == "Shallow")
        for widget in (self.physics, self.species, self.network):
            widget.setEnabled(fresh)
        for widget in (self.budget, self.soaring):
            widget.setEnabled(fresh and self.physics.currentIndex() == 0)
        self.cost.setEnabled(fresh and self.physics.currentIndex() != 2)

    def network_changed(self):
        if self.preset.currentIndex() == 3 and self.network.currentText() != "Shallow":
            self.preset.setCurrentIndex(1)

    def preset_changed(self, index):
        self.iterations.setValue([30, 300, 1500, 300][index])
        self.envs.setValue([1024, 8192, 8192, 8192][index])
        if index == 3 and self.resume_path is None:
            self.network.setCurrentText("Shallow")

    def train(self):
        try:
            job = jobs.start_training(
                {
                    "run": self.name.text(),
                    "resume": self.resume_path,
                    "species": self.species.currentText(),
                    "physics": self.physics.currentText(),
                    "network": self.network.currentText().lower(),
                    "energy_budget": self.budget.isChecked(),
                    "soaring": self.soaring.isChecked(),
                    "energy_cost": self.cost.text(),
                    "iters": self.iterations.value(),
                    "envs": self.envs.value(),
                    "device": self.hardware.currentText(),
                    "steps": self.steps.value(),
                    "lr": self.lr.text(),
                    "snapshots": self.snapshots.text(),
                    "no_compile": self.compile_off.isChecked(),
                }
            )
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.refresh()
        path = jobs.ROOT / job.meta["run"]
        self.run.setCurrentIndex(item_index(self.run, path))
        self.job_list.setCurrentIndex(0)
        self.tabs.setCurrentIndex(2)
        self.status.setText(job.title)
        if self.follow.isChecked():
            self.live(path / "latest.pt")

    def record(self):
        try:
            jobs.start_replay(
                {
                    "ckpt": self.checkpoint.currentData(),
                    "birds": self.count.value(),
                    "seconds": self.seconds.value(),
                    "seed": self.seed.value(),
                }
            )
        except (ValueError, OSError) as exc:
            self.status.setText(str(exc))
            return
        self.status.setText("Recording…  See Jobs for output")
        self.refresh()
        self.job_list.setCurrentIndex(0)

    def stop_viewing(self):
        self.stop_live()
        self.source.setText("Flight stopped")
        self.view.message = "Select a checkpoint and press Watch flight."
        self.view.update()

    def stop_live(self):
        self.stop_view.setEnabled(False)
        proc, self.process = self.process, None
        if proc:
            proc.kill()
            proc.waitForFinished(1500)
            proc.deleteLater()

    def watch(self):
        self.live(self.checkpoint.currentData())

    def live(self, path):
        self.stop_live()
        self.playing = False
        self.replay = None
        self.transport.hide()
        self.view.frame = None
        self.view.message = "Loading policy…"
        self.view.update()
        self.source.setText(f"LIVE    /    {path.parent.name}    /    {path.name}")
        self.stop_view.setEnabled(True)
        proc = self.process = QProcess(self)
        proc.setWorkingDirectory(str(jobs.ROOT))
        proc.readyReadStandardOutput.connect(lambda: self.read_live(proc))
        proc.finished.connect(lambda: self.live_ended(proc))
        proc.start(sys.executable, ["live.py", "--ckpt", str(path)])

    def live_ended(self, proc):
        if self.process is proc:
            self.stop_view.setEnabled(False)
            self.view.message = (
                bytes(proc.readAllStandardError()).decode(errors="replace")[-240:] or "Flight ended"
            )
            self.view.update()

    def read_live(self, proc):
        while self.process is proc and proc.canReadLine():
            msg = json.loads(bytes(proc.readLine()))
            kind = msg["t"]
            if kind == "meta":
                self.meta = msg["meta"]
            elif kind == "reset":
                self.frames = []
                self.ring, self.passed = msg["ring"], 0
                self.thermals, self.wind = msg["th"], msg["wind"]
            elif kind == "ring":
                self.ring = msg
                self.passed += 1
            elif kind == "th":
                self.thermals = msg["th"]
            elif kind == "f":
                self.frames.append(msg["f"])
                if len(self.frames) > 300:
                    del self.frames[:80]
                self.view.message = ""
                self.view.display(
                    self.meta,
                    self.frames,
                    len(self.frames) - 1,
                    self.ring,
                    self.passed,
                    self.thermals,
                    self.wind,
                )
            elif kind in ("wait", "end"):
                self.view.message = msg.get("text") or msg.get("why")
                self.view.update()

    def open_saved(self):
        path = self.saved.currentData()
        if not path:
            return
        try:
            data = recording(path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.status.setText(f"Cannot load replay · {exc}")
            return
        self.stop_live()
        self.replay = data
        self.source.setText(f"REPLAY    /    {path.stem}")
        self.transport.show()
        replace_items(self.bird, [(f"Bird {i + 1}", i) for i in range(len(data["birds"]))], 0)
        self.select_bird()

    def select_bird(self):
        self.track = self.replay["birds"][self.bird.currentIndex()]
        self.seek.blockSignals(True)
        self.seek.setRange(0, len(self.track["frames"]) - 1)
        self.seek.blockSignals(False)
        self.position = 0
        self.playing = False
        self.toggle()
        self.render_frame(0)

    def render_frame(self, index):
        track, m = self.track, self.replay["meta"]
        self.seek.blockSignals(True)
        self.seek.setValue(index)
        self.seek.blockSignals(False)
        self.clock.setText(f"{index * m['dt']:.1f} / {self.seek.maximum() * m['dt']:.1f} s")
        rings = track["rings"]
        passed = sum(r["t1"] is not None and r["t1"] <= index for r in rings)
        th = next((values for t, values in reversed(track.get("thermals", [])) if t <= index), None)
        self.view.message = (track.get("end") or "") if index == self.seek.maximum() else ""
        self.view.display(m, track["frames"], index, rings[passed], passed, th, track.get("wind", [0]))

    def scrub(self, index):
        self.position = index
        self.render_frame(index)

    def toggle(self):
        self.playing = not self.playing
        if self.playing and self.position >= self.seek.maximum():
            self.position = 0
        self.last_tick = time.monotonic()
        self.play.setText("Pause" if self.playing else "Play")

    def advance(self):
        if self.playing and not self.seek.isSliderDown():
            now = time.monotonic()
            self.position += (
                (now - self.last_tick) * float(self.rate.currentText()[:-1]) / self.replay["meta"]["dt"]
            )
            self.last_tick = now
            self.render_frame(min(int(self.position), self.seek.maximum()))
            if self.position >= self.seek.maximum():
                self.toggle()
        elif self.playing:
            self.last_tick = time.monotonic()

    def closeEvent(self, event):
        self.stop_live()
        if any(j.proc.poll() is None for j in jobs.JOBS):
            event.ignore()
            if not self.closing:
                self.closing = True
                self.status.setText("Stopping background jobs…")
                self.tabs.setEnabled(False)
                for job in jobs.JOBS:
                    job.stop()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("Neural Flight")
    window = Window()
    window.show()
    sys.exit(app.exec())
