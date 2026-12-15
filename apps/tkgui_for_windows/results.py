"""Динамика переменных, выбор каналов и экспорт исходных отсчётов."""
import csv
import json
import os
import tempfile
from time import monotonic
from pathlib import Path
import shutil

import numpy as np
from PyQt6 import QtCore as C, QtWidgets as W

from .project import AFFERENTS
from .theme import THEMES
from .video import VideoExport

LIMB_FIELDS = {
    "angle_q": "Угол, рад", "angular_velocity_w": "Угловая скорость, рад/с",
    "torque": "Момент, Н·м", "force_flex": "Сила сгибателя, Н", "force_ext": "Сила разгибателя, Н",
    "Cn_flex": "Cn сгибателя", "Cn_ext": "Cn разгибателя",
    "x_flex": "Активация сгибателя", "x_ext": "Активация разгибателя",
}


def run_to_file(config_path, output_path):
    from SpikingNN import create_simulation, run_simulation, get_results

    simulation = create_simulation(config_path)
    progress_path = Path(output_path).with_suffix(".progress")

    def report(completed, total, elapsed):
        progress_path.write_text(json.dumps([completed, total, elapsed]), encoding="ascii")

    data = get_results(run_simulation(simulation, on_progress=report))
    histories = data.pop("limbs", {})
    data["limb_names"] = np.asarray(list(histories), dtype=str)
    data["limb_configs"] = json.dumps(simulation.config.get("limbs", []), ensure_ascii=False)
    for i, history in enumerate(histories.values()):
        for field, values in history.items():
            data[f"limb_{i}_{field}"] = values
    np.savez(output_path, **data)


class ResultsView(W.QWidget):
    def __init__(self):
        super().__init__()
        self.archive = None
        self.groups = {}
        self.colors = THEMES["dark"]
        self.panes = []
        self.video_dialog = None
        layout = W.QVBoxLayout(self)
        self.root = W.QSplitter(C.Qt.Orientation.Horizontal)
        self.root.setChildrenCollapsible(False)
        layout.addWidget(self.root, 1)
        controls = W.QHBoxLayout()
        layout.addLayout(controls)
        self.play = W.QPushButton("▶ Пуск")
        self.play.clicked.connect(self.toggle_playback)
        controls.addWidget(self.play)
        self.frame = W.QSlider(C.Qt.Orientation.Horizontal)
        self.frame.setAccessibleName("Время симуляции")
        self.frame.sliderPressed.connect(self.pause)
        self.frame.valueChanged.connect(self.seek)
        controls.addWidget(self.frame, 1)
        self.clock_label = W.QLabel()
        controls.addWidget(self.clock_label)
        self.speed = W.QComboBox()
        self.speed.setAccessibleName("Скорость воспроизведения")
        for value in (.01, .05, .1, .25, .5, 1., 2., 4.):
            self.speed.addItem(f"{value:g}×", value)
        self.speed.setCurrentIndex(self.speed.findData(1.))
        self.speed.currentIndexChanged.connect(self.reset_clock)
        controls.addWidget(self.speed)
        video = W.QPushButton("Видео MP4…")
        video.clicked.connect(self.export_video)
        controls.addWidget(video)
        data = W.QPushButton("Экспорт данных…")
        data.clicked.connect(self.export)
        controls.addWidget(data)
        self.timer = C.QTimer(self)
        self.timer.setTimerType(C.Qt.TimerType.PreciseTimer)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.advance)

    def set_theme(self, colors):
        self.colors = colors
        for pane in self.panes:
            pane.set_theme()

    def close_archive(self):
        self.pause()
        if self.video_dialog is not None:
            self.video_dialog.reject()
        if self.archive is not None:
            self.archive.close()
            self.archive = None
            self.groups = {}
            for pane in self.panes:
                pane.draw()
                pane.preview.mechanics = None
                pane.angle = pane.flex = pane.ext = None

    def split(self, pane, orientation, group=None):
        from .result_pane import ResultPane

        parent = pane.parentWidget()
        index = parent.indexOf(pane)
        sizes = parent.sizes()
        new_pane = ResultPane(self)
        if parent.count() == 1:
            parent.setOrientation(orientation)
        if parent.orientation() == orientation:
            parent.insertWidget(index + 1, new_pane)
            share = max(1, sizes[index] // 2)
            sizes[index:index+1] = [share, share]
        else:
            nested = W.QSplitter(orientation)
            nested.setChildrenCollapsible(False)
            parent.replaceWidget(index, nested)
            nested.addWidget(pane)
            nested.addWidget(new_pane)
            nested.setSizes([1, 1])
            pane.show()
        parent.setSizes(sizes)
        self.panes.append(new_pane)
        new_pane.populate(group or pane.variable.currentText())
        for item in self.panes:
            item.close_action.setEnabled(True)
        return new_pane

    def remove_pane(self, pane):
        if len(self.panes) == 1:
            return
        parent = pane.parentWidget()
        self.panes.remove(pane)
        pane.setParent(None)
        pane.deleteLater()
        if parent is not self.root and parent.count() == 1:
            grandparent = parent.parentWidget()
            child = parent.widget(0)
            child.setParent(None)
            grandparent.replaceWidget(grandparent.indexOf(parent), child)
            child.show()
            parent.deleteLater()
        if len(self.panes) == 1:
            self.panes[0].close_action.setEnabled(False)

    def load(self, path, neurons, sources):
        from .result_pane import ResultPane, MOTION

        self.close_archive()
        self.path = path
        self.archive = np.load(path, allow_pickle=False)
        self.groups = {}
        def add(group, label, key, column=None):
            self.groups.setdefault(group, []).append((label, key, column))
        for group, key in (("Потенциал V, мВ", "V"), ("Восстановление U", "U"), ("Спайки", "spikes")):
            for i, name in enumerate(neurons):
                add(group, name, key, i)
        for k, (pre, post) in enumerate(self.archive["synapses"]):
            add("Синаптический ток", f"{neurons[pre]} → {neurons[post]}", "I_syn", k)
        for i, name in enumerate(sources):
            add("Ток источника, нА", name, "Iapp", i)
        limbs = self.archive["limb_names"]
        self.limb_configs = json.loads(self.archive["limb_configs"].item())
        if not self.limb_configs:
            for i, name in enumerate(neurons):
                add("Выход сети", name, "V_out", i)
        for i, cfg in enumerate(self.limb_configs):
            for j, muscle in enumerate(("Сгибатель", "Разгибатель")):
                add("Моторный выход", f"{cfg['name']} · {muscle}", "V_out", i * 2 + j)
        for i, name in enumerate(limbs):
            for field, label in LIMB_FIELDS.items():
                add(label, str(name), f"limb_{i}_{field}")
            for j, channel in enumerate(AFFERENTS):
                add("Афференты", f"{name} · {channel}", f"limb_{i}_afferents", j)
        self.times = self.archive["time"]
        self.limb_names = limbs.tolist()
        self.frame.blockSignals(True)
        self.frame.setRange(0, len(self.times)-1)
        self.frame.setValue(0)
        self.frame.blockSignals(False)
        if self.panes:
            for pane in self.panes:
                pane.populate()
        else:
            first = ResultPane(self)
            self.root.addWidget(first)
            self.panes.append(first)
            first.populate()
            first.close_action.setEnabled(False)
            if self.limb_names:
                self.split(first, C.Qt.Orientation.Horizontal, MOTION)
                self.root.setSizes([700, 360])
        self.show_frame(0)

    def index_at(self, ms):
        return max(0, min(len(self.times)-1, int(np.searchsorted(self.times, ms, side="right"))-1))

    def show_frame(self, index):
        if self.archive is None:
            return
        self.clock_label.setText(f"{self.times[index]:.5g} / {self.times[-1]:.5g} мс")
        for pane in self.panes:
            pane.show_frame(index)

    def seek(self, index):
        if self.timer.isActive():
            self.reset_clock()
        self.show_frame(index)

    def reset_clock(self):
        if self.archive is not None:
            self.start_ms = self.times[self.frame.value()]
            self.started_at = monotonic()

    def toggle_playback(self):
        if self.timer.isActive():
            self.pause()
        elif self.archive is not None and self.frame.maximum() > 0:
            if self.frame.value() == self.frame.maximum():
                self.frame.setValue(0)
            self.reset_clock()
            self.timer.start()
            self.play.setText("Ⅱ Пауза")

    def pause(self):
        self.timer.stop()
        self.play.setText("▶ Пуск")

    def advance(self):
        ms = self.start_ms + (monotonic() - self.started_at) * 1000 * self.speed.currentData()
        index = self.index_at(ms)
        # Keep the wall-clock origin between timer ticks, even when frames are skipped.
        self.frame.blockSignals(True)
        self.frame.setValue(index)
        self.frame.blockSignals(False)
        self.show_frame(index)
        if index == self.frame.maximum():
            self.pause()

    def hideEvent(self, event):
        self.pause()
        super().hideEvent(event)

    def export_video(self):
        if self.archive is None:
            return
        selected = [pane for pane in self.panes if pane.video.isChecked()]
        if not selected:
            W.QMessageBox.information(self, "Экспорт видео", "Отметьте «В видео» хотя бы в одном окне.")
            return
        self.pause()
        path, _ = W.QFileDialog.getSaveFileName(self, "Экспорт выбранных окон", "simulation.mp4", "MP4 (*.mp4)")
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        try:
            self.write_video(path, selected)
        except (OSError, ValueError, RuntimeError) as exc:
            W.QMessageBox.warning(self, "Экспорт видео", str(exc))

    def write_video(self, path, selected):
        self.pause()
        archive, index = self.archive, self.frame.value()
        with tempfile.TemporaryDirectory(dir=Path(path).parent) as work:
            output = Path(work) / "clip.mp4"
            dialog = VideoExport(self, selected, output)
            self.video_dialog = dialog
            try:
                if dialog.encode():
                    os.replace(output, path)
                    return True
                return False
            finally:
                self.video_dialog = None
                dialog.deleteLater()
                if self.archive is archive:
                    self.frame.setValue(index)

    def export(self):
        if self.archive is None:
            return
        path, file_filter = W.QFileDialog.getSaveFileName(self, "Экспорт результата", "result",
                                                         "NumPy (*.npz);;CSV (*.csv)")
        if not path:
            return
        suffix = ".npz" if "npz" in file_filter else ".csv"
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            if suffix == ".npz":
                shutil.copyfile(self.path, path)
            else:
                columns = [self.archive["time"]]
                names = ["time_ms"]
                arrays = {}
                for group, channels in self.groups.items():
                    for label, key, column in channels:
                        if key not in arrays:
                            arrays[key] = self.archive[key]
                        values = arrays[key]
                        columns.append(values if column is None else values[:, column])
                        names.append(f"{group} / {label}")
                with open(path, "w", encoding="utf-8-sig", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow(names)
                    writer.writerows(zip(*columns))
        except (ValueError, OSError) as exc:
            W.QMessageBox.warning(self, "Экспорт", str(exc))
