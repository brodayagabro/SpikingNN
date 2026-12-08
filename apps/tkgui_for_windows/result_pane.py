"""Независимое окно графика или конечности с общим временем симуляции."""
import numpy as np
from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W
import pyqtgraph as pg

from .mechanics import LimbPreview, draw_limb

MOTION = "Положение конечности"
VOLTAGE = "Потенциал V, мВ"


class ResultPane(W.QFrame):
    def __init__(self, view):
        super().__init__()
        self.view = view
        self.series = []
        self.setFrameShape(W.QFrame.Shape.StyledPanel)
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        head = W.QHBoxLayout()
        layout.addLayout(head)
        self.variable = W.QComboBox()
        self.variable.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.variable.setMinimumContentsLength(6)
        self.variable.setAccessibleName("Переменная окна")
        head.addWidget(self.variable, 1)
        self.channels = W.QToolButton()
        self.channels.setText("Каналы")
        self.channels.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.channel_menu = W.QMenu(self.channels)
        self.channels.setMenu(self.channel_menu)
        head.addWidget(self.channels)
        self.video = W.QCheckBox("В видео")
        self.video.setChecked(True)
        head.addWidget(self.video)
        menu_button = W.QToolButton()
        menu_button.setText("Окно")
        menu_button.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = W.QMenu(menu_button)
        menu.addAction("Добавить справа", lambda: view.split(self, C.Qt.Orientation.Horizontal))
        menu.addAction("Добавить снизу", lambda: view.split(self, C.Qt.Orientation.Vertical))
        self.close_action = menu.addAction("Закрыть окно", lambda: view.remove_pane(self))
        menu_button.setMenu(menu)
        head.addWidget(menu_button)

        self.body = W.QStackedWidget()
        layout.addWidget(self.body, 1)
        charts = W.QWidget()
        plots = W.QVBoxLayout(charts)
        plots.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        self.legend = self.plot.addLegend(offset=(12, 12))
        self.plot.showGrid(x=True, y=True, alpha=.2)
        self.raster = pg.PlotWidget()
        self.raster.setXLink(self.plot)
        plots.addWidget(self.plot, 3)
        plots.addWidget(self.raster, 1)
        self.body.addWidget(charts)
        motion = W.QWidget()
        form = W.QVBoxLayout(motion)
        self.limb_box = W.QComboBox()
        self.limb_box.setAccessibleName("Конечность для просмотра")
        form.addWidget(self.limb_box)
        self.preview = LimbPreview()
        form.addWidget(self.preview, 1)
        self.readout = W.QLabel()
        form.addWidget(self.readout)
        self.body.addWidget(motion)
        self.cursors = []
        for chart in (self.plot, self.raster):
            line = pg.InfiniteLine(angle=90, movable=False)
            line.setZValue(10)
            chart.addItem(line, ignoreBounds=True)
            self.cursors.append(line)
        self.markers = pg.ScatterPlotItem(size=6, pen=None)
        self.markers.setZValue(11)
        self.plot.getViewBox().addItem(self.markers, ignoreBounds=True)
        self.channel_actions = []
        self.limb_box.currentIndexChanged.connect(self.select_limb)
        self.variable.currentTextChanged.connect(self.choose)
        self.set_theme()

    def populate(self, preferred=None):
        group = preferred or self.variable.currentText()
        selected = {a.text() for a in self.channel_actions if a.isChecked()}
        previous_limb = self.limb_box.currentText()
        self.variable.blockSignals(True)
        self.variable.clear()
        self.variable.addItems(list(self.view.groups))
        self.limb_box.blockSignals(True)
        self.limb_box.clear()
        self.limb_box.addItems(self.view.limb_names)
        if self.view.limb_names:
            self.variable.addItem(MOTION)
            self.limb_box.setCurrentText(previous_limb)
        self.limb_box.blockSignals(False)
        self.variable.setCurrentText(group)
        self.variable.blockSignals(False)
        self.choose(self.variable.currentText(), selected)

    def choose(self, group, selected=None):
        motion = group == MOTION
        self.body.setCurrentIndex(int(motion))
        self.channels.setVisible(not motion)
        self.channel_menu.clear()
        self.channel_actions = []
        entries = self.view.groups.get(group, [])
        if entries:
            self.channel_menu.addAction("Все каналы", self.select_all)
            self.channel_menu.addSeparator()
            for name, _, _ in entries:
                action = self.channel_menu.addAction(name)
                action.setCheckable(True)
                action.setChecked(bool(selected and name in selected))
                action.triggered.connect(self.draw)
                self.channel_actions.append(action)
            if not any(a.isChecked() for a in self.channel_actions):
                self.channel_actions[0].setChecked(True)
        self.draw()
        self.plot.enableAutoRange()
        if motion:
            self.select_limb(self.limb_box.currentIndex())

    def select_all(self):
        for action in self.channel_actions:
            action.setChecked(True)
        self.draw()

    def select_limb(self, index):
        if index < 0 or self.view.archive is None:
            return
        self.preview.mechanics = self.view.limb_configs[index]["mechanics"]
        self.angle, self.flex, self.ext = (self.view.archive[f"limb_{index}_{field}"]
                                          for field in ("angle_q", "force_flex", "force_ext"))
        self.show_frame(self.view.frame.value())

    def set_theme(self):
        colors = self.view.colors
        self.preview.colors = colors
        self.preview.update()
        self.legend.setLabelTextColor(colors["text"])
        for chart, line in zip((self.plot, self.raster), self.cursors):
            chart.setBackground(colors["canvas"])
            line.setPen(pg.mkPen(colors["text"], style=C.Qt.PenStyle.DashLine))
            for name in ("left", "bottom"):
                axis = chart.getAxis(name)
                axis.setPen(colors["muted"])
                axis.setTextPen(colors["text"])
            chart.setLabel("bottom", "Время", units="мс", color=colors["text"])
        self.raster.setLabel("left", "Спайки", color=colors["text"])
        self.draw()

    def draw(self):
        for chart in (self.plot, self.raster):
            chart.getPlotItem().clearPlots()
        self.series = []
        self.markers.clear()
        group = self.variable.currentText()
        voltage = group == VOLTAGE
        self.raster.setVisible(voltage)
        self.plot.getAxis("bottom").setStyle(showValues=not voltage)
        self.plot.getAxis("bottom").showLabel(not voltage)
        if self.view.archive is None or group not in self.view.groups:
            return
        self.plot.setLabel("left", group, color=self.view.colors["text"])
        times = self.view.times
        spikes = self.view.archive["spikes"] if voltage else None
        ticks, arrays = [], {}
        traces = self.view.colors["traces"]
        for action, (name, key, column) in zip(self.channel_actions, self.view.groups[group]):
            if not action.isChecked():
                continue
            if key not in arrays:
                arrays[key] = self.view.archive[key]
            values = arrays[key] if column is None else arrays[key][:, column]
            i = len(self.series)
            color = traces[i % len(traces)]
            self.series.append((values, color))
            pen = pg.mkPen(color, width=1)
            self.plot.plot(times, values, pen=pen, name=name, autoDownsample=True)
            if voltage:
                events = times[spikes[:, column] > 0]
                ticks.append((i, name))
                if len(events):
                    self.raster.plot(np.repeat(events, 2), np.tile([i-.35, i+.35], len(events)),
                                     connect="pairs", pen=pen)
        if voltage:
            self.raster.getAxis("left").setTicks([ticks])
            self.raster.setYRange(-.5, max(.5, len(ticks)-.5), padding=0)
        self.show_frame(self.view.frame.value())

    def show_frame(self, index):
        if self.view.archive is None:
            return
        t = self.view.times[index]
        if self.variable.currentText() == MOTION:
            if self.preview.mechanics is not None:
                self.preview.angle = self.angle[index]
                self.preview.update()
                self.readout.setText(f"q = {self.angle[index]:.4g} рад    "
                                     f"Fflex = {self.flex[index]:.3g} Н    Fext = {self.ext[index]:.3g} Н")
        else:
            for cursor in self.cursors:
                cursor.setValue(t)
            self.markers.setData(x=[t]*len(self.series), y=[v[index] for v, _ in self.series],
                                 brush=[pg.mkBrush(color) for _, color in self.series])

    def paint_video(self, painter, rect):
        """Draw axes and curves from the scene, including on OpenGL viewports."""
        motion = self.variable.currentText() == MOTION
        title = self.limb_box.currentText() if motion else self.variable.currentText()
        painter.setPen(G.QColor(self.view.colors["text"]))
        painter.drawText(rect.adjusted(6, 0, -6, 0), C.Qt.AlignmentFlag.AlignTop, title)
        rect = rect.adjusted(0, 22, 0, -2)
        if motion:
            draw_limb(painter, rect.adjusted(4, 0, -4, -26), self.preview.mechanics,
                      self.preview.angle, self.view.colors)
            painter.setPen(G.QColor(self.view.colors["text"]))
            painter.drawText(rect, C.Qt.AlignmentFlag.AlignBottom | C.Qt.AlignmentFlag.AlignHCenter,
                             self.readout.text())
        else:
            charts = [self.plot, self.raster] if self.variable.currentText() == VOLTAGE else [self.plot]
            height = sum(chart.height() for chart in charts)
            y = rect.top()
            for chart in charts:
                h = rect.height() * chart.height() / max(height, 1)
                chart.render(painter, C.QRectF(rect.x(), y, rect.width(), h),
                             chart.viewport().rect(), C.Qt.AspectRatioMode.IgnoreAspectRatio)
                y += h
