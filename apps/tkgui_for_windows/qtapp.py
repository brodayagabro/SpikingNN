"""Редактор нейромеханических сетей SpikingNN (PyQt6)."""
import json
import math
import sys
import tempfile
from pathlib import Path

from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W

if not __package__ and not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from apps.tkgui_for_windows.canvas import Canvas
from apps.tkgui_for_windows.inspector import Inspector, number
from apps.tkgui_for_windows.project import Project, write_json
from apps.tkgui_for_windows.theme import THEMES, apply_palette

TOOLS = [
    ("select", "Выбор", "Выберите объект или стрелку. Перетащите объект, чтобы переместить его."),
    ("neuron", "Нейрон", "Щёлкните в свободной точке карты, чтобы разместить нейрон."),
    ("source", "Источник", "Щёлкните на карте, чтобы разместить источник тока."),
    ("limb", "Конечность", "Щёлкните на карте, чтобы разместить стержень с двумя мышцами."),
    ("connect", "Связь", "Протяните стрелку от исходного объекта к целевому."),
]


def supports_gl():
    if W.QApplication.platformName() in ("offscreen", "minimal"):
        return False
    context = G.QOpenGLContext()
    if not context.create():
        return False
    surface = G.QOffscreenSurface()
    surface.setFormat(context.format())
    surface.create()
    available = surface.isValid() and context.makeCurrent(surface)
    context.doneCurrent()
    return available


class SpikingNNApp(W.QMainWindow):
    def __init__(self, use_gl, settings=None):
        super().__init__()
        self.resize(1240, 770)
        self.project = Project()
        self.path = None
        self.dirty = False
        self.settings = settings if settings is not None else C.QSettings("SpikingNN", "DesktopEditor")
        self.process = None
        self.run_dir = self.result_dir = None
        self.tabs = W.QStackedWidget()
        self.setCentralWidget(self.tabs)
        self.canvas = Canvas(self.project, use_gl)
        self.inspector = Inspector(self.canvas)
        splitter = W.QSplitter()
        splitter.addWidget(self.canvas)
        splitter.addWidget(self.inspector)
        splitter.setSizes([880, 300])
        splitter.setStretchFactor(0, 1)
        self.tabs.addWidget(splitter)
        self.use_gl = use_gl
        self.results = None
        self.progress_bar = W.QProgressBar()
        self.progress_bar.setAccessibleName("Прогресс расчёта")
        self.progress_bar.setFixedWidth(150)
        self.remaining = W.QLabel()
        for widget in (self.progress_bar, self.remaining):
            self.statusBar().addPermanentWidget(widget)
            widget.hide()
        self.build_logos()
        self.build_controls()
        self.progress_timer = C.QTimer(self)
        self.progress_timer.setInterval(250)
        self.progress_timer.timeout.connect(self.update_progress)
        self.canvas.changed.connect(self.modified)
        self.inspector.changed.connect(self.modified)
        self.canvas.message.connect(self.statusBar().showMessage)
        self.canvas.centerOn(0, 0)
        self.set_mode("neuron")
        self.update_title()

    def build_logos(self):
        logo_height = 20
        logos = W.QWidget()
        opacity = W.QGraphicsOpacityEffect(logos)
        opacity.setOpacity(0.78)
        logos.setGraphicsEffect(opacity)
        branding = W.QHBoxLayout(logos)
        branding.setContentsMargins(6, 0, 8, 0)
        branding.setSpacing(8)
        for filename, name in (("LabLogo.png", "NeuroTechLab"), ("eng_text.png", "МФТИ / MIPT")):
            pixmap = G.QPixmap(str(Path(__file__).with_name("assets") / filename))
            if pixmap.hasAlphaChannel():
                bounds = G.QRegion(pixmap.mask()).boundingRect()
                if not bounds.isEmpty():
                    pixmap = pixmap.copy(bounds)
            label = W.QLabel()
            label.setAccessibleName(name)
            label.setToolTip(name)
            ratio = self.devicePixelRatioF()
            scaled = pixmap.scaledToHeight(round(logo_height * ratio), C.Qt.TransformationMode.SmoothTransformation)
            scaled.setDevicePixelRatio(ratio)
            label.setPixmap(scaled)
            if filename == "LabLogo.png":
                # Keep the dark lettering legible on the dark status bar.
                image = scaled.toImage()
                for y in range(image.height()):
                    for x in range(image.width()):
                        color = image.pixelColor(x, y)
                        if color.alpha() and color.value() < 90 and color.saturation() < 80:
                            ink = G.QColor(THEMES["dark"]["text"])
                            ink.setAlpha(color.alpha())
                            image.setPixelColor(x, y, ink)
                self.lab_logo = label
                self.lab_pixmaps = {"light": scaled, "dark": G.QPixmap.fromImage(image)}
            branding.addWidget(label, alignment=C.Qt.AlignmentFlag.AlignVCenter)
        self.statusBar().addPermanentWidget(logos)

    def build_controls(self):
        bar = self.addToolBar("Панель управления")
        bar.setMovable(False)
        menu = W.QMenu("Файл", self)
        bar.addAction(menu.menuAction())
        bar.widgetForAction(menu.menuAction()).setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        for label, shortcut, func in (("Новая карта", "Ctrl+N", self.new),
                                      ("Открыть…", "Ctrl+O", self.open),
                                      ("Сохранить", "Ctrl+S", self.save),
                                      ("Сохранить как…", "Ctrl+Shift+S", self.save_as)):
            action = menu.addAction(label)
            action.setShortcut(shortcut)
            action.triggered.connect(func)
            self.addAction(action)
            if shortcut == "Ctrl+S":
                bar.addAction(action)
        bar.addSeparator()
        views = G.QActionGroup(self)
        for index, title in enumerate(("Карта сети", "Динамика")):
            action = bar.addAction(title)
            action.setCheckable(True)
            views.addAction(action)
            action.triggered.connect(lambda checked, index=index: self.tabs.setCurrentIndex(index))
        views.actions()[0].setChecked(True)
        self.results_action = views.actions()[1]
        self.results_action.setEnabled(False)
        self.tabs.currentChanged.connect(lambda index: views.actions()[index].setChecked(True))
        bar.addSeparator()
        group = G.QActionGroup(self)
        self.modes = {}
        for mode, title, hint in TOOLS:
            action = bar.addAction(title)
            action.setCheckable(True)
            action.setToolTip(hint)
            group.addAction(action)
            action.triggered.connect(lambda checked, mode=mode: self.set_mode(mode))
            self.modes[mode] = action
        self.delete_action = bar.addAction("Удалить")
        self.delete_action.triggered.connect(self.delete)
        self.delete_action.setShortcut("Delete")
        bar.addAction("Вся карта", self.canvas.fit)
        esc = G.QShortcut(G.QKeySequence("Esc"), self)
        esc.activated.connect(lambda: self.set_mode("select"))
        bar.addSeparator()
        options = W.QMenu("Параметры", self)
        bar.addAction(options.menuAction())
        bar.widgetForAction(options.menuAction()).setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        fields = W.QWidget()
        form = W.QFormLayout(fields)
        form_action = W.QWidgetAction(options)
        form_action.setDefaultWidget(fields)
        options.addAction(form_action)
        self.system_mode = W.QComboBox()
        for label, key in (("Авто по карте", "auto"), ("Только сеть", "onlynet"), ("MultiLimb", "fullsys")):
            self.system_mode.addItem(label, key)
        self.system_mode.setToolTip("MultiLimb рассчитывает все конечности и замыкает афферентную обратную связь.")
        self.system_mode.currentIndexChanged.connect(self.change_system)
        form.addRow("Режим", self.system_mode)
        self.dt = number(self.project.dt, .001, 1e6)
        self.duration = number(self.project.duration, .001, 1e9)
        for label, widget in (("Шаг, мс", self.dt), ("Длительность, мс", self.duration)):
            form.addRow(label, widget)
            widget.valueChanged.connect(self.timing)
        self.start_action = bar.addAction("▶  Рассчитать", self.start)
        self.start_action.setShortcut("F5")
        self.stop_action = bar.addAction("Остановить", self.stop)
        self.stop_action.setEnabled(False)
        self.theme_box = W.QComboBox()
        self.theme_box.setAccessibleName("Тема оформления")
        for text, key in (("Светлая", "light"), ("Тёмная", "dark")):
            self.theme_box.addItem(text, key)
        saved = self.settings.value("theme", "dark")
        self.theme_box.setCurrentIndex(self.theme_box.findData(saved if saved in THEMES else "dark"))
        form.addRow("Тема", self.theme_box)
        self.change_theme()
        self.theme_box.currentIndexChanged.connect(self.save_theme)

    def change_theme(self):
        theme = self.theme_box.currentData()
        colors = THEMES[theme]
        self.lab_logo.setPixmap(self.lab_pixmaps[theme])
        apply_palette(colors)
        self.canvas.colors = colors
        self.canvas.setBackgroundBrush(G.QColor(colors["canvas"]))
        self.canvas.scene().update()
        if self.results is not None:
            self.results.set_theme(colors)

    def save_theme(self):
        self.change_theme()
        self.settings.setValue("theme", self.theme_box.currentData())

    def set_mode(self, mode):
        self.tabs.setCurrentIndex(0)
        self.modes[mode].setChecked(True)
        self.canvas.set_mode(mode)
        self.statusBar().showMessage(next(t[2] for t in TOOLS if t[0] == mode))

    def timing(self):
        self.project.dt = self.dt.value()
        self.project.duration = self.duration.value()
        self.modified()

    def change_system(self):
        self.project.mode = self.system_mode.currentData()
        self.modified()

    def modified(self):
        self.dirty = True
        self.update_title()

    def update_title(self):
        name = self.path.name if self.path else "Новая карта"
        self.setWindowTitle(f"{'*' if self.dirty else ''}{name} — SpikingNN")

    def delete(self):
        if self.tabs.currentIndex() == 0 and self.canvas.scene().selectedItems():
            self.canvas.delete_selected()

    def confirm_changes(self):
        if not self.dirty:
            return True
        buttons = W.QMessageBox.StandardButton
        choice = W.QMessageBox.question(self, "Карта изменена", "Сохранить изменения карты?",
                                        buttons.Save | buttons.Discard | buttons.Cancel)
        return choice == buttons.Discard or (choice == buttons.Save and self.save())

    def reset_project(self, project, path):
        self.project, self.path = project, path
        self.system_mode.blockSignals(True)
        self.system_mode.setCurrentIndex(self.system_mode.findData(project.mode))
        self.system_mode.blockSignals(False)
        self.dt.blockSignals(True)
        self.duration.blockSignals(True)
        self.dt.setValue(project.dt)
        self.duration.setValue(project.duration)
        self.dt.blockSignals(False)
        self.duration.blockSignals(False)
        self.canvas.reload(project)
        if self.results is not None:
            self.results.close_archive()
        if self.result_dir:
            self.result_dir.cleanup()
            self.result_dir = None
        self.results_action.setEnabled(False)
        self.set_mode("select" if project.nodes else "neuron")
        self.dirty = False
        self.update_title()

    def new(self):
        if self.process is None and self.confirm_changes():
            self.reset_project(Project(), None)
        elif self.process is not None:
            self.statusBar().showMessage("Сначала завершите или остановите расчёт.")

    def open(self):
        if self.process is not None:
            self.statusBar().showMessage("Сначала завершите или остановите расчёт.")
            return
        path, _ = W.QFileDialog.getOpenFileName(self, "Открыть карту или конфигурацию", "", "JSON (*.json)")
        if not path or not self.confirm_changes():
            return
        try:
            path = Path(path)
            project = Project.load(path)
            if path.name.endswith(".layout.json"):
                path = path.with_name(path.name[:-len(".layout.json")] + ".json")
            # An imported JSON gets a new destination on its first save.
            paired = path.with_suffix(".layout.json").is_file()
            self.reset_project(project, path if paired else None)
            self.statusBar().showMessage(f"Открыт файл {path.name}")
        except Exception as exc:
            W.QMessageBox.warning(self, "Открытие карты", str(exc))

    def save_as(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Сохранить конфигурацию и карту",
                                                str(self.path or "network.json"), "JSON (*.json)")
        if path:
            target = Path(path)
            if target.suffix.lower() != ".json":
                target = target.with_suffix(".json")
            return self.write(target)
        return False

    def save(self):
        return self.write(self.path) if self.path else self.save_as()

    def write(self, path):
        try:
            self.project.save(path)
        except Exception as exc:
            W.QMessageBox.warning(self, "Сохранение карты", str(exc))
            return False
        self.path, self.dirty = path, False
        self.update_title()
        self.statusBar().showMessage(f"Сохранены {path.name} и {path.with_suffix('.layout.json').name}")
        return True

    def start(self):
        if self.process is not None:
            return
        try:
            config = self.project.config()
            self.run_dir = tempfile.TemporaryDirectory()
            work = Path(self.run_dir.name)
            write_json(work / "simulation.json", config)
        except Exception as exc:
            W.QMessageBox.warning(self, "Конфигурация", str(exc))
            return
        self.names = [[n["name"] for n in self.project.group(kind)] for kind in ("neuron", "source")]
        self.process = C.QProcess(self)
        self.cancelled = False
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.start_action.setEnabled(False)
        self.stop_action.setEnabled(True)
        self.progress_path = work / "result.progress"
        self.progress_bar.reset()
        self.progress_bar.setToolTip("")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.show()
        self.remaining.setText("Подготовка расчёта…")
        self.remaining.show()
        self.progress_timer.start()
        self.statusBar().showMessage("Расчёт динамики")
        args = [] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())]
        self.process.start(sys.executable, args + ["--run", str(work / "simulation.json"), str(work / "result.npz")])

    def update_progress(self):
        try:
            completed, total, elapsed = json.loads(self.progress_path.read_text(encoding="ascii"))
        except (OSError, json.JSONDecodeError):
            # The worker may still be starting or replacing the current reading.
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 * completed // total)
        self.progress_bar.setToolTip(f"Шаги: {completed} / {total}")
        if completed == total:
            self.remaining.setText("Подготовка результатов…")
        elif completed:
            seconds = math.ceil(elapsed * (total - completed) / completed)
            minutes, seconds = divmod(seconds, 60)
            hours, minutes = divmod(minutes, 60)
            eta = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"
            self.remaining.setText(f"Осталось ≈ {eta}")
        else:
            self.remaining.setText("Оценка времени…")

    def stop(self):
        if self.process is not None:
            self.cancelled = True
            self.process.kill()

    def process_error(self, error):
        if error == C.QProcess.ProcessError.FailedToStart:
            self.finished(-1, C.QProcess.ExitStatus.CrashExit)

    def finished(self, code, status):
        self.progress_timer.stop()
        self.progress_bar.hide()
        self.remaining.hide()
        process = self.process
        self.process = None
        self.start_action.setEnabled(True)
        self.stop_action.setEnabled(False)
        try:
            if self.cancelled:
                self.statusBar().showMessage("Расчёт остановлен.")
            elif code or status == C.QProcess.ExitStatus.CrashExit:
                details = bytes(process.readAllStandardError()).decode("utf-8", errors="replace")
                raise ValueError(details.strip() or process.errorString())
            else:
                if self.results is None:
                    import pyqtgraph as pg
                    from apps.tkgui_for_windows.results import ResultsView

                    pg.setConfigOptions(useOpenGL=self.use_gl, antialias=False)
                    self.results = ResultsView()
                    self.results.set_theme(self.canvas.colors)
                    self.tabs.addWidget(self.results)
                self.results.load(Path(self.run_dir.name) / "result.npz", *self.names)
                if self.result_dir:
                    self.result_dir.cleanup()
                self.result_dir, self.run_dir = self.run_dir, None
                self.results_action.setEnabled(True)
                self.tabs.setCurrentIndex(1)
                self.statusBar().showMessage("Расчёт завершён. Нажмите «Пуск» для просмотра динамики.")
        except Exception as exc:
            self.statusBar().showMessage("Расчёт завершился с ошибкой.")
            W.QMessageBox.warning(self, "Ошибка расчёта", str(exc))
        finally:
            process.deleteLater()
            if self.run_dir:
                self.run_dir.cleanup()
                self.run_dir = None

    def closeEvent(self, event):
        if not self.confirm_changes():
            event.ignore()
            return
        if self.process is not None:
            process = self.process
            self.stop()
            process.waitForFinished()
        if self.results is not None:
            self.results.close_archive()
        if self.result_dir:
            self.result_dir.cleanup()
        event.accept()


def configure_display(app):
    app.setStyle("Fusion")
    return supports_gl()


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--run":
        from apps.tkgui_for_windows.results import run_to_file

        run_to_file(sys.argv[2], sys.argv[3])
        return
    app = W.QApplication(sys.argv)
    window = SpikingNNApp(configure_display(app))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
