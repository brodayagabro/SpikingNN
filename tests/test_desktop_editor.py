"""Проверка направления стрелок, сохранения карты и передачи токов в ядро."""
from pathlib import Path

import numpy as np
import pytest

from SpikingNN import Simulation, create_simulation, get_results, run_simulation
from SpikingNN.signals import generate_signal


@pytest.fixture
def editor():
    from apps.tkgui_for_windows import project
    return project


def test_map_roundtrip_and_kernel(tmp_path, editor):
    project = editor.Project()
    n0 = project.add("neuron", -42, 17)["id"]
    n1 = project.add("neuron", 140, 21)["id"]
    src = project.add("source", -100, 50)
    first = project.add("limb", 30, 95)["id"]
    second = project.add("limb", 200, 30)
    second["mechanics"]["tendon_a2"] = .012
    second["extensor"]["N"] = 7
    project.duration = 2.
    project.connect(n0, n1).update(weight=-2., mask=-1, tau=13.)
    project.connect(n1, n0).update(weight=4., mask=0)
    project.connect(src["id"], n0)["weight"] = .5
    project.connect(src["id"], n1)["weight"] = 0.
    project.connect(n0, first, 0)
    project.connect(n1, second["id"], 1)["weight"] = .75
    project.connect(second["id"], n0, 4)["weight"] = -.3
    path = tmp_path / "система.json"
    project.save(path)
    config = editor.read_json(path)
    net = config["network"]
    assert net["weights"] == [[0, 0], [-2, 0]]
    assert net["tau_syn"][1][0] == 13
    assert net["P"][3] == [0, .75]
    assert net["Q_aff"][0][10] == -.3
    assert net["Q_app"] == [[.5], [0]]
    loaded = editor.Project.load(path.with_suffix(".layout.json"))
    assert loaded.nodes == project.nodes
    assert loaded.connect(n1, n0)["weight"] == 4.
    assert loaded.connect(src["id"], n1)["weight"] == 0.
    assert loaded.config()["network"]["weights"] == net["weights"]
    sim = create_simulation(path)
    assert sim.limbs[1].Limb.a2 == .012 and sim.limbs[1].Extensor.N == 7
    data = get_results(run_simulation(sim))
    assert data["I_syn"].shape == (20, 1)
    assert data["synapses"].tolist() == [[0, 1]]
    assert set(data["limbs"]) == {second["name"], project.nodes[first]["name"]}
    history = data["limbs"][second["name"]]
    assert history["afferents"].shape == (20, 6)
    assert {"x_flex", "Cn_ext", "force_flex", "torque"} <= history.keys()
    loaded.remove(loaded.nodes[n1])
    assert all(n1 not in (e["source"], e["target"]) for e in loaded.edges)
    loaded.config()


def test_sources_sum_with_seeded_noise_and_core_override(editor):
    project = editor.Project()
    project.duration = 6.
    neuron = project.add("neuron", 0, 0)["id"]
    for i, wave in enumerate(("constant", "sine", "square")):
        node = project.add("source", 1, i)
        node["signal"].update(type=wave, frequency=200, phase=.1)
        project.connect(node["id"], neuron)["weight"] = i + 1
    node.update(noise_enabled=True, noise=dict(mean=.2, std=.3, seed=4))
    config = project.config()
    data = get_results(run_simulation(Simulation(config)))
    signals = config["simulation"]["input_currents"]
    waves = np.column_stack([generate_signal(s, 6., .1) for s in signals])
    waves[:, -1] += np.random.default_rng(4).normal(.2, .3, len(waves))
    np.testing.assert_allclose(data["Iapp"], waves)
    reference = Simulation(config).network
    for v, current in zip(data["V"], waves):
        np.testing.assert_allclose(v, reference.V_prev)
        reference.step(dt=.1, Iapp=current, Iaff=np.zeros(0))
    assert not get_results(run_simulation(Simulation(config), {}))["Iapp"].any()


def test_legacy_time_constants(editor):
    path = Path(editor.__file__).with_name("CPG_4_neurons_example.json")
    config = editor.Project.load(path).config()
    assert config["network"]["tau_syn"][0][1] == 15.
    assert config["network"]["weights"][0][1] == -1.5


def test_repository_two_limb_json_matches_editor(editor):
    path = Path(__file__).resolve().parents[1] / "examples" / "2Limb_config.json"
    original = editor.read_json(path)
    original["simulation"].update(duration=6., record_traces=True)
    p = editor.Project.from_config(original)
    expected = get_results(run_simulation(Simulation(original)))
    np.testing.assert_array_equal(expected["Iapp"], np.tile([8., 10.], (60, 1)))
    actual = get_results(run_simulation(Simulation(p.config())))
    for key in ("V", "U", "V_out", "Iapp", "I_syn"):
        np.testing.assert_allclose(actual[key], expected[key])
    for limb, history in expected["limbs"].items():
        for field, values in history.items():
            np.testing.assert_allclose(actual["limbs"][limb][field], values)


def test_import_muscle_multipliers_and_receptors(editor, monkeypatch, tmp_path):
    pytest.importorskip("PyQt6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtWidgets as W
    from apps.tkgui_for_windows.canvas import Canvas
    from apps.tkgui_for_windows.inspector import Inspector

    app = W.QApplication.instance() or W.QApplication([])
    project = editor.Project()
    project.add("neuron", 0, 0)
    project.add("limb", 200, 0)
    project.add("limb", 500, 0)
    config = project.config()
    first, second = config["limbs"]
    first["flexor"]["N"] = 28.323952993435363
    first["extensor"]["N"] = 18.75
    first["afferents"] = {"flexor": {"L_th": .05}, "extensor": {"F_th": 2.3}}
    second["afferents"] = {"flexor": {"k_v": .12}}
    imported = editor.Project.from_config(config)
    canvas = Canvas(imported, False)
    inspector = Inspector(canvas)
    canvas.reload(imported)
    canvas.select(canvas.nodes[imported.group("limb")[0]["id"]])
    assert imported.config()["limbs"] == config["limbs"]
    fields = [label.buddy() for label in inspector.widget().findChildren(W.QLabel)
              if label.text() == "Множитель силы N"]
    assert len(fields) == 2
    fields[1].setValue(12.375)
    path = tmp_path / "edited.json"
    imported.save(path)
    first["extensor"]["N"] = 12.375
    assert editor.Project.load(path).config()["limbs"] == config["limbs"]
    canvas.scene().clearSelection()
    inspector.close()
    canvas.close()


@pytest.mark.parametrize("count", [1, 2, 4])
def test_multilimb_mode_and_network_only(tmp_path, editor, count):
    p = editor.Project()
    neuron = p.add("neuron", 0, 0)["id"]
    p.mode = "fullsys"
    p.duration = 1.
    for i in range(count):
        limb = p.add("limb", 250*i, 200)
        limb["mechanics"]["q0"] = 1.1 + .1*i
        p.connect(neuron, limb["id"], 1)
        p.connect(limb["id"], neuron, 5)["weight"] = .1
    config = p.config()
    # A caller of the JSON API can let it infer sizes from the limb list.
    del config["network"]["output_size"], config["network"]["afferent_size"]
    sim = Simulation(config)
    assert sim.network.output_size == 2*count and sim.network.afferent_size == 6*count
    histories = get_results(run_simulation(sim))["limbs"]
    for node in p.group("limb"):
        assert histories[node["name"]]["angle_q"][0] == node["mechanics"]["q0"]
        assert histories[node["name"]]["afferents"].shape == (10, 6)
    p.mode = "onlynet"
    path = tmp_path / "network.json"
    p.save(path)
    assert "limbs" not in get_results(run_simulation(create_simulation(path)))
    loaded = editor.Project.load(path)
    assert loaded.mode == "onlynet" and len(loaded.group("limb")) == count
    loaded.mode = "fullsys"
    assert len(Simulation(loaded.config()).limbs) == count


def test_source_duty_and_neuron_font(editor, monkeypatch, tmp_path):
    pytest.importorskip("PyQt6")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtWidgets as W
    from apps.tkgui_for_windows.canvas import Canvas
    from apps.tkgui_for_windows.inspector import Inspector

    app = W.QApplication.instance() or W.QApplication([])
    project = editor.Project()
    project.duration = 20.
    project.dt = 1.
    neuron = project.add("neuron", 0, 0)
    source = project.add("source", -200, 0)
    source["signal"]["frequency"] = 100.
    project.connect(source["id"], neuron["id"])
    canvas = Canvas(project, False)
    inspector = Inspector(canvas)
    canvas.reload(project)
    canvas.select(canvas.nodes[source["id"]])
    wave = inspector.widget().findChild(W.QComboBox)
    duty = next(b for b in inspector.widget().findChildren(W.QDoubleSpinBox) if b.suffix() == " %")
    assert duty.isHidden()
    wave.setCurrentIndex(wave.findData("square"))
    assert not duty.isHidden() and duty.value() == 50
    duty.setValue(20)
    wave.setCurrentIndex(wave.findData("sine"))
    assert duty.isHidden() and "duty" not in project.config()["simulation"]["input_currents"][0]
    wave.setCurrentIndex(wave.findData("square"))
    before_style = project.config()
    canvas.select(canvas.nodes[neuron["id"]])
    family = next(b for b in inspector.widget().findChildren(W.QComboBox) if b.itemText(0) == "По умолчанию")
    family.setCurrentIndex(1)
    for check in inspector.widget().findChildren(W.QCheckBox):
        check.click()
    path = tmp_path / "network.json"
    project.save(path)
    assert editor.read_json(path) == before_style
    restored = editor.Project.load(path)
    assert restored.nodes[neuron["id"]]["font_family"] == family.currentText()
    assert restored.nodes[neuron["id"]]["bold"] and restored.nodes[neuron["id"]]["italic"]
    assert restored.nodes[source["id"]]["signal"]["duty"] == .2
    data = get_results(run_simulation(create_simulation(path)))
    np.testing.assert_array_equal(data["Iapp"][:, 0], np.tile([8., 8.] + [-8.] * 8, 2))
    canvas.scene().clearSelection()
    inspector.close()
    canvas.close()


def test_neuron_color_on_map(editor, monkeypatch, tmp_path):
    pytest.importorskip("PyQt6")
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W
    from apps.tkgui_for_windows.qtapp import SpikingNNApp

    app = W.QApplication.instance() or W.QApplication([])
    settings = C.QSettings(str(tmp_path / "theme.ini"), C.QSettings.Format.IniFormat)
    window = SpikingNNApp(False, settings)
    project = editor.Project()
    node = project.add("neuron", 0, 0)
    other = project.add("neuron", 120, 0)
    path = tmp_path / "colors.json"
    project.save(path)
    kernel_json = path.read_bytes()
    window.reset_project(editor.Project.load(path), path)
    item = window.canvas.nodes[node["id"]]
    window.canvas.select(item)
    buttons = {b.text(): b for b in window.inspector.widget().findChildren(W.QPushButton)}
    choose, reset = buttons["Выбрать…"], buttons["По теме"]
    assert not reset.isEnabled()
    monkeypatch.setattr(W.QColorDialog, "getColor", lambda *args: G.QColor())
    choose.click()
    assert not window.dirty
    monkeypatch.setattr(W.QColorDialog, "getColor", lambda *args: G.QColor("#da5617"))
    choose.click()
    assert window.dirty and reset.isEnabled()
    assert window.project.nodes[other["id"]]["color"] is None

    for theme in ("light", "dark"):
        window.theme_box.setCurrentIndex(window.theme_box.findData(theme))
        for selected in (True, False):
            item.setSelected(selected)
            image = G.QImage(84, 84, G.QImage.Format.Format_RGB32)
            painter = G.QPainter(image)
            painter.translate(42, 42)
            item.paint(painter, None, None)
            painter.end()
            assert image.pixelColor(42, 20).name() == "#da5617"
    assert window.save()
    assert path.read_bytes() == kernel_json
    loaded = editor.Project.load(path.with_suffix(".layout.json"))
    assert loaded.nodes[node["id"]]["color"] == "#da5617"
    window.reset_project(loaded, path)
    window.canvas.select(window.canvas.nodes[node["id"]])
    reset = next(b for b in window.inspector.widget().findChildren(W.QPushButton) if b.text() == "По теме")
    reset.click()
    assert window.save() and editor.Project.load(path).nodes[node["id"]]["color"] is None
    window.close()


def test_gui_draw_select_run_and_logos(editor, monkeypatch, tmp_path):
    pytest.importorskip("PyQt6")
    pytest.importorskip("pyqtgraph")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtCore as C, QtWidgets as W
    from PyQt6.QtTest import QTest
    from apps.tkgui_for_windows.qtapp import SpikingNNApp

    app = W.QApplication.instance() or W.QApplication([])
    settings = C.QSettings(str(tmp_path / "theme.ini"), C.QSettings.Format.IniFormat)
    window = SpikingNNApp(use_gl=False, settings=settings)
    window.show()
    app.processEvents()
    logos = [label for label in window.findChildren(W.QLabel) if label.accessibleName() in ("NeuroTechLab", "МФТИ / MIPT")]
    assert len(logos) == 2 and all(not label.pixmap().isNull() for label in logos)
    assert all(window.statusBar().isAncestorOf(label) for label in logos)
    bar, = window.findChildren(W.QToolBar)
    assert bar.actions()[0].menu().title() == "Файл"
    assert window.results_action in bar.actions() and not window.results_action.isEnabled()
    options = next(a.menu() for a in bar.actions() if a.text() == "Параметры")
    options.popup(window.mapToGlobal(C.QPoint(20, 20)))
    app.processEvents()
    assert all(field.isVisible() for field in (window.dt, window.duration, window.system_mode, window.theme_box))
    options.hide()
    canvas = window.canvas
    left, right = C.QPoint(140, 170), C.QPoint(480, 170)
    button = C.Qt.MouseButton.LeftButton
    for pos in (left, right):
        QTest.mouseClick(canvas.viewport(), button, pos=pos)
    assert len(window.project.nodes) == 2
    node_item = next(iter(canvas.nodes.values()))
    assert node_item.shape().contains(C.QPointF(0, 0))
    assert not node_item.shape().contains(C.QPointF(35, 35))
    window.set_mode("connect")
    QTest.mousePress(canvas.viewport(), button, pos=left)
    QTest.mouseMove(canvas.viewport(), right)
    QTest.mouseRelease(canvas.viewport(), button, pos=right)
    assert len(window.project.edges) == 1
    item = window.inspector.item
    window.set_mode("select")
    QTest.mouseClick(canvas.viewport(), button, pos=canvas.mapFromScene(item.path().pointAtPercent(.5)))
    assert window.inspector.item is item
    tip = item.path().pointAtPercent(1) - item.end.pos()
    assert np.hypot(tip.x(), tip.y()) == pytest.approx(39.)
    tau = window.inspector.form.itemAt(3, W.QFormLayout.ItemRole.FieldRole).widget()
    tau.setValue(12.5)
    assert item.edge["tau"] == 12.5
    limb_pos = C.QPoint(330, 350)
    window.set_mode("limb")
    QTest.mouseClick(canvas.viewport(), button, pos=limb_pos)
    limb = window.project.group("limb")[0]
    for label in window.inspector.widget().findChildren(W.QLabel):
        if label.text().startswith("Крепление a₂"):
            label.buddy().setValue(.015)
    assert limb["mechanics"]["tendon_a2"] == .015
    window.set_mode("connect")
    monkeypatch.setattr(W.QInputDialog, "getItem", lambda parent, title, label, options, **kwargs: (options[-1], True))
    for start, end in ((right, limb_pos), (limb_pos, left)):
        QTest.mousePress(canvas.viewport(), button, pos=start)
        QTest.mouseMove(canvas.viewport(), end)
        QTest.mouseRelease(canvas.viewport(), button, pos=end)
    net = window.project.config()["network"]
    assert net["Q_aff"][0][5] == 1 and net["P"][1][1] == 1
    window.duration.setValue(1.)
    errors = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *args: errors.append(args[-1]))
    window.start()
    assert window.progress_bar.isVisible() and window.progress_timer.isActive()
    loop = C.QEventLoop()
    window.process.finished.connect(loop.quit)
    C.QTimer.singleShot(45000, loop.quit)
    loop.exec()
    assert window.process is None and not errors, errors
    assert window.progress_bar.isHidden() and not window.progress_timer.isActive()
    assert window.tabs.currentIndex() == 1
    assert window.results_action.isChecked()
    next(a for a in bar.actions() if a.text() == "Карта сети").trigger()
    assert window.tabs.currentIndex() == 0
    window.results_action.trigger()
    assert window.tabs.currentIndex() == 1
    assert window.results.archive["V"].shape == (10, 2)
    assert window.results.archive["limb_0_afferents"].shape == (10, 6)
    window.results.frame.setValue(8)
    chart, motion = window.results.panes
    assert motion.preview.angle == window.results.archive["limb_0_angle_q"][8]
    assert len(chart.series) == 1 and chart.cursors[0].value() == window.results.times[8]
    for theme in ("light", "dark", "light"):
        window.theme_box.setCurrentIndex(window.theme_box.findData(theme))
        assert settings.value("theme") == theme
        assert canvas.backgroundBrush().color().name() == window.results.colors["canvas"]
        assert window.results.archive["V"].shape == (10, 2)
    # A longer run must report real steps and an ETA before it is cancelled.
    window.duration.setValue(10000.)
    estimates = []

    def stop_after_update(value):
        if 0 < value < 100 and not estimates:
            C.QTimer.singleShot(0, record_and_stop)

    def record_and_stop():
        estimates.append(window.remaining.text())
        window.stop()

    window.progress_bar.valueChanged.connect(stop_after_update)
    window.start()
    loop = C.QEventLoop()
    window.process.finished.connect(loop.quit)
    C.QTimer.singleShot(45000, loop.quit)
    loop.exec()
    assert estimates and estimates[0].startswith("Осталось ≈")
    assert window.process is None and window.progress_bar.isHidden() and not errors
    assert window.statusBar().currentMessage() == "Расчёт остановлен."
    window.dirty = False
    window.close()
    reopened = SpikingNNApp(False, settings)
    assert reopened.theme_box.currentData() == "light"
    reopened.close()


def test_split_playback_and_video(editor, tmp_path, monkeypatch):
    pytest.importorskip("PyQt6")
    pytest.importorskip("pyqtgraph")
    ffmpeg = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PyQt6 import QtCore as C, QtWidgets as W
    from PyQt6.QtTest import QTest
    from apps.tkgui_for_windows.results import ResultsView, run_to_file
    from apps.tkgui_for_windows.video import pane_rects

    app = W.QApplication.instance() or W.QApplication([])
    p = editor.Project.from_config(editor.read_json(Path(__file__).resolve().parents[1] / "examples/2Limb_config.json"))
    p.duration = 120.
    config = tmp_path / "сеть.json"
    p.save(config)
    archive = tmp_path / "results.npz"
    run_to_file(config, archive)
    view = ResultsView()
    view.resize(1050, 620)
    view.show()
    names = [[n["name"] for n in p.group(kind)] for kind in ("neuron", "source")]
    view.load(archive, *names)
    chart, motion = view.panes
    motion.limb_box.setCurrentIndex(1)
    lower = view.split(chart, C.Qt.Orientation.Vertical, "Угол, рад")
    lower.select_all()
    assert len(chart.series) == 1 and len(lower.series) == 2
    assert chart.parentWidget().orientation() == C.Qt.Orientation.Vertical
    assert view.root.orientation() == C.Qt.Orientation.Horizontal
    chart.video.setChecked(False)
    app.processEvents()
    selected = [pane for pane in view.panes if pane.video.isChecked()]
    rects = dict(pane_rects(view.root, C.QRectF(0, 0, 900, 600), selected))
    assert set(rects) == {lower, motion}
    assert rects[lower].height() == 600 and rects[lower].right() < rects[motion].left()
    view.speed.setCurrentIndex(view.speed.findData(.25))
    view.toggle_playback()
    QTest.qWait(90)
    view.pause()
    assert view.frame.value() > 0
    view.frame.setValue(92)
    assert lower.cursors[0].value() == view.times[92]
    assert motion.preview.angle == view.archive["limb_1_angle_q"][92]
    view.frame.setValue(view.frame.maximum()-1)
    view.toggle_playback()
    QTest.qWait(100)
    assert view.frame.value() == view.frame.maximum() and not view.timer.isActive()
    view.toggle_playback()
    assert view.timer.isActive() and view.frame.value() == 0
    view.pause()
    view.frame.setValue(92)
    path = tmp_path / "движение.mp4"
    assert view.write_video(path, selected)
    assert view.frame.value() == 92
    frames = ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        info = next(frames)
        assert info["size"] == (1280, 720) and info["fps"] == 30
        decoded = [np.frombuffer(frame, np.uint8).reshape(720, 1280, 3) for frame in frames]
        assert len(decoded) == 16
        # Both selected panes contain rendered content; the shared cursor advances.
        first, last = decoded[0], decoded[-1]
        assert first[40:650, 20:450].std() > 7 and first[40:650, 850:1240].std() > 7
        assert np.any(first[40:650, 20:450] != last[40:650, 20:450])
    finally:
        frames.close()
    saved = path.read_bytes()
    C.QTimer.singleShot(0, lambda: view.video_dialog.reject())
    assert not view.write_video(path, selected) and path.read_bytes() == saved
    view.remove_pane(chart)
    assert lower.parentWidget() is view.root
    view.load(archive, *names)
    assert lower.variable.currentText() == "Угол, рад" and len(lower.series) == 2
    assert motion.limb_box.currentIndex() == 1
    view.close_archive()
    view.close()
