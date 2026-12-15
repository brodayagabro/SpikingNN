"""Редактирование свойств выбранного объекта."""
from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W

from .canvas import EdgeItem, NodeItem
from .project import AFFERENTS, KINDS, MUSCLES, PRESETS, preset_values

WAVES = {"constant": "Постоянный", "sine": "Синус", "square": "Меандр",
         "ramp": "Линейный рост", "noise": "Гауссов шум"}
EDGE_NAMES = dict(synapse="Синапс", current="Входной ток", motor="Моторная связь",
                  afferent="Афферентная связь")


class DecimalField(W.QDoubleSpinBox):
    def textFromValue(self, value):
        text = self.locale().toString(value, "f", self.decimals())
        return text.rstrip("0").rstrip(self.locale().decimalPoint())


def number(value, minimum=-1e9, maximum=1e9, integer=False):
    if integer:
        field = W.QSpinBox()
        field.setRange(int(minimum), int(maximum))
    else:
        field = DecimalField()
        field.setDecimals(8)
        field.setRange(minimum, maximum)
        field.setSingleStep(.1)
    field.setKeyboardTracking(False)
    field.setValue(value)
    return field


class Inspector(W.QScrollArea):
    changed = C.pyqtSignal()

    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        self.setWidgetResizable(True)
        self.setMinimumWidth(255)
        canvas.selected.connect(self.inspect)
        self.inspect(None)

    def title(self, text):
        title = W.QLabel(text)
        title.setObjectName("section")
        title.setWordWrap(True)
        self.form.addRow(title)

    def field(self, values, key, label, minimum=-1e9, maximum=1e9, integer=False):
        widget = number(values[key], minimum, maximum, integer)
        widget.valueChanged.connect(lambda value: self.assign(values, key, value))
        self.form.addRow(label, widget)
        return widget

    def assign(self, obj, key, value):
        obj[key] = value
        self.item.update()
        self.changed.emit()

    def inspect(self, item):
        self.item = item
        panel = W.QWidget()
        self.form = W.QFormLayout(panel)
        self.form.setContentsMargins(15, 12, 15, 16)
        self.form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.setWidget(panel)
        if item is None:
            hint = W.QLabel("Выберите объект или стрелку на карте.")
            hint.setWordWrap(True)
            self.form.addRow(hint)
        elif isinstance(item, NodeItem):
            node = item.node
            self.title(KINDS[node["kind"]])
            name = W.QLineEdit(node["name"])
            self.form.addRow("Имя", name)

            def rename():
                value = name.text().strip()
                if not value or any(n is not node and n["name"] == value for n in self.canvas.project.nodes.values()):
                    name.setText(node["name"])
                    self.canvas.message.emit("Введите уникальное непустое имя.")
                elif value != node["name"]:
                    self.assign(node, "name", value)

            name.editingFinished.connect(rename)
            if node["kind"] == "neuron":
                self.neuron_font(node)
                self.neuron_color(node)
                preset = W.QComboBox()
                preset.addItems(PRESETS)
                preset.setCurrentText(node["preset"])
                self.form.addRow("Тип", preset)
                fields = {k: self.field(node["params"], k, k) for k in "abcd"}

                def set_preset(value):
                    self.assign(node, "preset", value)
                    for key, v in preset_values(value).items():
                        fields[key].setValue(v)

                preset.currentTextChanged.connect(set_preset)
            elif node["kind"] == "source":
                self.source(node)
            else:
                self.limb(node)
        elif isinstance(item, EdgeItem):
            edge = item.edge
            self.title(EDGE_NAMES[edge["kind"]])
            label = W.QLabel(f'{item.start.node["name"]} → {item.end.node["name"]}')
            label.setWordWrap(True)
            self.form.addRow(label)
            if edge["kind"] == "synapse":
                mask = W.QComboBox()
                mask.addItems(["−1", "0", "+1"])
                mask.setCurrentIndex(edge["mask"]+1)
                mask.currentIndexChanged.connect(lambda i: self.assign(edge, "mask", i-1))
                self.form.addRow("Маска", mask)
                self.field(edge, "tau", "τ, мс", 0.000001)
            elif edge["kind"] in ("motor", "afferent"):
                names = MUSCLES if edge["kind"] == "motor" else AFFERENTS
                self.form.addRow("Канал", W.QLabel(names[edge["channel"]]))
            self.field(edge, "weight", "Вес", 0 if edge["kind"] == "motor" else -1e9)

    def neuron_font(self, node):
        family = W.QComboBox()
        family.setSizeAdjustPolicy(W.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        family.addItem("По умолчанию")
        family.addItems(G.QFontDatabase.families())
        if node["font_family"]:
            family.setCurrentText(node["font_family"])
        family.currentIndexChanged.connect(
            lambda index: self.assign(node, "font_family", family.itemText(index) if index else ""))
        self.form.addRow("Шрифт", family)
        styles = W.QHBoxLayout()
        for key, title in (("bold", "Жирный"), ("italic", "Курсив")):
            check = W.QCheckBox(title)
            check.setChecked(node[key])
            check.toggled.connect(lambda checked, key=key: self.assign(node, key, checked))
            styles.addWidget(check)
        self.form.addRow(styles)

    def neuron_color(self, node):
        row = W.QHBoxLayout()
        choose = W.QPushButton("Выбрать…")
        reset = W.QPushButton("По теме")
        row.addWidget(choose)
        row.addWidget(reset)
        self.form.addRow("Цвет нейрона", row)

        def refresh():
            color = node["color"]
            reset.setEnabled(color is not None)
            icon = G.QIcon()
            if color:
                swatch = G.QPixmap(16, 16)
                swatch.fill(G.QColor(color))
                icon = G.QIcon(swatch)
            choose.setIcon(icon)

        def set_color(value):
            if value != node["color"]:
                self.assign(node, "color", value)
                refresh()

        def pick():
            initial = node["color"] or self.canvas.colors["panel"]
            color = W.QColorDialog.getColor(G.QColor(initial), self, "Цвет нейрона")
            if color.isValid():
                set_color(color.name())

        choose.clicked.connect(pick)
        reset.clicked.connect(lambda: set_color(None))
        refresh()

    def source(self, node):
        signal = node["signal"]
        wave = W.QComboBox()
        options = ["constant", "sine", "square"]
        if signal["type"] not in options:
            options.append(signal["type"])
        for kind in options:
            wave.addItem(WAVES[kind], kind)
        wave.setCurrentIndex(options.index(signal["type"]))
        self.form.addRow("Форма", wave)
        self.field(signal, "amplitude", "Амплитуда, нА")
        frequency = self.field(signal, "frequency", "Частота, Гц", 0)
        phase = self.field(signal, "phase", "Фаза, доля периода", min(0, signal["phase"]), max(1, signal["phase"]))
        if not 0 <= signal["phase"] <= 1:
            self.form.labelForField(phase).setText("Фаза (0–1 доля, иначе рад)")
        duty = number(100 * signal.get("duty", .5), 0, 100)
        duty.setSingleStep(1)
        duty.setSuffix(" %")
        duty.setToolTip("Доля периода на уровне +A. Остальное время ток равен −A.")
        duty.valueChanged.connect(lambda value: self.assign(signal, "duty", value / 100))
        self.form.addRow("Заполнение (duty)", duty)

        def periodic():
            self.form.setRowVisible(duty, wave.currentData() == "square")
            for field in (frequency, phase):
                field.setEnabled(wave.currentData() in ("sine", "square"))

        def change_wave():
            if wave.currentData() == "square":
                signal.setdefault("duty", .5)
            self.assign(signal, "type", wave.currentData())
            periodic()
        periodic()
        wave.currentIndexChanged.connect(change_wave)
        enabled = W.QCheckBox("Добавить белый шум")
        enabled.setChecked(node["noise_enabled"])
        self.form.addRow(enabled)
        mean = self.field(node["noise"], "mean", "Среднее, нА")
        std = self.field(node["noise"], "std", "СКО, нА", 0)
        for widget in (mean, std):
            widget.setEnabled(enabled.isChecked())
            enabled.toggled.connect(widget.setEnabled)
        enabled.toggled.connect(lambda checked: self.assign(node, "noise_enabled", checked))

    def limb(self, node):
        self.title("Стержень")
        for key, label, low in (
                ("mass", "Масса, кг", .000001), ("length", "Длина, м", .000001),
                ("viscosity", "Вязкое трение", 0), ("q0", "Угол q₀, рад", -1e9),
                ("w0", "Скорость ω₀, рад/с", -1e9),
                ("tendon_a1", "Крепление a₁, м", .000001), ("tendon_a2", "Крепление a₂, м", .000001)):
            self.field(node["mechanics"], key, label, low)
        for key, title in zip(("flexor", "extensor"), MUSCLES):
            self.title(title)
            for k, label, low in (("w", "Вес входа w", 0), ("N", "Число единиц N", 1),
                                  ("A", "Коэффициент A", 0), ("tau_c", "τc, мс", .000001),
                                  ("tau_1", "τ₁, мс", .000001)):
                self.field(node[key], k, label, low, integer=(k == "N"))
