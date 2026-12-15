"""Редактор схемы и преобразование направленных связей в JSON ядра."""
import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

PRESETS = ("RS", "IB", "CH", "FS", "TC", "RZ", "LTS")
MUSCLES = ("Сгибатель", "Разгибатель")
AFFERENTS = tuple(f"{muscle} · {sensor}" for muscle in MUSCLES for sensor in ("Ia", "II", "Ib"))
MUSCLE = dict(w=0.5, N=50, A=0.0074, tau_c=39., tau_1=21.)
MECHANICS = dict(mass=0.3, length=0.3, viscosity=0.01, q0=math.pi / 2,
                 w0=0., tendon_a1=0.06, tendon_a2=0.007)
KINDS = {"neuron": "Нейрон", "source": "Источник", "limb": "Конечность"}
LINKS = {("neuron", "neuron"): "synapse", ("source", "neuron"): "current",
         ("neuron", "limb"): "motor", ("limb", "neuron"): "afferent"}


def preset_values(preset):
    from SpikingNN import types2params

    return {k: float(v[0]) for k, v in zip("abcd", types2params([preset]))}


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


class Project:
    def __init__(self):
        self.nodes = {}
        self.edges = []
        self.dt = 0.1
        self.duration = 1000.
        self.mode = "auto"

    def group(self, kind):
        return [n for n in self.nodes.values() if n["kind"] == kind]

    def add(self, kind, x, y):
        names = {node["name"] for node in self.nodes.values()}
        i = 1
        while f"{KINDS[kind]} {i}" in names:
            i += 1
        node = dict(id=uuid4().hex, kind=kind, name=f"{KINDS[kind]} {i}", x=x, y=y)
        if kind == "neuron":
            node.update(preset="RS", params=preset_values("RS"), color=None,
                        font_family="", bold=False, italic=False)
        elif kind == "limb":
            node.update(mechanics=MECHANICS.copy(), flexor=MUSCLE.copy(), extensor=MUSCLE.copy())
        else:
            node.update(signal=dict(type="constant", amplitude=8., frequency=1., phase=0.),
                        noise_enabled=False, noise=dict(mean=0., std=1.))
        self.nodes[node["id"]] = node
        return node

    def connect(self, source, target, channel=0):
        kind = LINKS.get((self.nodes[source]["kind"], self.nodes[target]["kind"]))
        if kind is None:
            raise ValueError("Можно соединить два нейрона, источник и нейрон или нейрон и конечность.")
        for edge in self.edges:
            if (edge["source"], edge["target"], edge["channel"]) == (source, target, channel):
                return edge
        edge = dict(kind=kind, source=source, target=target, channel=channel, weight=1.)
        if kind == "synapse":
            edge.update(mask=1, tau=20.)
        self.edges.append(edge)
        return edge

    def remove(self, item):
        if "id" in item:
            del self.nodes[item["id"]]
            self.edges = [e for e in self.edges if item["id"] not in (e["source"], e["target"])]
        else:
            self.edges.remove(item)

    def config(self):
        import numpy as np
        from SpikingNN.schema import validate_config

        neurons, sources, limbs = (self.group(k) for k in ("neuron", "source", "limb"))
        n = len(neurons)
        if not n:
            raise ValueError("Разместите на карте хотя бы один нейрон.")
        index = {node["id"]: i for group in (neurons, sources, limbs) for i, node in enumerate(group)}
        inputs = max(1, len(sources))
        outputs = 2 * len(limbs) if limbs else n
        weights = np.zeros((n, n))
        tau = np.full((n, n), 20.)
        q_app = np.zeros((n, inputs))
        q_aff = np.zeros((n, 6 * len(limbs)))
        p = np.zeros((outputs, n)) if limbs else np.eye(n)
        connectivity = []
        for edge in self.edges:
            i, j = index[edge["source"]], index[edge["target"]]
            w, channel = edge["weight"], edge["channel"]
            if edge["kind"] == "synapse":
                mask = edge["mask"]
                connectivity.append([i, j, mask])
                weights[j, i] = w if mask else 0.
                tau[j, i] = edge["tau"]
            elif edge["kind"] == "current":
                q_app[j, i] = w
            elif edge["kind"] == "motor":
                p[2 * j + channel, i] = w
            elif edge["kind"] == "afferent":
                q_aff[j, 6 * i + channel] = w
        network = dict(neuron_count=n, input_size=inputs, output_size=outputs,
                       afferent_size=6 * len(limbs), connectivity=connectivity,
                       neuron_types=[node["preset"] for node in neurons],
                       neuron_params={k: [node["params"][k] for node in neurons] for k in "abcd"},
                       weights=weights.tolist(), tau_syn=tau.tolist(), Q_app=q_app.tolist(),
                       Q_aff=q_aff.tolist(), P=p.tolist())
        currents = []
        for i, source in enumerate(sources):
            signal = dict(source["signal"], neurons=[i])
            if signal["type"] != "square":
                signal.pop("duty", None)
            if source["noise_enabled"]:
                signal["noise"] = source["noise"].copy()
            currents.append(signal)
        simulation = dict(dt=self.dt, duration=self.duration, input_currents=currents, record_traces=True)
        mode = self.mode
        if mode == "auto":
            mode = "fullsys" if limbs else "onlynet"
        if mode == "fullsys" and not limbs:
            raise ValueError("Для режима MultiLimb добавьте на карту хотя бы одну конечность.")
        config = dict(system_type=mode, network=network, simulation=simulation)
        if limbs:
            limb_keys = ("name", "mechanics", "flexor", "extensor", "afferents")
            config["limbs"] = [{k: node[k] for k in limb_keys if k in node} for node in limbs]
        validate_config(config)
        return config

    def save(self, path):
        path = Path(path)
        layout = path.with_suffix(".layout.json")
        if path.name.endswith(".layout.json"):
            raise ValueError("Выберите имя для JSON симуляции без окончания .layout.json.")
        config = self.config()
        # A zero in a routing matrix cannot distinguish a muted link from no link.
        muted = [edge for edge in self.edges if edge.get("mask") == 0 or
                 (edge["kind"] != "synapse" and edge["weight"] == 0)]
        layout_keys = ("id", "kind", "name", "x", "y", "color", "font_family", "bold", "italic")
        graph = dict(version=1, simulation=path.name, mode=self.mode,
                     nodes=[{k: node[k] for k in layout_keys if node.get(k) is not None}
                            for node in self.nodes.values()],
                     muted_edges=[{k: e[k] for k in ("source", "target", "channel", "weight")} for e in muted],
                     source_noise=[s["noise"] if not s["noise_enabled"] else None for s in self.group("source")])
        with NamedTemporaryFile(dir=path.parent, delete=False) as first:
            staged = Path(first.name)
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as second:
                staged_layout = Path(second.name)
            try:
                write_json(staged, config)
                write_json(staged_layout, graph)
                old = path.read_bytes() if path.exists() else None
                os.replace(staged, path)
                try:
                    os.replace(staged_layout, layout)
                except OSError:
                    if old is None:
                        path.unlink()
                    else:
                        staged.write_bytes(old)
                        os.replace(staged, path)
                    raise
            finally:
                staged_layout.unlink(missing_ok=True)
        finally:
            staged.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.name.endswith(".layout.json"):
            path = path.with_name(path.name[:-len(".layout.json")] + ".json")
        config = read_json(path)
        project = cls.from_config(config)
        layout = path.with_suffix(".layout.json")
        if layout.exists():
            graph = read_json(layout)
            if graph["version"] != 1:
                raise ValueError("Неизвестная версия карты.")
            project.mode = graph.get("mode", "auto")
            ids = {}
            for kind in KINDS:
                nodes = project.group(kind)
                positions = [pos for pos in graph["nodes"] if pos["kind"] == kind]
                if len(nodes) != len(positions):
                    raise ValueError("Число объектов в карте расходится с JSON симуляции.")
                for node, pos in zip(nodes, positions):
                    ids[node["id"]] = pos["id"]
                    for key in ("id", "x", "y"):
                        node[key] = pos[key]
                    if kind != "limb":
                        node["name"] = pos["name"]
                    if kind == "neuron":
                        color = pos.get("color")
                        if color is not None and (not isinstance(color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color)):
                            raise ValueError(f"Для нейрона «{node['name']}» нужен цвет в формате #RRGGBB.")
                        node["color"] = color
                        for key in ("font_family", "bold", "italic"):
                            value = pos.get(key, node[key])
                            if not isinstance(value, type(node[key])):
                                raise ValueError(f"Недопустимый параметр шрифта {key} у нейрона «{node['name']}».")
                            node[key] = value
            project.nodes = {n["id"]: n for n in project.nodes.values()}
            for edge in project.edges:
                for key in ("source", "target"):
                    edge[key] = ids[edge[key]]
            restored_edges = {id(edge) for edge in project.edges}
            for entry in graph["muted_edges"]:
                edge = project.connect(entry["source"], entry["target"], entry["channel"])
                if edge.get("mask") == 0:
                    edge["weight"] = entry["weight"]
                elif edge["kind"] != "synapse":
                    # Preserve a weight changed externally in the simulation file.
                    if id(edge) not in restored_edges:
                        edge["weight"] = 0.
            for source, noise in zip(project.group("source"), graph["source_noise"]):
                if noise is not None and not source["noise_enabled"]:
                    source["noise"] = noise
        return project

    @classmethod
    def from_config(cls, config):
        """Импорт JSON ядра или сети, сохранённой прежним Tk-редактором."""
        import numpy as np
        from SpikingNN.schema import validate_config
        from SpikingNN.signals import configured_sources

        project = cls()
        if "N" in config:
            n = config["N"]
            rates = np.asarray(config.get("tau_syn", np.full((n, n), 0.1)))
            active = (np.asarray(config["M"]) != 0) | (np.asarray(config["W"]) != 0)
            if np.any(rates[active] <= 0):
                raise ValueError("Обратное время релаксации должно быть положительным.")
            times = np.divide(1., rates, out=np.full((n, n), 20.), where=rates > 0)
            net = dict(neuron_count=n, weights=config["W"], tau_syn=times.tolist(),
                       neuron_params={k: config[k] for k in "abcd"})
            net["connectivity"] = [[i, j, int(np.sign(config["M"][j][i]))]
                                   for j in range(n) for i in range(n) if config["M"][j][i] or config["W"][j][i]]
            config = dict(network=net, simulation=dict(dt=0.1, duration=1000.), system_type="onlynet")
        validate_config(config)
        project.mode = config["system_type"]
        net = config["network"]
        sim = config["simulation"]
        n = net["neuron_count"]
        project.dt, project.duration = sim["dt"], sim["duration"]
        neurons = []
        for i in range(n):
            node = project.add("neuron", 160 * (i % 5), 110 * (i // 5))
            if "neuron_types" in net:
                node["preset"] = net["neuron_types"][i]
                node["params"] = preset_values(node["preset"])
            else:
                node["params"].update(a=.1, d=4.)
            node["params"].update({k: v[i] for k, v in net.get("neuron_params", {}).items()})
            neurons.append(node["id"])
        weights = np.asarray(net.get("weights", np.ones((n, n))))
        tau = np.asarray(net.get("tau_syn", np.ones((n, n))))
        connectivity = net.get("connectivity")
        if connectivity is None:
            connectivity = [(i, j, 1) for j in range(n) for i in range(n)]
        for i, j, mask in connectivity:
            edge = project.connect(neurons[i], neurons[j])
            edge.update(mask=int(np.sign(mask)), weight=float(weights[j, i]), tau=float(tau[j, i]))
        size = net.get("input_size", n)
        q_app = np.asarray(net.get("Q_app", np.ones((n, size))))
        for i, signal in enumerate(configured_sources(sim)):
            node = project.add("source", -210, i * 95)
            params = deepcopy(signal)
            channels = list(set(params.pop("neurons", range(size))))
            node["noise_enabled"] = "noise" in params
            node["noise"].update(params.pop("noise", {}))
            node["signal"].update(params)
            for j, weight in enumerate(q_app[:, channels].sum(axis=1)):
                if weight:
                    project.connect(node["id"], neurons[j])["weight"] = float(weight)
        limbs = config.get("limbs", [])
        p = np.asarray(net.get("P", np.ones((2 * len(limbs), n))))
        q_aff = np.asarray(net.get("Q_aff", np.ones((n, 6 * len(limbs)))))
        for i, limb in enumerate(limbs):
            node = project.add("limb", i * 305, 190 + 110 * ((n - 1) // 5))
            node["name"] = limb.get("name", f"limb_{i}")
            for key in ("mechanics", "flexor", "extensor"):
                node[key].update(limb.get(key, {}))
            if "afferents" in limb:
                node["afferents"] = deepcopy(limb["afferents"])
            if any(node["mechanics"][k] <= 0 for k in ("mass", "length")):
                raise ValueError("Масса и длина стержня должны быть положительными.")
            if not (node["mechanics"]["tendon_a1"] or node["mechanics"]["tendon_a2"]):
                raise ValueError("Хотя бы одно расстояние крепления должно быть положительным.")
            for muscle in ("flexor", "extensor"):
                if min(node[muscle]["tau_c"], node[muscle]["tau_1"]) <= 0:
                    raise ValueError("Постоянные времени мышц должны быть положительными.")
            for j, neuron in enumerate(neurons):
                for ch, weight in enumerate(p[2*i:2*i+2, j]):
                    if weight:
                        project.connect(neuron, node["id"], ch)["weight"] = float(weight)
                for ch, weight in enumerate(q_aff[j, 6*i:6*i+6]):
                    if weight:
                        project.connect(node["id"], neuron, ch)["weight"] = float(weight)
        return project
