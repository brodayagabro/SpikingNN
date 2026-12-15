"""Check export values and, when SpikingNN is installed, actual API dynamics."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from genome_to_api import build_api_config, load_controller
from model import PARAMETER_NAMES, PARAMETERS, TARGET, initial_state, physical_step, write_state

ROOT = Path(__file__).resolve().parents[1]
WINNERS = ("A_balance/genomes/03_angles50.json", "B_balance/genomes/03_angles50.json",
           "C_setpoint/genomes/06_angles50.json", "C_setpoint/genomes/07_muscle_times.json")


@pytest.mark.parametrize("filename", WINNERS)
def test_export_maps_all_genes(filename):
    source = ROOT / filename
    genome, unit = load_controller(source)
    p, command = genome.decode(unit)
    target = 20. if genome.kind != "none" else 0.
    config = build_api_config(source, angle_deg=-8., speed_rad_s=.15, target_deg=target)
    net, limb = config["network"], config["limbs"][0]
    recovered = [v for k in ("a", "b", "c", "d") for v in net["neuron_params"][k]]
    recovered += list(np.ravel(net["weights"])) + list(np.ravel(net["tau_syn"]))
    for side in ("flexor", "extensor"):
        recovered += [limb[side][k] for k in ("w", "N", "A", "tau_c", "tau_1", "m", "k")]
    recovered += list(np.ravel(net["Q_aff"]))
    recovered += [limb["afferents"][side][k] for k in ("L_th", "F_th") for side in ("flexor", "extensor")]
    recovered += [limb["mechanics"][k] for k in ("tendon_a1", "tendon_a2")]
    recovered += list(np.ravel(net["P"]))
    np.testing.assert_array_equal(recovered, p)
    expected_current = genome.currents(command, np.array([[np.deg2rad(target), 0., 0., -1., 0.]]))[0]
    np.testing.assert_array_equal([s["amplitude"] for s in config["simulation"]["input_currents"]], expected_current)
    assert config["simulation"]["duration"] == 10000.
    assert config["simulation"]["dt"] == .1
    assert limb["mechanics"]["q0"] == TARGET + np.deg2rad(-8.)
    assert limb["mechanics"]["w0"] == .15
    for src, dst, sign in net["connectivity"]:
        assert sign == np.sign(net["weights"][dst][src])


def test_cli_runs_outside_source_directory(tmp_path):
    source = ROOT / WINNERS[0]
    output = tmp_path / "subdirectory" / "system.json"
    before = source.read_bytes()
    result = subprocess.run([sys.executable, str(ROOT / "genome_to_api.py"), str(source), str(output)],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(output.read_text()) == build_api_config(source)
    assert source.read_bytes() == before


def test_cli_rejects_overwriting_genome(tmp_path):
    path = tmp_path / "genome.json"
    path.write_bytes((ROOT / WINNERS[0]).read_bytes())
    before = path.read_bytes()
    result = subprocess.run([sys.executable, str(ROOT / "genome_to_api.py"), str(path), str(path)],
                            capture_output=True, text=True)
    assert result.returncode == 2
    assert "Output must differ" in result.stderr
    assert path.read_bytes() == before


@pytest.mark.parametrize("kwargs", [{"angle_deg": 90}, {"angle_deg": float("nan")},
    {"speed_rad_s": float("inf")}, {"target_deg": 10}, {"duration_s": -1}, {"duration_s": .00015}])
def test_invalid_episode_rejected(kwargs):
    with pytest.raises(ValueError):
        build_api_config(ROOT / WINNERS[0], **kwargs)


def test_corrupt_genome_rejected():
    payload = json.loads((ROOT / WINNERS[0]).read_text())
    payload["configuration"]["mechanics"]["mass_kg"] = .9
    with pytest.raises(ValueError, match="checksum"):
        build_api_config(payload)
    with pytest.raises(ValueError, match="portable genome"):
        build_api_config([0.] * 52)


@pytest.mark.parametrize("filename", WINNERS)
def test_api_matches_numba_dynamics(filename, tmp_path):
    api = pytest.importorskip("SpikingNN.api", reason="Optional API integration needs SpikingNN installed")
    genome, unit = load_controller(ROOT / filename)
    p, command = genome.decode(unit)
    target = 20. if genome.kind != "none" else 0.
    config = build_api_config(ROOT / filename, angle_deg=-8., speed_rad_s=.15,
                              target_deg=target, duration_s=.25)
    path = tmp_path / "api.json"
    path.write_text(json.dumps(config))
    simulation = api.create_simulation(str(path))
    limb = simulation.limbs[0]
    for i, muscle in enumerate((limb.Flexor, limb.Extensor)):
        offset = 16 + 7*i
        for j, key in enumerate(("w", "N", "A", "tau_c", "tau_1", "m", "k")):
            expected = 1/p[offset+j] if key in ("tau_c", "tau_1") else p[offset+j]
            assert getattr(muscle, key) == expected
    result = api.get_results(api.run_simulation(simulation))
    trace = np.empty((len(result["time"]), 26))
    state = initial_state(p, np.deg2rad(-8.), .15)
    currents = np.array([s["amplitude"] for s in config["simulation"]["input_currents"]])
    for i in range(len(trace)):
        write_state(trace[i], state, i*.0001)
        physical_step(p, genome.controller.mechanics, PARAMETERS, state, currents)
    actual = result["limbs"]["limb"]
    expected = {"angle_q": trace[:, 1]+TARGET, "angular_velocity_w": trace[:, 2],
                "force_flex": trace[:, 3], "force_ext": trace[:, 4], "afferents": trace[:, 11:17],
                "Cn_flex": trace[:, 9], "Cn_ext": trace[:, 10],
                "x_flex": trace[:, 17], "x_ext": trace[:, 18], "torque": trace[:, 25]}
    for key, values in expected.items():
        np.testing.assert_allclose(actual[key], values, atol=1e-9, rtol=1e-9, err_msg=key)
    np.testing.assert_allclose(result["V"], trace[:, 5:7], atol=1e-8, rtol=1e-9)
    np.testing.assert_allclose(result["U"], trace[:, 7:9], atol=1e-9, rtol=1e-9)
    np.testing.assert_array_equal(result["spikes"], trace[:, 19:21])
    assert np.count_nonzero(result["spikes"]) > 0


def test_api_defaults_and_independent_receptors():
    api = pytest.importorskip("SpikingNN.api")
    config = build_api_config(ROOT / WINNERS[0])
    default = deepcopy(config)
    for key in ("afferents", "flexor", "extensor", "mechanics"):
        default["limbs"][0].pop(key)
    limb = api.Simulation(default).limbs[0]
    assert limb.Afferents_flexor is None and limb.Afferents_extensor is None
    assert limb.Flexor.m == 2.5 and limb.Flexor.k == .75
    assert limb.Limb.g == 9.81
    config["limbs"][0]["mechanics"]["gravity"] = 3.71
    custom = api.Simulation(config).limbs[0]
    assert custom.Limb.g == 3.71
    assert custom.Afferents_flexor is not custom.Afferents_extensor
    assert custom.Afferents_flexor.L_th == config["limbs"][0]["afferents"]["flexor"]["L_th"]
    assert custom.Afferents_extensor.F_th == config["limbs"][0]["afferents"]["extensor"]["F_th"]
    for key, expected in zip(PARAMETER_NAMES, PARAMETERS):
        assert getattr(custom.Afferents_flexor, key) == expected
        assert getattr(custom.Afferents_extensor, key) == expected


@pytest.mark.parametrize("section,key,value", [
    ("mechanics", "gravity", 0), ("mechanics", "gravity", float("inf")),
    ("flexor", "m", -1), ("flexor", "k", float("nan")), ("extensor", "N", float("inf")),
    ("afferents", "L_th", 0), ("afferents", "F_th", float("nan")), ("afferents", "typo", 1),
])
def test_api_rejects_invalid_export_parameters(section, key, value):
    api = pytest.importorskip("SpikingNN.api")
    config = build_api_config(ROOT / WINNERS[0])
    block = config["limbs"][0][section]
    if section == "afferents":
        block = block["flexor"]
    block[key] = value
    with pytest.raises(api.ConfigurationError):
        api.Simulation(config)
