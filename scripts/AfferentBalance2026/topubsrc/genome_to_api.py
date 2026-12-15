#!/usr/bin/env python3
"""Export a portable A/B/C genome as a SpikingNN ``fullsys`` JSON.

Usage: python genome_to_api.py GENOME.json OUTPUT.json [--target-deg 20]

The saved normalized coordinates are decoded with the existing replay loaders.
No training files or archived results are needed. Angles exposed by this script
are deviations from upright; the API uses q = -pi/2 + theta in radians. A C
genome becomes one fixed-target simulation with two constant input currents.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from genome import load_solution, write_json
from model import PARAMETER_NAMES, PARAMETERS, TARGET, validate_duration


def load_controller(source):
    """Use the schema-specific loader, including checksum/coordinate checks."""
    data = (json.loads(Path(source).read_text(encoding="utf-8-sig"))
            if isinstance(source, (str, Path)) else source)
    if not isinstance(data, dict):
        raise ValueError("Expected a portable genome object, not a raw array")
    if data.get("schema") == "afferent_cubic_setpoint_v1":
        from C_setpoint.src.experiment import load_solution as load_cubic
        return load_cubic(data)
    return load_solution(data)


def build_api_config(source, *, angle_deg=0., speed_rad_s=0., target_deg=0., duration_s=None):
    """Map every controller gene to API constructor parameters without rounding.

    W is indexed [target, source], P is [muscle, neuron], and Q_aff columns are
    Ia_F, II_F, Ib_F, Ia_E, II_E, Ib_E. Synapse and muscle times remain in ms;
    the library constructors invert them internally. N is a real force multiplier.
    Initial neurons use V=c, U=b*c; muscles, synapses and afferents start at zero.
    Fitness, bank selection and genetic search settings are not simulation inputs.
    """
    for key, value in (("angle_deg", angle_deg), ("speed_rad_s", speed_rad_s),
                       ("target_deg", target_deg)):
        if isinstance(value, bool) or not np.isfinite(value):
            raise ValueError(f"{key} must be finite")
    if abs(angle_deg) >= 90 or abs(target_deg) >= 90:
        raise ValueError("angle_deg and target_deg must lie strictly inside (-90, 90)")
    genome, unit = load_controller(source)
    physical, command = genome.decode(unit)
    settings = genome.controller.data
    if genome.kind == "none" and target_deg != 0:
        raise ValueError("A/B balance genomes hold zero; --target-deg requires a C genome")
    duration_s = settings["simulation"]["duration_s"] if duration_s is None else duration_s
    validate_duration(duration_s)
    case = np.array([[np.deg2rad(target_deg), np.deg2rad(angle_deg), speed_rad_s, -1., 0.]])
    currents = genome.currents(command, case)[0]
    weights = physical[8:12].reshape(2, 2)
    mass, length, viscosity, gravity = genome.controller.mechanics
    limb = {
        "name": "limb",
        "mechanics": {
            "mass": float(mass), "length": float(length), "viscosity": float(viscosity),
            "gravity": float(gravity), "q0": float(TARGET + np.deg2rad(angle_deg)),
            "w0": float(speed_rad_s),
            "tendon_a1": float(physical[46]), "tendon_a2": float(physical[47]),
        },
        "afferents": {},
    }
    for i, side in enumerate(("flexor", "extensor")):
        limb[side] = dict(zip(("w", "N", "A", "tau_c", "tau_1", "m", "k"),
                              physical[16+7*i:23+7*i].tolist()))
        limb["afferents"][side] = {
            **dict(zip(PARAMETER_NAMES, PARAMETERS)),
            "L_th": float(physical[42+i]), "F_th": float(physical[44+i]),
        }
    return {
        "system_type": "fullsys",
        "network": {
            "neuron_count": 2, "input_size": 2, "output_size": 2, "afferent_size": 6,
            "neuron_params": {key: physical[2*i:2*i+2].tolist()
                              for i, key in enumerate(("a", "b", "c", "d"))},
            "connectivity": [[source, target, float(np.sign(weights[target, source]))]
                             for target in range(2) for source in range(2)
                             if weights[target, source] != 0],
            "weights": weights.tolist(),
            "tau_syn": physical[12:16].reshape(2, 2).tolist(),
            "Q_app": [[1., 0.], [0., 1.]],
            "Q_aff": physical[30:42].reshape(2, 6).tolist(),
            "P": physical[48:52].reshape(2, 2).tolist(),
        },
        "simulation": {
            "dt": settings["dt_ms"], "duration": float(duration_s * 1000),
            "record_traces": True,
            "input_currents": [{"type": "constant", "amplitude": float(value), "neurons": [i]}
                               for i, value in enumerate(currents)],
        },
        "limbs": [limb],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genome", type=Path, help="Portable saved A/B/C genome JSON")
    parser.add_argument("output", type=Path, help="Output JSON for SpikingNN.create_simulation")
    parser.add_argument("--angle-deg", type=float, default=0., help="Initial deviation from upright (default: 0 deg)")
    parser.add_argument("--speed-rad-s", type=float, default=0., help="Initial angular velocity (default: 0 rad/s)")
    parser.add_argument("--target-deg", type=float, default=0., help="C target angle; A/B require 0 (default: 0 deg)")
    parser.add_argument("--duration-s", type=float, help="Duration in seconds (default: embedded genome setting)")
    args = parser.parse_args(argv)
    try:
        if args.genome.resolve() == args.output.resolve():
            raise ValueError("Output must differ from the input genome")
        config = build_api_config(args.genome, angle_deg=args.angle_deg, speed_rad_s=args.speed_rad_s,
                                  target_deg=args.target_deg, duration_s=args.duration_s)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, config)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as exc:
        parser.error(str(exc))
    print(f"Saved API configuration: {args.output}")


if __name__ == "__main__":
    main()
