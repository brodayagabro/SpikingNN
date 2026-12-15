# SpikingNN API Documentation

This document provides detailed documentation for the SpikingNN Python API.

## Overview

The SpikingNN API provides a function-based interface for configuring and running spiking neural network simulations. It supports:

- JSON configuration files
- Multiple signal types with phase control
- Network-only (`onlynet`) and full neuromechanical (`fullsys`) systems
- Synchronous and asynchronous execution

## Quick Start

```python
from SpikingNN import create_simulation, run_simulation, get_results

# Create simulation from config
sim = create_simulation("config.json")

# Run with signals
signals = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,
    "phase": 0.25
}

results = run_simulation(sim, signals)
data = get_results(results)
```

## Functions

### `create_simulation(config_path: str) -> Simulation`

Creates a simulation object from a JSON configuration file.

**Parameters:**
- `config_path` (str): Path to JSON configuration file

**Returns:**
- `Simulation`: Simulation object ready for execution

**Raises:**
- `FileNotFoundError`: If configuration file does not exist
- `ConfigurationError`: If configuration is invalid

**Example:**
```python
sim = create_simulation("my_config.json")
print(f"System type: {sim.system_type}")
print(f"Neuron count: {sim.network.N}")
```

### `run_simulation(simulation: Simulation, signals: dict = None, progress: bool = False, on_progress=None) -> Results`

Runs a simulation with the given signals.

**Parameters:**
- `simulation` (Simulation): Simulation object created by `create_simulation()`
- `signals` (dict, optional): Signal parameters dictionary. Omit it or pass `None`
  to use `simulation.input_current` from the JSON configuration. Pass `{}` to
  select zero external current. The system advances in both cases.
- `progress` (bool, default `False`): Show a `tqdm` progress bar counting completed
  simulation steps. Terminal progress is written to stderr; notebooks use the
  display supported by `tqdm.auto`. Results are unchanged.

- `on_progress` accepts a callback with the completed step count, total step count
  and elapsed integration time in seconds. It receives the initial and final
  counts and periodic updates during a run. The desktop progress bar uses it
  with terminal output disabled.

An explicit signal dictionary replaces the configured signal. Each run generates
the signal once. Repeated runs continue the current system state, with a local
time axis starting at zero; create a new `Simulation` for an independent repeat.
States are recorded before each step at `time = arange(0, duration, dt)`.

For several independent generators, set `simulation.input_currents` to an array
of signal objects. Each object's `neurons` selects input channels of `Q_app`.
Signals on a shared channel are summed. A generator may include additive
Gaussian white noise, for example `"noise": {"mean": 0, "std": 0.3, "seed": 17}`.
Omitting the seed gives a fresh realization for each run. A single generator
can still use `simulation.input_current`.

Set `simulation.record_traces` to `true` for the extra histories used by the
desktop editor. `Iapp` contains the applied input channels, `spikes` the neuron
outputs, and `V_out` the projected network outputs. Each column of `I_syn`
corresponds to a `[source, target]` pair in `synapses`. Named limb histories
also include `Cn_flex`, `Cn_ext`, `x_flex`, `x_ext`, and `torque`.

For MultiLimb, set `system_type` to `"fullsys"` and supply the named limbs
in `limbs`. The API assigns two motor outputs and six afferent channels per
limb when those sizes are omitted. Rows `2*i:2*i+2` of `P` drive the flexor
and extensor of limb `i`. Columns `6*i:6*i+6` of `Q_aff` carry its feedback
in flexor Ia, II, Ib then extensor Ia, II, Ib order. Read each limb's
trajectories from `get_results(run_simulation(sim))["limbs"][name]`.

**Returns:**
- `Results`: Object containing simulation data

**Raises:**
- `ValidationError`: If signal parameters are invalid
- `SimulationError`: If simulation encounters a runtime error

**Example:**
```python
signals = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,
    "phase": 0.5,
    "neurons": [0, 1]
}

results = run_simulation(sim, signals)
```

### `run_simulation_async(simulation: Simulation, signals: dict = None, progress: bool = False) -> Results`

Async version of `run_simulation()` for non-blocking execution.
It uses the same input defaults and result format. Concurrent runs must use
separate simulation objects, since execution changes the system state.

**Parameters:**
- `simulation` (Simulation): Simulation object
- `signals` (dict): Signal parameters
- `progress` (bool, default `False`): Show the same progress bar as the synchronous API.

**Returns:**
- `Results`: Coroutine that resolves to Results object

**Example:**
```python
import asyncio
from SpikingNN import create_simulation, run_simulation_async, get_results

async def main():
    sim = create_simulation("config.json")
    results = await run_simulation_async(sim, signals)
    data = get_results(results)
    return data

data = asyncio.run(main())
```

### `get_results(results: Results) -> dict`

Extracts raw data from Results object.

**Parameters:**
- `results` (Results): Results object from simulation

**Returns:**
- `dict`: Dictionary with keys:
  - `"time"`: NumPy array of time points (ms)
  - `"V"`: NumPy array of membrane potentials (shape: `[time_steps, neurons]`)
  - `"U"`: NumPy array of recovery variables (shape: `[time_steps, neurons]`)
  - `"limbs"` (fullsys only): Dictionary indexed by limb name. Each entry contains
    `angle_q`, `angular_velocity_w`, `force_flex`, `force_ext` arrays of shape
    `[time_steps]`, and `afferents` of shape `[time_steps, 6]`.

Limb names, including generated defaults such as `limb_0`, must be unique.
`fullsys` requires at least one limb. These checks apply to API construction;
the underlying core classes retain their existing behavior.

CLI CSV exports add columns such as `limb_leg_angle_q` and
`limb_leg_afferents_0`. NPZ exports store arrays such as `limb_leg_angle_q` and
`limb_leg_afferents`, without object arrays. CLI signal flags override individual
fields of `simulation.input_current`; `--phase` follows the Python signal rules.

**Example:**
```python
data = get_results(results)
print(f"Time range: {data['time'][0]} - {data['time'][-1]} ms")
print(f"V shape: {data['V'].shape}")
```

## Classes

### `Simulation`

Represents a configured simulation.

`network.neuron_params` can override Izhikevich presets using arrays `a`, `b`,
`c`, and `d`. Each supplied array must contain exactly `neuron_count` finite
numbers in neuron-index order. Omitted parameters retain their values from
`neuron_types` (or the core defaults if no types are supplied). Overrides are
passed to the existing core constructor before initial states are created.

For example, with `neuron_types=["CH", "FS", "CH", "FS"]`, use
`"neuron_params": {"a": [0.003, 0.1, 0.003, 0.1]}` to change the two CPG
neurons while preserving the motoneuron presets.

**Attributes:**
- `config` (dict): Original configuration dictionary
- `system_type` (str): `"onlynet"` or `"fullsys"`
- `network` (Izhikevich_IO_Network): Neural network object
- `limbs` (list): List of Afferented_Limb objects (for fullsys)
- `system` (MultiLimbSystem): Multi-limb system (for fullsys)

### Trained muscle and afferent parameters

Each limb's `flexor` and `extensor` objects accept `w`, `N`, `A`, `tau_c`,
`tau_1`, `m`, and `k`. `N` is a real-valued force multiplier (at least 1),
not a neuron count. `tau_c` and `tau_1` are times in milliseconds; the muscle
object stores their reciprocals. Omitted `m` and `k` retain 2.5 and 0.75.
`mechanics.gravity` optionally sets gravitational acceleration in m/s²
(default 9.81); mass, length, attachment lengths and angular velocity use SI.

Set independent receptor parameters through `afferents.flexor` and
`afferents.extensor` within a limb, for example:

```json
"afferents": {
  "flexor": {"L_th": 0.18, "F_th": 3.1},
  "extensor": {"L_th": 0.20, "F_th": 3.4}
}
```

`L_th` is a positive length in metres and `F_th` a positive force in newtons.
Each receptor object also accepts `p_v`, `k_v`, `k_dI`, `k_dII`, `k_nI`,
`k_nII`, `k_f`, `const_I`, and `const_II`. Omitted fields use the core defaults;
unknown fields and nonfinite values are rejected. An omitted side continues to
use the shared `limb.Afferents` object, preserving existing configurations.
An explicit side is stored as `limb.Afferents_flexor` or
`limb.Afferents_extensor` and evaluated for that muscle only. The initial
six-channel output stays zero until the first simulation step.

For AfferentBalance2026 genomes, use
[`genome_to_api.py`](../../scripts/AfferentBalance2026/topubsrc/genome_to_api.py).
Its first argument is the portable genome and its second is the output API
JSON. See the [experiment export instructions](../../scripts/AfferentBalance2026/topubsrc/README.md#export-a-genome-to-the-spikingnn-api)
for target angles, coordinate conversion and replay commands.

### `Results`

Contains simulation results.

**Methods:**
- `get_data() -> dict`: Returns dictionary with simulation data

## Signal Parameters

### Required Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `type` | str | Signal type: `"constant"`, `"sine"`, `"square"`, `"ramp"`, `"noise"` |
| `amplitude` | float | Signal amplitude in nA |

### Optional Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `frequency` | float | 1.0 | Frequency in Hz (for periodic signals) |
| `phase` | float | 0.0 | Phase shift (radians or fraction 0-1) |
| `duty` | float | 0.5 | Fraction of the square-wave period at +amplitude, from 0 to 1. The rest of the period uses −amplitude. Omitting this field preserves legacy samples at switching times. |
| `neurons` | list | All input channels | Input channel indices, mapped to neurons by `Q_app` |

### Parameter Ranges

Range metadata can be supplied and is validated as finite `[min, max]` bounds.
It does not execute parameter sweeps; each run uses the scalar signal parameters.

| Parameter | Type | Description |
|-----------|------|-------------|
| `amplitude_range` | [min, max] | Range for amplitude sweep |
| `frequency_range` | [min, max] | Range for frequency sweep |
| `phase_range` | [min, max] | Range for phase sweep |

## Signal Types

### Constant

```python
signals = {
    "type": "constant",
    "amplitude": 10.0,
    "neurons": [0, 1]
}
```

### Sine

```python
signals = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,  # Hz
    "phase": 0.25,     # 25% of period
    "neurons": [0]
}
```

### Square

```python
signals = {
    "type": "square",
    "amplitude": 10.0,
    "frequency": 1.0,
    "duty": 0.2,       # +10 nA for 200 ms, then -10 nA for 800 ms
    "phase": 0.0,
    "neurons": [0]
}
```

### Ramp

```python
signals = {
    "type": "ramp",
    "amplitude": 10.0,
    "neurons": [0]
}
```

### Noise

```python
signals = {
    "type": "noise",
    "amplitude": 1.0,  # Standard deviation
    "neurons": [0]
}
```

## Phase Control

Phase can be specified in two ways:

1. **As fraction of period (0 to 1):**
   ```python
   "phase": 0.25  # 25% of period = 90 degrees
   ```

2. **In radians, for values outside the interval [0, 1]:**
   ```python
   "phase": 1.5708  # pi/2 radians = 90 degrees
   ```

Values in [0, 1] always mean fractions of a period. For example, `phase=0.5`
means half a period, not 0.5 radians.

### Multi-Channel Phase Examples

For locomotor CPGs with flexor/extensor alternation:

```python
# Flexor channel (phase 0)
signals_flex = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,
    "phase": 0.0,
    "neurons": [0]
}

# Extensor channel (phase 0.5 = 180 degrees)
signals_ext = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,
    "phase": 0.5,
    "neurons": [1]
}
```

## Error Handling

### ConfigurationError

Raised when configuration file is invalid.

```python
from SpikingNN import ConfigurationError

try:
    sim = create_simulation("invalid.json")
except ConfigurationError as e:
    print(f"Configuration error: {e.message}")
    print(f"Path: {e.path}")
```

### ValidationError

Raised when signal parameters are invalid.

```python
from SpikingNN import ValidationError

try:
    results = run_simulation(sim, invalid_signals)
except ValidationError as e:
    print(f"Validation error: {e.message}")
    print(f"Field: {e.field}")
```

### SimulationError

Raised when simulation encounters a runtime error.

```python
from SpikingNN import SimulationError

try:
    results = run_simulation(sim, signals)
except SimulationError as e:
    print(f"Simulation error: {e.message}")
    print(f"Timestep: {e.timestep}")
```

## Complete Example

```python
import json
import tempfile
from SpikingNN import create_simulation, run_simulation, get_results

# Create configuration
config = {
    "system_type": "onlynet",
    "network": {
        "neuron_count": 5,
        "neuron_types": ["RS", "FS", "IB", "CH", "RS"],
        "input_size": 2,
        "output_size": 5,
        "afferent_size": 0
    },
    "simulation": {
        "dt": 0.1,
        "duration": 1000.0
    }
}

# Save to temporary file
with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
    json.dump(config, f)
    config_path = f.name

# Create and run simulation
sim = create_simulation(config_path)

signals = {
    "type": "sine",
    "amplitude": 10.0,
    "frequency": 1.0,
    "phase": 0.25,
    "neurons": [0, 1]
}

results = run_simulation(sim, signals)
data = get_results(results)

# Analyze results
print(f"Simulation completed!")
print(f"Time steps: {len(data['time'])}")
print(f"V range: [{data['V'].min():.2f}, {data['V'].max():.2f}]")
print(f"U range: [{data['U'].min():.2f}, {data['U'].max():.2f}]")
```
