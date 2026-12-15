# Reproducible neural limb-control experiments

This directory contains the standalone A/B/C computational project. It uses
NumPy and Numba on the CPU and does not import SpikingNN. The directory may
be moved or renamed while preserving its internal layout.

## Installation

All commands here run from this directory. One requirements file covers
training, evaluation, plotting, notebooks and tests:

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
mkdir -p log
```

The verified environment is CPython 3.10.20 on Linux x86_64, NumPy 2.2.5,
Numba 0.68.1 and llvmlite 0.50.0. Versions are pinned in `requirements.txt`
and recorded in each run's `provenance.json`. There are no separate
notebook, development or reproducibility dependency files. Reduce workers
to match the available CPU threads; use the pinned environment for exact checks.

## Structure and shared files

| File or directory | Purpose |
|---|---|
| `model.py` | Numba dynamics, bank helpers, 13 episode metrics and fitness |
| `genome.py` | Genome fields, bounds, fixed/mutable coordinates and portable JSON |
| `genome_to_api.py` | Export a saved A/B/C genome to a SpikingNN API simulation JSON |
| `evolution.py` | Initial populations, selection, crossover, mutation and training records |
| `progress.py` | Generation and sweep progress displays |
| `A_balance/` | Sequential upright-balance training |
| `B_balance/` | Transfer from A with restricted neuromuscular weights |
| `C_setpoint/` | Cubic commands for target-angle control and muscle-time optimization |
| `tests/fixtures/` | Small immutable inputs for metric and trajectory regression checks |
| `results/` | Local numerical runs; only `.gitkeep` is tracked |
| `log/` | Local console logs; only `.gitkeep` is tracked |
| `verify.py` | Comparison of explicitly supplied historical calculations |
| `run.py`, `curriculum.py` | Legacy utilities; current A/B/C commands use their own `src/` |
| `FITNESS.md` | Detailed fitness specification |
| `GENOMES.md` | Names and roles of current portable genomes |

Each experiment has `configs/`, `genomes/`, `figures/` and `src/`. Its
`src/experiment.py` runs the task, `sweep.py` searches hyperparameters,
`verify.py` checks reproduction, `figures.py` plots results and
`activity.ipynb` simulates a single genome. C also has `src/muscle_times.py`.

## Sequences and selected results

| Experiment | Sequence | Selected population × generations | Test successes |
|---|---|---|---|
| A | Configured initial genome → ±8° → ±20° → ±50° | 30×500; 45×250; 45×400 | 48/48 at every stage |
| B | Included A parent → ±20° → ±50° | 45×450; 50×400 | 96/96 at both stages |
| C | Included B parent → ±10° → ±20° → ±30° → ±40° → ±50° | 30×300; 50×450; 30×500; 25×500; 10×500 | 408, 408, 399, 317, 278 out of 408 |
| C muscle times | Final C controller; four times in 50–250 ms | 45×150 | 246/408 |

A starts from configuration values without loading a trained genome. B and
C include local copies of their source parents. Within each chain, every
later stage receives the newly trained preceding genome, then creates a new
population around it. Previous final populations are not transferred.

A's historical low-rate stage-2 branch was chosen after examining test
results, rather than by the global validation maximum. Its README states
this selection limitation. B/C automated searches select by validation only.
The C muscle-time study increases test fitness from 0.379025 to 0.422109 but
reduces strict success from 278/408 to 246/408; both measures are reported.

Detailed banks, initial populations, gene constraints, fitness, individual
stage commands and full result tables are in [A README](A_balance/README.md),
[B README](B_balance/README.md) and [C README](C_setpoint/README.md).

A separate [1000-generation comparison](C_setpoint/README.md#controlled-comparison-1000-versus-500-generations)
repeats C3/C4/C5 independently from their original parents. C3 improves test
fitness and success, with slightly lower validation fitness; C4/C5 lose test
fitness and success. Its configurations and portable genomes are in
`C_setpoint/configs/budget1000/` and `C_setpoint/genomes/budget1000/`.
The selected chain above is retained.

An archived direct-parent study compares C3/C4/C5 from copied final A and B
controllers, independently for each range. Its six branches use populations
10–50 (step 5), generations 100–1000 (step 50), seed 42 and mutation
probability 0.3: 1026 trainings. It selects five unique winners per branch
by validation and reports test performance and trajectories at multiple
target angles. See the [C protocol](C_setpoint/README.md#direct-c3c4c5-learning-from-a-and-b)
for commands, initialization, frozen source snapshots and oscillation diagnostics.
The first attempt was stopped after 156/1026 runs and remains archived.
The later study with neuromuscular weights 0≤w≤0.02 was removed at the user's
request on 3 December 2026, together with its configurations, results, logs
and activity figures. The selected sequential chain and its genomes are retained.

## Repeat selected training

Use a new output directory for each calculation. These commands repeat the
selected budgets, not the complete hyperparameter search:

```bash
python A_balance/src/experiment.py chain --workers 4 --output results/A_balance/reproduce
python A_balance/src/verify.py --chain results/A_balance/reproduce
python B_balance/src/experiment.py chain --workers 4 --output results/B_balance/reproduce
python B_balance/src/verify.py --chain results/B_balance/reproduce
python C_setpoint/src/experiment.py chain --workers 4 --output results/C_setpoint/reproduce
python C_setpoint/src/verify.py --chain results/C_setpoint/reproduce
python C_setpoint/src/muscle_times.py train --population 45 --generations 150 --workers 4 --parent results/C_setpoint/reproduce/stage5/best_genome.json --output results/C_setpoint/reproduce_muscle_times
cmp results/C_setpoint/reproduce_muscle_times/best_genome.json C_setpoint/genomes/07_muscle_times.json
```

## Search new hyperparameters

All experiments search M=10,15,…,50. A stages 1 and 2 use
G=100,150,…,800: 135 runs each. A stage 3 and every B/C stage use
G=100,150,…,500: 81 runs per stage. Seed=42 and mutation
probability=0.3 are fixed. Every run resets its RNG, initial population and
cosine mutation schedule. Planning commands do not start training:

```bash
python A_balance/src/sweep.py --stage 1 --plan-only --output results/A_balance/sweep1
python B_balance/src/sweep.py --chain --plan-only --output results/B_balance/search
python C_setpoint/src/sweep.py --chain --plan-only --output results/C_setpoint/search
```

Remove `--plan-only` to calculate. Experiment READMEs give later-stage parent
arguments, `--jobs`, `--workers`, resume and publication options. Concurrent
sweeps use roughly jobs×workers CPU threads. Do not edit computational source
or stage inputs during a run: checksums protect consistency.

## Notebooks, figures and logs

Run `python -m jupyter lab` and open the desired experiment's
`src/activity.ipynb`. Select the environment installed above. A portable
genome is enough to simulate and plot subsystem activity; training archives
are unnecessary. Saved notebook outputs use a new timestamped directory
under `results/<experiment>/notebook_activity/`.

To plot a newly reproduced chain:

```bash
python A_balance/src/figures.py --chain results/A_balance/reproduce --output results/A_balance/reproduce/figures
python B_balance/src/figures.py --chain results/B_balance/reproduce --output results/B_balance/reproduce/figures
python C_setpoint/src/figures.py --chain results/C_setpoint/reproduce --output results/C_setpoint/reproduce/figures
```

Retain console output by appending `> log/A_reproduce.log 2>&1` to a training
command. Subprocess logs inside a sweep's `logs/` directory remain part of
that self-contained run archive. Standalone console logs belong in `log/`.

## Export a genome to the SpikingNN API

The converter takes two positional arguments: the saved genome and the output
API JSON. It uses the configuration embedded in the genome and does not need
training results or nearby stage configuration files:

```bash
python genome_to_api.py A_balance/genomes/03_angles50.json results/api/A.json
python genome_to_api.py B_balance/genomes/03_angles50.json results/api/B.json --angle-deg -20
python genome_to_api.py C_setpoint/genomes/06_angles50.json results/api/C_target20.json --target-deg 20 --angle-deg -10
```

| Argument | Meaning | Default |
|---|---|---|
| `genome` | Portable A/B/C genome JSON, first positional argument | Required |
| `output` | SpikingNN `fullsys` JSON, second positional argument | Required |
| `--angle-deg` | Initial angle relative to upright, in degrees | `0` |
| `--speed-rad-s` | Initial angular velocity | `0` |
| `--target-deg` | Fixed target for C; must be zero for A/B | `0` |
| `--duration-s` | Simulation duration in seconds, on the 0.1 ms grid | Saved genome setting, normally `10` |

The JSON contains two neurons, one limb, all 52 physical parameters and the
receptor constants. `W` uses `[target, source]`, `P` uses `[muscle, neuron]`, and
the six `Q_aff` channels are Ia_F, II_F, Ib_F, Ia_E, II_E, Ib_E. Muscle `N`
remains a real force multiplier; no rounding is performed. Muscle and synapse
time constants stay in milliseconds. C's cubic coefficients are evaluated at
`--target-deg` using the saved angular scale, producing two constant currents.
Export again to select another target. A/B receive zero external current.
An exactly upright balance controller may remain silent; use `--angle-deg -8`
to observe its response to an initial perturbation.

Conversion uses the existing standalone dependencies. Running the output through
the API additionally requires **the updated SpikingNN checkout**: earlier API
versions did not load muscle `m`/`k`, real-valued `N`, or separate afferent
thresholds. From this directory within the SpikingNN repository:

```bash
python -m pip install -e ../../..
python - <<'PY'
import numpy as np
from SpikingNN import create_simulation, run_simulation, get_results

sim = create_simulation("results/api/C_target20.json")
data = get_results(run_simulation(sim, progress=True))
time_s = data["time"] / 1000
theta_deg = np.rad2deg(data["limbs"]["limb"]["angle_q"] + np.pi/2)
print("Final angle:", theta_deg[-1])
PY
```

Omit the `signals` argument so the API uses the exported currents. Passing `{}`
explicitly would replace them with zero. API angle `q` is `-pi/2 + theta`, and
its time axis is in milliseconds. Extra traces include spikes, muscle calcium
and activation, forces and six afferent signals. Initial states match standalone
replay: `V=c`, `U=b*c`, zero muscle forces/calcium, synaptic currents and afferents.
The API simulates one episode for the requested duration; it does not calculate
the training fitness, apply the falling sentinel, or run the train/validation/test
banks. Floating-point trajectories from NumPy and Numba need not be bit-identical.

Check the converter, including API/Numba trajectory comparisons when SpikingNN
is installed, with `python -m pytest -q tests/test_genome_to_api.py`.

## Historical files and Git policy

The root JSON files were historical summaries, audits and a provisional
index of retired fast/slow/mirror profiles. They moved to
`results/legacy/metadata/`. They are not current training configurations.
The former `fresh_results` archive was checked and moved to
`results/legacy/fresh_20261116/`; its sweep console logs moved to
`log/legacy/fresh_20261116/`. All 1,481 archive files were preserved. Original
provenance paths remain historical records. No current command depends on
these archives. Required regression JSON stays in `tests/fixtures/`.

Numerical results and logs stay local. Git tracks only `.gitkeep` within
`results/` and `log/`. Current `configs/`, portable `genomes/` and compact
published `figures/` remain tracked. A fresh checkout can train and evaluate
without the historical archives.

## Checks and report

```bash
python -m pytest -q
```

Tests cover transfers, banks, populations, fitness, trajectory hashes, small
real searches and repeatability. Full training checks use the `chain` and
`verify.py --chain` commands above; scientific arrays and histories must
match, while wall-clock timings are excluded. References are never updated
to hide a mismatch.

Historical archives retain their original source checksums. A pre-refactoring
run may reject `--resume` or `--repeat` after source text changes. Reproduce
the selected chain from current configs and compare numerical outputs; do
not edit archived hashes to bypass the source guard.

The sibling `../report` contains the scientific report in Russian. Its
ordinary build uses a compact bundled snapshot without training archives.
The report text and its build instructions remain in Russian.

<!-- REFACTOR_CHECK_START -->
Completed on 30 November 2026: **11 full selected trainings reproduced**
(A: three stages; B: two; C: five; C muscle times: one). All selected genome
JSON files, 594 recorded numerical arrays, and histories excluding elapsed
time match their pre-refactoring references. Both the configured stage
references and full archived-run comparisons passed. Each next-stage parent
was the newly reproduced preceding result.

| Sequence | Full trainings | Selected budgets M × G | Test success | Reproduction |
|---|---:|---|---|---|
| A | 3 | 30×500; 45×250; 45×400 | 48/48 at every stage | Exact |
| B | 2 | 45×450; 50×400 | 96/96 at both stages | Exact |
| C | 5 | 30×300; 50×450; 30×500; 25×500; 10×500 | 408,408,399,317,278 out of 408 | Exact |
| C muscle times | 1 | 45×150 | 246/408 | Exact |

The commands in this README and the individual-stage commands in the
experiment READMEs were used with output name `refactor_20261130` instead
of `reproduce`. A/B and C stage 1 used four workers; C stages 2–5 and the
muscle-time run used twelve. The latter used `OMP_NUM_THREADS=12` and
`NUMBA_NUM_THREADS=12`. The worker change preserved the numerical outputs.
The muscle-time output is `results/C_setpoint/refactor_muscle_times_20261130`.
All seeds, populations, generation budgets, banks and fitness parameters
were retained. Full sweep grids were not rerun for this refactoring check.

Per-chain checks are in `results/<experiment>/refactor_20261130/reproducibility.json`.
The detailed command records, before/after source checks and full comparison
summary are in `results/refactor_20261130/`; console logs are in
`log/<experiment>_refactor_20261130.log`. These are local ignored artifacts.
Archives were not rewritten. A's full-file reference is the current public
chain check from 25 November, rather than the earlier archive using retired
configuration/protocol labels.

Also passed: **133 computational tests**, **6 report checks**, English README
and local-link checks, and the Git output-exclusion check. The Russian PDF
build completed without warnings: 12 main pages and 6 appendix pages.
<!-- REFACTOR_CHECK_END -->
