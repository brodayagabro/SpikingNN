# A: sequential training for upright balance

The experiment asks whether sequential fine-tuning can enlarge the region
of stable upright balance. The target is theta=0, with no external command
currents. The sequence is **configured initial genome → ±8° → ±20° → ±50°**.
Only the initial-condition bank expands; physical dynamics, genome domain,
fitness and genetic operators remain unchanged.

Stage 1 starts from `configuration.parameters[].value`, not a trained file.
`genomes/00_initial.json` documents this center. Later stages start from the
newly trained previous genome. The saved outputs are `01_small_angles.json`,
`02_angles20.json` and `03_angles50.json`.

The search has 46 independent coordinates. Muscle w is mutable in
[0.0001,1]; initial N is 15. Initial afferent rows, in channel order
Ia_F, II_F, Ib_F, Ia_E, II_E, Ib_E, are:

```text
neuron 0: -0.1 -0.1 -0.1 +0.1 +0.1  0
neuron 1: +0.1 +0.1  0   -0.1 -0.1 -0.1
```

## Banks and scope of the selected result

Each bank has its own PCG64 seed. Draw all angles uniformly, then all angular
speeds uniformly. The second half of every bank receives one velocity kick:
time U[4,6] s, equiprobable sign, magnitude U[0.15,0.30] rad/s. Draw kick
times, then signs, then magnitudes. The first half has no kick. Banks stay
fixed throughout the entire stage and its sweep. Strict success includes
the response to the kick.

The chosen stage-2 budget, M=45/G=250, was identified after examining test
results as a low-rate controller with 48/48 successes. It was not the global
validation maximum of the original search. Therefore a new automatic
validation-only sweep may select another branch. The selected-chain commands
reproduce the documented low-rate sequence; its test results are not a fully
untouched estimate of model selection.

## Directory contents

```text
configs/       Complete stage definitions and selected training budgets
genomes/       Included parent, initial representation and selected genomes
figures/       Stage activity, learning curves and figure manifest
src/           experiment.py, sweep.py, verify.py, figures.py, activity.ipynb
README.md      Protocol, commands and numerical results
```

`experiment.py` builds banks and trains/evaluates controllers; `sweep.py`
searches M/G; `verify.py` checks exact reproduction; `figures.py` plots
time series, phase portraits and learning curves. The notebook loads one
genome and displays its subsystem activity. Shared numerical code is in
the parent directory: `model.py`, `genome.py`, `evolution.py`, `progress.py`.
SpikingNN and other experiment directories are not runtime dependencies.

## Selected stages

| Stage | Initial angle | Initial speed, rad/s | M × G | Bank seeds: train / validation / test |
|---|---|---|---|---|
| 1 | ±8° | ±0.15 | 30 × 500 | 20261008 / 20261009 / 20261010 |
| 2 | ±20° | ±0.35 | 45 × 250 | 2026112401 / 2026112402 / 2026112403 |
| 3 | ±50° | ±0.35 | 45 × 400 | 2026112501 / 2026112502 / 2026112503 |

All stages use 12 training, 24 validation and 48 test episodes.

## Configuration and numerical model

Each `configs/stageN.json` is a complete stage definition. It does not load
another stage configuration. A saved genome also embeds its configuration;
loading it does not silently substitute a neighboring config file.

| Key | Meaning |
|---|---|
| `stage` | Stage number |
| `configuration.parameters` | Parameter values, bounds, mutable flags and linear/log scales |
| `configuration.mechanics` | Limb mass, length, viscosity and gravity |
| `configuration.simulation` | Episode duration, fitness window, initial conditions, bank sizes and seeds |
| `configuration.fitness` | Penalty strength, weights, frequency threshold and scale |
| `configuration.historical_protocol` | Explicit validation generations; the name is retained by the shared GA |
| `training` | Selected population, generations, seed, mutation settings and worker count |
| `sweep` | Population and generation lists defining the Cartesian search grid |
| `source_parent` | Included parent filename and checksum, where applicable |
| `selection`, `reference` | Selection record and numerical reference; not training inputs |

The model has two Izhikevich neurons, two antagonist muscles, one mechanical
degree of freedom and Ia/II/Ib feedback. There is no central pattern generator.
Muscle times are fixed at tau_c=71 ms and tau_1=130 ms, except in the separate
C muscle-time study. N is the effective muscle-unit multiplier, not the neuron count. It is
mutable in [1,100]; all 12 afferent weights are
bounded by [-50,50]. Cross-muscle projections satisfy 0 <= P.0.1,P.1.0 < 0.1;
direct projections are in [0,2]. The strict upper bound is represented by
`0.09999999999999999`. Other physical fields and their units are specified
explicitly in the configuration. Afferent signs are not fixed during mutation.

Every episode lasts 10 s, with a 0.1 ms integration step. Late accuracy and
spike counts use the same final 2 s, (8,10]. Strict success requires no fall
and, after 3 s, angle error within ±5° and angular speed within ±0.35 rad/s.
The initial-angle range does not widen this success tolerance. Angles in
stored numerical banks are radians; angular speeds are radians per second.

## Initial population, genetic operators and selection

M denotes population size, G the generation budget, and D the number of
independent search coordinates. Search uses normalized coordinates in [0,1],
with each gene's declared
linear or logarithmic transform. Each run resets NumPy PCG64 to seed 42.
The previous final population is never carried forward: only one selected
genome becomes the next population center.

1. Draw an M-by-D Gaussian matrix with sigma_init=0.1, add the center and
   reflect coordinates outside [0,1] back into the interval.
2. Replace row 0 with the exact center.
3. Replace the last floor(M/4) rows with independent uniform [0,1]^D draws
   (at least one immigrant for small diagnostic populations).

For M=30 this gives one center, 22 Gaussian neighbors and seven uniform
individuals. Fixed parameters are not searched. Parent coordinates are
passed directly between compatible stages to avoid encode/decode rounding.
Incompatible bounds or fixed values are rejected rather than clipped.

Each generation retains ceil(0.05*M) elites. Each remaining child has a 5%
chance of being a uniform immigrant. Otherwise, two parents are selected by
tournaments of size three, their coordinates are mixed with independent
coefficients from [-0.15,1.15], and each coordinate is mutated with probability
0.3. Gaussian mutation sigma follows a cosine schedule from 0.20 to 0.015
over the specified generation budget. Bound violations are reflected.
Initialization and mutation scales restart unchanged at every stage.

Training fitness drives genetic selection. Complete populations are checked
on validation at generations 30, 60, 100, 150, 200, then every 50 generations,
and at the last generation. This explicit schedule overrides
`training.validation_every`. The initial center is evaluated diagnostically
but is not a generation-zero selection candidate. A strict validation
improvement replaces the saved winner; ties retain the earlier result.
Test is evaluated after a run's winner has been fixed.

## Fitness and activity

The fitness version is `v3_rate_quad`. Let s be episode scores, n1/n2 the
spike counts in the fitness window and f1/f2 their rates in Hz. The reduction
uses a worst quarter rounded up to at least one episode:

```text
base = 0.5*mean(s) + 0.3*mean(lowest quarter of s) + 0.2*min(s)
P1 = 1 if either spike count is zero, else abs(n1-n2)/(n1+n2+1e-9)
P2 = min((max(0, max(f1,f2)-50)/25)^2, 1)
p = 0.7*P1 + 0.3*P2
pen = 0.5*mean(p) + 0.3*mean(highest quarter of p) + 0.2*max(p)
fitness = max(-0.999, base - 0.15*pen)
```

An episode score below -1 is an invalid-individual sentinel: return the
worst score before applying penalties. With lambda=0 the original reduction
is returned without the -0.999 floor. P1 balances counts, not simultaneous
spike timing. The 50 Hz threshold is a soft penalty, not a hard rate limit.
Fitness, strict success and firing rate are reported separately. The complete
episode score and metric definitions are in [FITNESS.md](../FITNESS.md).

## Installation and working directory

Install the single shared environment from the parent directory:

```bash
python -m pip install -r ../requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4
mkdir -p ../log
```

All commands below run from this experiment directory. Use a new output
directory for each calculation. `--workers` controls Numba threads;
`--jobs` controls concurrent training runs in a sweep. Their product is the
approximate thread demand. Training shows generation progress; a sweep shows
completed grid items. `--population` and `--generations` override the selected
values in the stage config when supplied to a single training command.

## Repeat the selected chain

```bash
python src/experiment.py check --stage 1
python src/experiment.py chain --workers 4 --output ../results/A_balance/reproduce
python src/verify.py --chain ../results/A_balance/reproduce
```

The chain uses the selected M/G values in the configs. Each later stage gets
the newly obtained previous-stage genome. Numerical checking excludes wall
time but includes genes, bank metrics, populations and training histories.
For a retained console log, append `> ../log/A_balance_reproduce.log 2>&1`
to the training command. The verification command must run after training.

## Train individual stages

```bash
python src/experiment.py train --stage 1 --workers 4 --output ../results/A_balance/individual/stage1
python src/experiment.py train --stage 2 --parent ../results/A_balance/individual/stage1/best_genome.json --workers 4 --output ../results/A_balance/individual/stage2
python src/experiment.py train --stage 3 --parent ../results/A_balance/individual/stage2/best_genome.json --workers 4 --output ../results/A_balance/individual/stage3
python src/verify.py --chain ../results/A_balance/individual
```

## Full hyperparameter sweep

All stages use populations 10,15,…,50. Stages 1 and 2 use generations
100,150,…,800 (135 independent runs each); stage 3 uses generations
100,150,…,500 (81 runs). Each run resets its population, RNG and cosine
schedule. A 500-generation run is therefore not a continuation of a shorter
run. Maximum validation fitness selects the winner, with stable grid order
breaking ties. Test is excluded from this automated choice.

```bash
python src/sweep.py --stage 1 --plan-only --output ../results/A_balance/sweep1
python src/sweep.py --stage 1 --jobs 2 --workers 4 --output ../results/A_balance/sweep1
python src/sweep.py --stage 2 --parent ../results/A_balance/sweep1/best_genome.json --jobs 2 --workers 4 --output ../results/A_balance/sweep2
python src/sweep.py --stage 3 --parent ../results/A_balance/sweep2/best_genome.json --jobs 2 --workers 4 --output ../results/A_balance/sweep3
```

Do not modify computational sources or stage configurations during a run. Source hashes and parent/config checks protect resume and reproduction. Per-run process logs remain under the sweep output `logs/` directory so that each archive is self-contained.

## Evaluate, inspect and plot

```bash
python src/verify.py --genomes --workers 4
python src/experiment.py evaluate --stage 3 --genome genomes/03_angles50.json --workers 4 --output ../results/A_balance/final_evaluation.json
python src/figures.py --stage 3 --genome genomes/03_angles50.json --output ../results/A_balance/final_figure --pdf
python src/figures.py --chain ../results/A_balance/reproduce --output ../results/A_balance/reproduce/figures
python -m jupyter lab src/activity.ipynb
```

In the notebook, `GENOME_PATH` is relative to the experiment directory;
absolute paths also work. Set `CASE_SOURCE="manual"` to choose
`INITIAL_ANGLE_DEG`, `INITIAL_SPEED_RAD_S`, `TARGET_DEG`, `KICK_TIME_S` and
`KICK_DELTA_RAD_S`. A/B require TARGET_DEG=0. A negative kick time disables
the kick. With `CASE_SOURCE="test"`, `TEST_INDEX` selects an exact saved-bank
episode. `DURATION_S=None` and `FITNESS_WINDOW_S=None` keep the genome's
settings; `PLOT_EVERY` changes recording density, not the integration step.
Restart the kernel and run all cells after changing the Python environment.

The notebook lets you choose a genome, initial condition, simulation duration
and recording stride. The saved genome supplies its own configuration.
Changing evaluation settings changes the protocol and should be recorded.
Plots show angle/velocity, muscle force and calcium, neuron activity,
afferents and phase portraits; C also shows command currents. Ten selected
test conditions provide an illustrative ensemble, not a replacement for
evaluation of the full bank. Selection uses condition ranks, not outcomes.
The detailed subsystem panels refer to one stated episode. Muscle-force
oscillation frequency and neuronal firing rate are measured separately.

`SHOW_TEST_ENSEMBLE=False` disables the ensemble. `SAVE_OUTPUT=True` saves
PNG, NPZ, the genome and protocol in a new timestamped directory under
`../results/A_balance/notebook_activity/`. The notebook source contains no stored
output images. Choose the environment installed from `../requirements.txt`.

## Selected results

| Stage | M × G | Train fitness; success | Validation fitness; success | Test fitness; success | Late test RMSE, ° | Test F/E rates, Hz |
|---|---|---|---|---|---|---|
| 1 | 30 × 500 | 0.986209; 12/12 | 0.987396; 24/24 | 0.984039; 48/48 | 0.2701 | 10.97 / 10.60 |
| 2 | 45 × 250 | 0.989579; 12/12 | 0.977999; 24/24 | 0.967535; 48/48 | 0.2122 | 8.75 / 9.05 |
| 3 | 45 × 400 | 0.953772; 12/12 | 0.949557; 24/24 | 0.950753; 48/48 | 0.2241 | 4.07 / 6.96 |

Rates are averaged over each test episode's final two seconds and then over the 48 episodes. Stage banks differ, so these fitness values are not comparisons on the same sample. Passing 48/48 refers to these fixed banks, not every possible initial state. The stage-2 branch selection limitation described above applies.

![Stage 1 dynamics](figures/stage1.png)

![Stage 2 dynamics](figures/stage2.png)

![Stage 3 dynamics](figures/stage3.png)

![Learning curves](figures/learning.png)

## Files produced by a run and status

Runs contain their input configuration, training settings, source hashes,
source snapshot, parent (when applicable), selected genome, bank metrics,
population checkpoints, RNG state and train/validation histories. These are
local outputs under `../results/A_balance/` and are not committed. Current stage
configs, selected genomes and compact figures are committed.

```bash
python -m json.tool ../results/A_balance/reproduce/status.json
python -m json.tool ../results/A_balance/reproduce/stage1/training/progress.json
```

To repeat the post-refactoring check documented in the project overview,
replace `reproduce` with a new output name. The check performed on 30 November
2026 uses `refactor_20261130`; its commands and outcome are recorded in the
main computational README. Reference checking never updates the reference
to make a mismatch pass.

## Post-refactoring reproduction, 30 November 2026

The complete selected A_balance chain was trained again in `../results/A_balance/refactor_20261130` using the commands above with a new output name. Stage reference checks, complete archived numerical arrays, non-time histories and portable genomes matched exactly. Each parent was produced again by the preceding stage. No reference or published genome was changed.
