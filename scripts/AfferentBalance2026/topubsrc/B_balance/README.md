# B: transfer with restricted neuromuscular synapses

B imports the final A controller and trains upright balance on initial-angle
banks **±20° → ±50°**. There are no external command currents or velocity
kicks. `genomes/00_A_parent.json` is a local copy, so B does not read A or its
training archives. `01_initial_B.json` is the imported representation;
`02_angles20.json` and `03_angles50.json` are the selected stage outputs.

The additional constraint is **0.02 <= muscle w < 0.1**. The source values
0.020814458338930933 and 0.06872453197850015 already satisfy it. Import changes
only the normalized representation of these two log-scaled coordinates.
All 52 physical values are preserved bit for bit; other normalized values
are copied exactly. No compensation through N or other genes is applied.
w scales muscle calcium input; P maps neuronal spikes to muscles, so these
are separate constraints. There are 46 independent search coordinates.

Source SHA-256: `6b295f8554450a2891dc65cdd56fe740a24560287ff3508b6cfd21f01ed508ba`.

## Banks

Each stage uses independent Latin hypercubes for angle and angular speed.
For each coordinate, randomly permute equal intervals and draw one uniform
point in each interval. Generate angle before speed, using one PCG64 stream
per bank. Training includes three fixed zero-speed anchors at the lower
angle bound, zero and the upper bound; the other 21 states are random.
Validation and test are fully random. Banks contain 24/48/96 episodes and
remain fixed throughout a sweep. Initial angular speed is ±1 rad/s.

The current A model is retained, including its muscle A range and soft rate
penalty. Retired B profiles with A=0.37 or a hard 100 Hz bound are not used.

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
| 1 | ±20° | ±1 | 45 × 450 | 2026102001 / 2026102002 / 2026102003 |
| 2 | ±50° | ±1 | 50 × 400 | 2026112601 / 2026112602 / 2026112603 |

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
python src/experiment.py chain --workers 4 --output ../results/B_balance/reproduce
python src/verify.py --chain ../results/B_balance/reproduce
```

The chain uses the selected M/G values in the configs. Each later stage gets
the newly obtained previous-stage genome. Numerical checking excludes wall
time but includes genes, bank metrics, populations and training histories.
For a retained console log, append `> ../log/B_balance_reproduce.log 2>&1`
to the training command. The verification command must run after training.

## Train individual stages

```bash
python src/experiment.py train --stage 1 --parent genomes/01_initial_B.json --workers 4 --output ../results/B_balance/individual/stage1
python src/experiment.py train --stage 2 --parent ../results/B_balance/individual/stage1/best_genome.json --workers 4 --output ../results/B_balance/individual/stage2
python src/verify.py --chain ../results/B_balance/individual
```

To reconstruct the local import explicitly:

```bash
python src/experiment.py import-parent --source genomes/00_A_parent.json --output ../results/B_balance/imported_initial.json
```

## Full hyperparameter sweep

Use populations 10,15,…,50 and generations 100,150,…,500; this gives
81 independent runs per stage. Each run resets its population, RNG and cosine
schedule. A 500-generation run is therefore not a continuation of a shorter
run. Maximum validation fitness selects the winner, with stable grid order
breaking ties. Test is excluded from this automated choice.

```bash
python src/sweep.py --chain --plan-only --output ../results/B_balance/search
python src/sweep.py --chain --publish --jobs 4 --workers 4 --output ../results/B_balance/search
python src/sweep.py --chain --publish --resume --jobs 4 --workers 4 --output ../results/B_balance/search
```

After each grid, the winner is fully retrained from the same parent. The next stage and publication require exact agreement. `--publish` updates selected config budgets, reference records, genomes and this README. C also replays the full selected chain in an isolated minimal source copy.

Individual grids can use supplied stage parents:

```bash
python src/sweep.py --stage 1 --parent genomes/01_initial_B.json --jobs 4 --workers 4 --output ../results/B_balance/sweep1
python src/sweep.py --stage 2 --parent genomes/02_angles20.json --jobs 4 --workers 4 --output ../results/B_balance/sweep2
python src/verify.py --repeat ../results/B_balance/sweep1/G100/N10 --workers 4 --output ../results/B_balance/repeat_G100_N10
```

Do not modify computational sources or stage configurations during a run. Source hashes and parent/config checks protect resume and reproduction. Per-run process logs remain under the sweep output `logs/` directory so that each archive is self-contained.

## Evaluate, inspect and plot

```bash
python src/verify.py --genomes --workers 4
python src/experiment.py evaluate --stage 2 --genome genomes/03_angles50.json --workers 4 --output ../results/B_balance/final_evaluation.json
python src/figures.py --stage 2 --genome genomes/03_angles50.json --output ../results/B_balance/final_figure --pdf
python src/figures.py --chain ../results/B_balance/reproduce --output ../results/B_balance/reproduce/figures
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
`../results/B_balance/notebook_activity/`. The notebook source contains no stored
output images. Choose the environment installed from `../requirements.txt`.

## Selected results

<!-- RESULTS_START -->
Chain status: **completed**.

Each stage winner is selected by validation fitness only. Reproduction means
a complete training run from the same parent with the same seed, M and G.

| Stage | M × G | Train fitness; success | Validation fitness; success | Test fitness; success | Test F/E rates, Hz | Reproduction |
|---|---:|---|---|---|---|---|
| ±20° | 45 × 450 | 0.993105; 24/24 | 0.993536; 48/48 | 0.992294; 96/96 | 12.11 / 12.10 | 10 genomes, 57 arrays matched |
| ±50° | 50 × 400 | 0.985787; 24/24 | 0.986171; 48/48 | 0.986190; 96/96 | 21.23 / 21.25 | 12 genomes, 54 arrays matched |

Stage 1: `genomes/02_angles20.json`; selected run `G450/N45`.
Parent on the same test bank: fitness=0.957413, success 96/96. After training: fitness=0.992294, success 96/96.
Late-window RMSE: 0.2252° → 0.1281°. Both neurons are active in the late window in 96/96 test episodes.

![Stage 1 dynamics](figures/stage1.png)

Stage 2: `genomes/03_angles50.json`; selected run `G400/N50`.
Parent on the same test bank: fitness=0.532415, success 83/96. After training: fitness=0.986190, success 96/96.
Late-window RMSE: 11.3625° → 0.2338°. Both neurons are active in the late window in 96/96 test episodes.

![Stage 2 dynamics](figures/stage2.png)

![Learning curves for both stages](figures/learning.png)
<!-- RESULTS_END -->

## Files produced by a run and status

Runs contain their input configuration, training settings, source hashes,
source snapshot, parent (when applicable), selected genome, bank metrics,
population checkpoints, RNG state and train/validation histories. These are
local outputs under `../results/B_balance/` and are not committed. Current stage
configs, selected genomes and compact figures are committed.

```bash
python -m json.tool ../results/B_balance/reproduce/status.json
python -m json.tool ../results/B_balance/reproduce/stage1/training/progress.json
```

To repeat the post-refactoring check documented in the project overview,
replace `reproduce` with a new output name. The check performed on 30 November
2026 uses `refactor_20261130`; its commands and outcome are recorded in the
main computational README. Reference checking never updates the reference
to make a mismatch pass.

## Post-refactoring reproduction, 30 November 2026

The complete selected B_balance chain was trained again in `../results/B_balance/refactor_20261130` using the commands above with a new output name. Stage reference checks, complete archived numerical arrays, non-time histories and portable genomes matched exactly. Each parent was produced again by the preceding stage. No reference or published genome was changed.
