# C: sequential training for target-angle control

C starts from the final B controller and expands both the target-angle range
and the initial-angle range: **±10° → ±20° → ±30° → ±40° → ±50°**. Initial
angular speed remains ±1 rad/s. The target is constant during each episode.
`genomes/00_B_parent.json` is included locally; no B directory or archived B
run is read. Import produces `01_initial_C.json`; the five selected outputs
are `02_angles10.json` through `06_angles50.json`.

Source SHA-256: `5d0fe609ca2a664d2bcce14076120b8d2aaf8a43f05510795e8505e5173ec952`.

## Genome and command currents

For each neuron, `x = target_angle / 50 degrees` and
`I = c0 + c1*x + c2*x^2 + c3*x^3`. Code uses radians consistently. The 50°
scale stays fixed across stages; coefficients are not rescaled when the
bank expands. Commands depend on the requested angle, not measured angle
or tracking error. Physical feedback is supplied by the afferents.

Eight coefficients are appended to 52 physical controller fields. Import
copies all physical B values and 46 normalized controller coordinates
exactly; command coefficients start at zero (normalized value 0.5).
The joint search has **54 independent coordinates**, without imposed mirror
symmetry. Each coefficient is bounded by [-1000,1000] in model units.
This is not a bound on total current: for |x|<=1 the sum can reach ±4000.
There is no extra clipping. All B constraints, including 0.02<=w<0.1, remain.

The portable schema is `afferent_cubic_setpoint_v1`; its loader is in
`src/experiment.py`. `configuration.setpoint` declares degree, angle scale,
coefficient bound and the three lists of target angles. Incompatible domains
or command scales are rejected, with no silent clipping or coefficient reset.

## Banks

For half-range H, training uses five targets (-H,-H/2,0,H/2,H), validation
uses nine targets with spacing H/4, and test uses 17 targets with spacing H/8.
Thus validation/test include intermediate targets absent from training.
There are 8/12/24 initial states per target, giving **40/108/408 episodes**.
All targets have equal weight.

Initial states use Latin hypercubes: permute equal intervals and draw within
them, angle first and speed second. Each bank uses an independent PCG64 seed.
Training replaces three states with zero-speed anchors at -H,0,H; its other
five states are random. Validation/test are random. The same initial states
are repeated for every target in a bank. Initial angle is absolute, not an
offset from the target: stage 5 includes transfers between -50° and +50°.
There are no velocity kicks. Banks are fixed before the sweep and test
episodes never select a winner.

For command coefficients bounded by ±1000, sigma_init=0.1 corresponds to
200 model units before reflection. Controller and command coordinates are
mutated jointly. The initial population is generated anew at every stage.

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

`src/muscle_times.py` and `configs/muscle_times.json` define the additional four-time-constant study.

## Selected stages

| Stage | Initial angle | Initial speed, rad/s | M × G | Bank seeds: train / validation / test |
|---|---|---|---|---|
| 1 | ±10° | ±1 | 30 × 300 | 2026112611 / 2026112612 / 2026112613 |
| 2 | ±20° | ±1 | 50 × 450 | 2026112621 / 2026112622 / 2026112623 |
| 3 | ±30° | ±1 | 30 × 500 | 2026112631 / 2026112632 / 2026112633 |
| 4 | ±40° | ±1 | 25 × 500 | 2026112641 / 2026112642 / 2026112643 |
| 5 | ±50° | ±1 | 10 × 500 | 2026112651 / 2026112652 / 2026112653 |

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
python src/experiment.py chain --workers 4 --output ../results/C_setpoint/reproduce
python src/verify.py --chain ../results/C_setpoint/reproduce
```

The chain uses the selected M/G values in the configs. Each later stage gets
the newly obtained previous-stage genome. Numerical checking excludes wall
time but includes genes, bank metrics, populations and training histories.
For a retained console log, append `> ../log/C_setpoint_reproduce.log 2>&1`
to the training command. The verification command must run after training.

## Train individual stages

```bash
python src/experiment.py train --stage 1 --parent genomes/01_initial_C.json --workers 4 --output ../results/C_setpoint/individual/stage1
python src/experiment.py train --stage 2 --parent ../results/C_setpoint/individual/stage1/best_genome.json --workers 4 --output ../results/C_setpoint/individual/stage2
python src/experiment.py train --stage 3 --parent ../results/C_setpoint/individual/stage2/best_genome.json --workers 4 --output ../results/C_setpoint/individual/stage3
python src/experiment.py train --stage 4 --parent ../results/C_setpoint/individual/stage3/best_genome.json --workers 4 --output ../results/C_setpoint/individual/stage4
python src/experiment.py train --stage 5 --parent ../results/C_setpoint/individual/stage4/best_genome.json --workers 4 --output ../results/C_setpoint/individual/stage5
python src/verify.py --chain ../results/C_setpoint/individual
```

To reconstruct the local import explicitly:

```bash
python src/experiment.py import-parent --source genomes/00_B_parent.json --output ../results/C_setpoint/imported_initial.json
```

## Full hyperparameter sweep

Use populations 10,15,…,50 and generations 100,150,…,500; this gives
81 independent runs per stage. Each run resets its population, RNG and cosine
schedule. A 500-generation run is therefore not a continuation of a shorter
run. Maximum validation fitness selects the winner, with stable grid order
breaking ties. Test is excluded from this automated choice.

```bash
python src/sweep.py --chain --plan-only --output ../results/C_setpoint/search
python src/sweep.py --chain --publish --jobs 4 --workers 4 --output ../results/C_setpoint/search
python src/sweep.py --chain --publish --resume --jobs 4 --workers 4 --output ../results/C_setpoint/search
```

After each grid, the winner is fully retrained from the same parent. The next stage and publication require exact agreement. `--publish` updates selected config budgets, reference records, genomes and this README. C also replays the full selected chain in an isolated minimal source copy.

Individual grids can use supplied stage parents:

```bash
python src/sweep.py --stage 1 --parent genomes/01_initial_C.json --jobs 4 --workers 4 --output ../results/C_setpoint/sweep1
python src/sweep.py --stage 2 --parent genomes/02_angles10.json --jobs 4 --workers 4 --output ../results/C_setpoint/sweep2
python src/sweep.py --stage 3 --parent genomes/03_angles20.json --jobs 4 --workers 4 --output ../results/C_setpoint/sweep3
python src/sweep.py --stage 4 --parent genomes/04_angles30.json --jobs 4 --workers 4 --output ../results/C_setpoint/sweep4
python src/sweep.py --stage 5 --parent genomes/05_angles40.json --jobs 4 --workers 4 --output ../results/C_setpoint/sweep5
python src/verify.py --repeat ../results/C_setpoint/sweep1/G100/N10 --workers 4 --output ../results/C_setpoint/repeat_G100_N10
```

Do not modify computational sources or stage configurations during a run. Source hashes and parent/config checks protect resume and reproduction. Per-run process logs remain under the sweep output `logs/` directory so that each archive is self-contained.

## Evaluate, inspect and plot

```bash
python src/verify.py --genomes --workers 4
python src/experiment.py evaluate --stage 5 --genome genomes/06_angles50.json --workers 4 --output ../results/C_setpoint/final_evaluation.json
python src/figures.py --stage 5 --genome genomes/06_angles50.json --output ../results/C_setpoint/final_figure --pdf
python src/figures.py --chain ../results/C_setpoint/reproduce --output ../results/C_setpoint/reproduce/figures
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
`../results/C_setpoint/notebook_activity/`. The notebook source contains no stored
output images. Choose the environment installed from `../requirements.txt`.

## Selected results

<!-- RESULTS_START -->
Chain status: **completed**.

Each stage winner is selected by validation fitness only. Reproduction means
a complete training run from the same parent with the same seed, M and G.

| Stage | M × G | Train fitness; success | Validation fitness; success | Test fitness; success | Test F/E rates, Hz | Reproduction |
|---|---:|---|---|---|---|---|
| ±10° | 30 × 300 | 0.958705; 40/40 | 0.950801; 108/108 | 0.952563; 408/408 | 21.93 / 22.29 | 7 genomes, 48 arrays matched |
| ±20° | 50 × 450 | 0.921615; 40/40 | 0.898311; 108/108 | 0.903420; 408/408 | 25.53 / 24.06 | 7 genomes, 57 arrays matched |
| ±30° | 30 × 500 | 0.712526; 38/40 | 0.762522; 108/108 | 0.597232; 399/408 | 24.83 / 27.49 | 7 genomes, 60 arrays matched |
| ±40° | 25 × 500 | 0.448979; 24/40 | 0.534949; 84/108 | 0.455153; 317/408 | 25.68 / 30.23 | 7 genomes, 60 arrays matched |
| ±50° | 10 × 500 | 0.269164; 21/40 | 0.338189; 72/108 | 0.379025; 278/408 | 25.40 / 27.47 | 6 genomes, 60 arrays matched |

Stage 1: `genomes/02_angles10.json`; selected run `G300/N30`.
Parent on the same test bank: fitness=0.411513, success 168/408. After training: fitness=0.952563, success 408/408.
Late-window RMSE: 5.3140° → 0.6190°. Both neurons are active in the late window in 408/408 test episodes.

![Stage 1 dynamics](figures/stage1.png)

Stage 2: `genomes/03_angles20.json`; selected run `G450/N50`.
Parent on the same test bank: fitness=0.541970, success 294/408. After training: fitness=0.903420, success 408/408.
Late-window RMSE: 2.9421° → 0.7884°. Both neurons are active in the late window in 408/408 test episodes.

![Stage 2 dynamics](figures/stage2.png)

Stage 3: `genomes/04_angles30.json`; selected run `G500/N30`.
Parent on the same test bank: fitness=0.502289, success 329/408. After training: fitness=0.597232, success 399/408.
Late-window RMSE: 2.5939° → 1.9099°. Both neurons are active in the late window in 407/408 test episodes.

![Stage 3 dynamics](figures/stage3.png)

Stage 4: `genomes/05_angles40.json`; selected run `G500/N25`.
Parent on the same test bank: fitness=0.423927, success 279/408. After training: fitness=0.455153, success 317/408.
Late-window RMSE: 3.7539° → 3.2395°. Both neurons are active in the late window in 405/408 test episodes.

![Stage 4 dynamics](figures/stage4.png)

Stage 5: `genomes/06_angles50.json`; selected run `G500/N10`.
Parent on the same test bank: fitness=0.322666, success 234/408. After training: fitness=0.379025, success 278/408.
Late-window RMSE: 8.3724° → 11.6000°. Both neurons are active in the late window in 365/408 test episodes.

![Stage 5 dynamics](figures/stage5.png)

![Learning curves for all five stages](figures/learning.png)

Full five-stage replay in an isolated minimal copy: **passed**. All genomes and numerical arrays matched; each parent was produced again by the preceding stage.
<!-- RESULTS_END -->

## Additional experiment: four muscle time constants

Start from `06_angles50.json`. Only tau_c and tau_1 for each muscle are
mutable; each uses the linear coordinate u=(tau-50)/200 with bounds 50–250 ms.
The initial values are 71/130/71/130 ms. All other 48 physical parameters and
eight command coefficients are fixed at the selected parent values, checked
exactly before training. Parent identity is checked by SHA-256.

The stage-5 banks, duration, fitness window and penalties are unchanged.
Population construction is the same four-dimensional Gaussian/uniform
mixture; sigma_init=0.1 corresponds to 20 ms before reflection. The full grid
contains 81 runs, with seed=42, p=0.3 and mutation sigma 0.20→0.015.
Selection uses validation, followed by complete repetition from the same
parent. The selected budget is **M=45, G=150**. The reproduction command
sets both values explicitly; `configs/muscle_times.json` retains the baseline
defaults M=10, G=500 used when no overrides are supplied.

```bash
python src/muscle_times.py check --workers 4
python src/muscle_times.py sweep --jobs 4 --workers 4 --publish --output ../results/C_setpoint/muscle_times_new
python src/muscle_times.py sweep --jobs 4 --workers 4 --publish --resume --output ../results/C_setpoint/muscle_times_new
python src/muscle_times.py train --population 45 --generations 150 --workers 4 --parent ../results/C_setpoint/reproduce/stage5/best_genome.json --output ../results/C_setpoint/reproduce_muscle_times
cmp ../results/C_setpoint/reproduce_muscle_times/best_genome.json genomes/07_muscle_times.json
```

The `train` command repeats the selected training using the newly reproduced
C parent. It requires that parent's full portable JSON to match the included
stage-5 genome. The `cmp` command checks byte-for-byte equality with `genomes/07_muscle_times.json`; success produces no output.
Increasing fitness reduced strict test success in this study; both measures
are retained below.

<!-- MUSCLE_TIMES_START -->
Status: **completed**.

Only four muscle time constants vary within 50–250 ms. Banks and fitness are unchanged.

Grid: M=[10, 15, 20, 25, 30, 35, 40, 45, 50]; G=[100, 150, 200, 250, 300, 350, 400, 450, 500]; seed=42; p=0.3.
The first individual is the original genome. Other individuals use Gaussian sigma_init=0.1 in normalized coordinates with reflection; the final quarter is uniform across the full domain.
Selection uses validation only; test is excluded. The selected training is repeated after the sweep.

Selected: **45 × 150**.

| Bank | Fitness before → after | Success before → after | Final RMSE, ° | F/E rates, Hz |
|---|---|---|---|---|
| training | 0.269164 → 0.310440 | 21/40 → 20/40 | 23.5975 | 23.31 / 22.74 |
| validation | 0.338189 → 0.397054 | 72/108 → 56/108 | 16.0971 | 26.75 / 25.50 |
| test | 0.379025 → 0.422109 | 278/408 → 246/408 | 10.7943 | 27.05 / 26.13 |

Times [tau_c F, tau_1 F, tau_c E, tau_1 E], ms: [71.50092775326833, 122.14767999226109, 77.93293503748332, 115.88111077855008].
Reproduction: **passed**, genomes and numerical arrays matched.
<!-- MUSCLE_TIMES_END -->

## Files produced by a run and status

Runs contain their input configuration, training settings, source hashes,
source snapshot, parent (when applicable), selected genome, bank metrics,
population checkpoints, RNG state and train/validation histories. These are
local outputs under `../results/C_setpoint/` and are not committed. Current stage
configs, selected genomes and compact figures are committed.

```bash
python -m json.tool ../results/C_setpoint/reproduce/status.json
python -m json.tool ../results/C_setpoint/reproduce/stage1/training/progress.json
```

To repeat the post-refactoring check documented in the project overview,
replace `reproduce` with a new output name. The check performed on 30 November
2026 uses `refactor_20261130`; its commands and outcome are recorded in the
main computational README. Reference checking never updates the reference
to make a mismatch pass.

## Post-refactoring reproduction, 30 November 2026

The complete selected C_setpoint chain was trained again in `../results/C_setpoint/refactor_20261130` using the commands above with a new output name. Stage reference checks, complete archived numerical arrays, non-time histories and portable genomes matched exactly. Each parent was produced again by the preceding stage. No reference or published genome was changed.

Stage 1 used four workers; stages 2–5 used twelve. The four-time-constant run was also repeated at M=45/G=150 with twelve workers, starting from the freshly reproduced stage-5 genome. Its genome and all numerical outputs matched the selected archive, including the 246/408 test success count.
