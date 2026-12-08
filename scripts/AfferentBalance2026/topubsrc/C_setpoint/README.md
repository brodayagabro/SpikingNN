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
`src/parent_sweep.py` and `configs/parent_sweep/` define the independent
A/B-parent comparison described at the end of this document.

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

## Controlled comparison: 1000 versus 500 generations

<!-- BUDGET1000_START -->
The C3/C4/C5 runs are repeated with 1000 generations and the previously
selected populations 30/25/10. Each run starts from its original parent:
C3 from `03_angles20.json`, C4 from `04_angles30.json`, C5 from
`05_angles40.json`. These are three independent comparisons; a newly trained
C3 does not become the parent of this C4 comparison.

Seed=42, initial population construction, gene bounds, banks, fitness and
mutation settings are unchanged. The cosine mutation schedule spans the
new 1000-generation budget, so this is a fresh training run rather than
continuation of a checkpoint at generation 500. Validation retains the
original checkpoints and continues every 50 generations from 550 to 1000.
The best genome is selected by validation; test is used only for evaluation.
The original published genomes remain available unchanged.

From `C_setpoint`, after installing the shared requirements:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=8 NUMBA_NUM_THREADS=8
python src/experiment.py train --stage 3 --config configs/budget1000/stage3.json --parent genomes/03_angles20.json --workers 8 --output ../results/C_setpoint/budget1000_20261201/stage3
python src/experiment.py train --stage 4 --config configs/budget1000/stage4.json --parent genomes/04_angles30.json --workers 8 --output ../results/C_setpoint/budget1000_20261201/stage4
python src/experiment.py train --stage 5 --config configs/budget1000/stage5.json --parent genomes/05_angles40.json --workers 4 --output ../results/C_setpoint/budget1000_20261201/stage5
```

Each output contains `best_genome.json`, the selected training/validation/test
metrics, initial and final populations, all validation improvements, and
training histories. Comparison summaries are stored under
`../results/C_setpoint/budget1000_20261201/`; console logs are in `../log/`.

Runtime: C3/C4 use eight workers; C5 uses four. C3/C4 were restarted in
independent user services after the initial launcher stopped. Their partial
first attempts are retained under `interrupted/` for exact prefix checks.

Status: **completed and independently re-evaluated**. All three parents, initial populations, RNG states and banks matched the 500-generation references exactly. The restarted C3/C4 prefixes matched through generations 600/650.

| Stage | Population | Selected generation | Train fitness 500 → 1000 | Validation fitness 500 → 1000 | Test fitness 500 → 1000 | Test success 500 → 1000 |
|---|---:|---:|---|---|---|---|
| C3 | 30 | 950 | 0.712526 → 0.702826 | 0.762522 → 0.743250 | 0.597232 → 0.775649 | 399/408 → 402/408 |
| C4 | 25 | 950 | 0.448979 → 0.429697 | 0.534949 → 0.476540 | 0.455153 → 0.428126 | 317/408 → 232/408 |
| C5 | 10 | 30 | 0.269164 → 0.232746 | 0.338189 → 0.260272 | 0.379025 → 0.322666 | 278/408 → 234/408 |

| Stage | Test late RMSE, degrees 500 → 1000 | Mean F/E Hz 500 → 1000 | Maximum F/E Hz, 1000 | Both active 500 → 1000 |
|---|---|---|---|---|
| C3 | 1.9099 → 1.3220 | 24.83/27.49 → 30.16/29.80 | 40.5/37.0 | 407/408 → 408/408 |
| C4 | 3.2395 → 3.9144 | 25.68/30.23 → 27.82/31.33 | 31.5/42.5 | 405/408 → 404/408 |
| C5 | 11.6000 → 8.3724 | 25.40/27.47 → 26.10/30.32 | 35.0/48.0 | 365/408 → 397/408 |

In this seed-42 comparison, C3 improved on test fitness, success and late RMSE; both neurons fired in the fitness window in all 408 test episodes. Its validation fitness was slightly lower than the original run. C4/C5 lost test fitness and strict successes. C5 nevertheless reduced mean late RMSE and increased the count of episodes with activity in both neurons. More generations therefore did not improve every metric or every stage.

These are independent repeats from the original parents. The improved C3 was not passed to C4 in this comparison. The cosine schedule spans the new full budget; the experiment does not measure continuation of the old final population.

Portable copies of the three selected genomes:

- [C3, ±30°](genomes/budget1000/C3_angles30.json)
- [C4, ±40°](genomes/budget1000/C4_angles40.json)
- [C5, ±50°](genomes/budget1000/C5_angles50.json)

Local calculation artifacts (excluded from Git):

- [Complete comparison and commands](../results/C_setpoint/budget1000_20261201/README.md)
- [Aggregate CSV](../results/C_setpoint/budget1000_20261201/comparison.csv)
- [Per-target CSV](../results/C_setpoint/budget1000_20261201/target_comparison.csv)
- [Validation learning curves](../results/C_setpoint/budget1000_20261201/learning_comparison.png)
- [Full comparison and invariant checks](../results/C_setpoint/budget1000_20261201/comparison.json)

<!-- BUDGET1000_END -->

## Direct C3/C4/C5 learning from A and B

Status: **cancelled by request after 156/1026 completed trainings**, on
1 December 2026. Local outputs are retained in
`../results/C_setpoint/parent_sweep_20261201/`; no final top-five ranking was
produced. The service `c-parent-sweep-20261201.service` is stopped.
The protocol below describes that archived attempt. The later study with
neuromuscular w in [0, 0.02] was removed at the user's request on
3 December 2026, including its inputs, numerical results, logs and activity
figures. The original sequential chain and this earlier archive are retained.

This separate study compares six independent branches: A→C3, B→C3,
A→C4, B→C4, A→C5 and B→C5. C3/C4/C5 use target and initial-angle
ranges ±30°/±40°/±50°, respectively, and initial speed ±1 rad/s.
Every run starts directly from its A or B parent; no result is passed
between these three ranges. This is different from the five-stage chain.

Parents are the final selected ±50° A and B controllers, originally
`A_balance/genomes/03_angles50.json` and `B_balance/genomes/03_angles50.json`.
They are copied into `configs/parent_sweep/parents/`, alongside their C-format
representations. These local copies are sufficient to run the study after
removing the A/B directories. `manifest.json` records their hashes.

All 52 physical parent values are preserved byte for byte. Eight cubic
command coefficients start at zero. Both branches use the existing C
parameter bounds, including 0.02≤muscle w<0.1. A's two muscle weights
already lie inside this range; only their normalized representation changes.
There is no physical clipping. Muscle times remain fixed at 71/130 ms;
afferent weights remain bounded by ±50, N≤100 and crossed output weights<0.1.

Each of the six JSON files is a complete experiment definition. The grid
is **M=10,15,…,50** and **G=100,150,…,1000**: 171 independent trainings per
branch, **1026 total**, with 16,929,000 population-generations. GA seed=42,
per-coordinate mutation probability=0.3. The cosine mutation standard
deviation decreases from 0.20 to 0.015 over each run's own budget.

For every run, PCG64 is reset to seed 42. The initial population is generated
in normalized gene coordinates: Gaussian perturbations with σ_init=0.1
around the copied parent, reflected into [0,1]; row 0 is replaced by the
exact parent; the last floor(M/4) rows are independently uniform in [0,1].
Fixed genes do not enter this vector. The cubic coefficient perturbation
therefore has standard deviation 200 model units before reflection.
There is no reuse of final populations from another run.

The original stage-specific banks and bank seeds are unchanged:
40 train / 108 validation / 408 test episodes, with 5/9/17 target angles.
Fitness remains `v3_rate_quad` with λ=0.15, coactivation/rate weights
0.7/0.3 and frequency threshold/scale 50/25 Hz. No softer fitness is used
in this comparison.

The existing trainer selects its run winner by validation at generations
30, 60, 100, then every 50 generations and the final generation. After
all runs finish, each branch contributes its **five highest-validation
unique physical genomes among run winners**. Exact duplicates are removed;
ties follow the declared grid order. Test scores and plots do not determine
the selection. All selected genomes are independently evaluated again on
all three banks; the original A/B parents are also evaluated on these banks.

Run from `topubsrc` with the shared environment:

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2
python C_setpoint/src/parent_sweep.py plan
python C_setpoint/src/parent_sweep.py run \
  --jobs 8 --workers 2 \
  --output results/C_setpoint/parent_sweep_20261201 \
  --logs log/C_parent_sweep_20261201
```

Use a new output directory for a new study. Eight simultaneous runs with
two Numba workers each use up to 16 CPU threads. The launcher copies the
inputs and a frozen runtime into the output directory, then executes that
runtime. Later working-tree edits cannot change an active study.
Per-run logs go to `log/`; numerical outputs remain ignored by Git.

Status, restart after interruption, and final analysis:

```bash
python C_setpoint/src/parent_sweep.py status \
  --output results/C_setpoint/parent_sweep_20261201

python results/C_setpoint/parent_sweep_20261201/source/C_setpoint/src/parent_sweep.py run \
  --inputs results/C_setpoint/parent_sweep_20261201/inputs \
  --output results/C_setpoint/parent_sweep_20261201 \
  --jobs 8 --workers 2 --resume

python results/C_setpoint/parent_sweep_20261201/source/C_setpoint/src/parent_sweep.py analyze \
  --output results/C_setpoint/parent_sweep_20261201 --workers 2
```

Do not start a second launcher while one is running; a lock prevents it.
Resume verifies inputs and source hashes, keeps completed runs, and restarts
interrupted runs from their original parents. Final analysis runs automatically
after the full grid; the last command repeats analysis only. Add
`--partial --limit 1` for explicitly provisional plots while training continues.
The reported remaining time extrapolates completed population-generations;
early estimates are affected by compilation and unequal trajectory costs.

To prepare a different study from explicit parents, use a new input directory:

```bash
python C_setpoint/src/parent_sweep.py prepare \
  --parent-a A_balance/genomes/03_angles50.json \
  --parent-b B_balance/genomes/03_angles50.json \
  --inputs C_setpoint/configs/another_parent_study
```

Pass the same `--inputs` path to `plan` and `run`. Existing input directories
are never overwritten. An individual grid point can also be run directly:

```bash
python C_setpoint/src/experiment.py train --stage 3 \
  --config C_setpoint/configs/parent_sweep/A_C3.json \
  --parent C_setpoint/configs/parent_sweep/parents/A_initial_C.json \
  --population 30 --generations 500 --workers 2 \
  --output results/C_setpoint/direct_A_C3_M30_G500
```

The output contains `plan.json`, `inputs/`, `source/`, `status.json`,
`summary.csv` and six branch directories. Each grid point retains its
parent, initial population, RNG state, checkpoints, fitness histories,
winner and test metrics. `analysis/README.md` reports the final ranking;
`analysis/top5.json` stores all detailed summaries. For each of up to
30 selected genomes, `analysis/<branch>/rank01/` through `rank05/` contain
`genome.json`, `evaluation.json`, `oscillations.csv` and four figures.

Full test metrics use **all 408 episodes**. Additional dynamics diagnostics
use **51 predetermined conditions**: every one of the 17 test targets, with
low/middle/high initial-angle ranks. Figures show nine of these target
angles, including held-out intermediate targets. Conditions are chosen
before inspecting trajectories. Time series, late angle errors and phase
portraits distinguish centered oscillations from steady bias, drift and falls.
Reported angle/muscle cycle frequencies require at least three prominent
peaks; missing values mean no reliable estimate, not zero frequency.

The original strict criterion requires angle error≤5° and speed≤0.35 rad/s
continuously after 3 s. A centered ±3° sinusoid at 2 Hz exceeds this speed
threshold. The diagnostic separately counts surviving episodes with final-5-s
mean error within ±2°, P95 absolute error≤5° and absolute drift≤0.2°/s,
without a speed threshold. Its denominator is 51, not 408. These diagnostic
counts are not training fitness or replacement test successes. If small
centered oscillations explain failures, a subsequent controlled comparison
can test a tolerance-tube reward and separate bias/ripple terms. The present
sweep keeps the published reward and both neural penalties unchanged.

### Initial diagnostic snapshot, 1 December 2026

The first eight completed grid points were inspected separately from the
ongoing sweep. One provisional validation winner per branch was evaluated
again; all six came from M=10, G=100. These are **not** the final top-five
results and should not be used to judge the full grid.

| Parent → task | Train fitness | Validation fitness | Test fitness | Strict test success |
|---|---:|---:|---:|---:|
| A → C3 | 0.170053 | 0.185143 | 0.165827 | 95/408 |
| B → C3 | 0.291827 | 0.297381 | 0.290971 | 98/408 |
| A → C4 | 0.181751 | 0.168385 | 0.160201 | 48/408 |
| B → C4 | 0.197432 | 0.176047 | 0.164602 | 26/408 |
| A → C5 | 0.166655 | 0.086497 | 0.148861 | 24/408 |
| B → C5 | 0.191489 | 0.166509 | 0.153352 | 24/408 |

All six trajectory figures were visually reviewed. B→C3 has 11 of the
51 diagnostic episodes with small late bias/ripple that fail only the
strict speed criterion. Their mean errors are −0.37° to −1.71°, P95 ripple
about 0.70°–0.81°, and estimated angular cycle frequencies 6.5–8.3 Hz.
However, its negative targets still show large bias, and some positive
extreme-target trajectories fall. The initial C4/C5 winners retain zero
command coefficients and return near zero instead of the requested angle.
Softening the oscillation criterion alone would not resolve those failures.

Local snapshot: [metrics, genomes and figures](../results/C_setpoint/parent_sweep_20261201/analysis_partial_20261201T104124/README.md)
and [visual review](../results/C_setpoint/parent_sweep_20261201/analysis_partial_20261201T104124/REVIEW.md).
This snapshot is retained with the cancelled attempt.
