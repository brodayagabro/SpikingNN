# AfferentBalance2026: neural control of a single-joint limb

This project studies neural control of a limb with one mechanical degree of
freedom, two antagonist muscles, two motor neurons, and Ia, II and Ib afferent
feedback. A genetic algorithm optimizes the controller. Sequential training
expands the initial-state or target-angle range and passes one selected
genome to the next stage.

The computational implementation uses NumPy and Numba on the CPU. It does not
require the SpikingNN package. Experiments A, B and C are included here;
trajectory tracking (D) is a separate project and is not a dependency.

## Directory map

Directories are shown to the second level. Generated directories may be empty
or absent in a fresh checkout. Git retains placeholders for `results` and `log`.

```text
AfferentBalance2026/
├── README.md                 Project overview
├── topubsrc/                 Standalone computational project
│   ├── A_balance/            Upright balance: ±8° → ±20° → ±50°
│   ├── B_balance/            Transfer from A with restricted muscle synapses
│   ├── C_setpoint/           Target-angle control: ±10° → … → ±50°
│   ├── tests/                Automated checks and immutable regression inputs
│   ├── results/              Local numerical runs and historical archives
│   ├── log/                  Local console logs
│   ├── requirements.txt      One environment for all Python workflows
│   ├── model.py              Numba dynamics, episode metrics and fitness
│   ├── genome.py             Genome schema and coordinate transforms
│   ├── genome_to_api.py      Export saved A/B/C genomes to SpikingNN API JSON
│   ├── evolution.py          Population construction and genetic optimization
│   ├── progress.py           Generation and sweep progress displays
│   ├── verify.py             Historical-run comparison utilities
│   ├── run.py                Legacy search utilities
│   ├── curriculum.py         Legacy curriculum utilities
│   ├── FITNESS.md            Detailed fitness specification
│   └── GENOMES.md            Inventory of current portable genomes
└── report/                   Russian scientific report and build sources
    ├── data/                 Compact snapshot for report regeneration
    ├── figures/              Generated report figures
    ├── tests/                Report consistency checks
    ├── pdf_build/            Generated typesetting intermediates
    ├── README.md             Report instructions, in Russian
    ├── REPORT.md             Main report, in Russian
    ├── report_template.md    Editable report text and equations
    ├── build_report.py       Tables, figures and Markdown generation
    └── build_pdf.py          PDF generation through Pandoc and LuaLaTeX
```

Each experiment has `configs/` for complete stage definitions, `genomes/`
for portable controllers, `src/` for commands and an activity notebook, and
`figures/` for compact illustrations. Its README describes the banks,
initial population, selection rules, results and exact commands.

## Experiments and reading order

| Experiment | Task and sequence | Documentation |
|---|---|---|
| A | Start from configured values; stabilize upright posture from ±8°, ±20°, ±50° | [A README](topubsrc/A_balance/README.md) |
| B | Import A; restrict muscle synaptic weights; train on ±20°, ±50° | [B README](topubsrc/B_balance/README.md) |
| C | Import B; learn cubic target-to-current commands on ±10°, ±20°, ±30°, ±40°, ±50° | [C README](topubsrc/C_setpoint/README.md) |
| C muscle times | Keep the final C controller fixed except four time constants; search 50–250 ms | [C README](topubsrc/C_setpoint/README.md) |

Start with [the computational README](topubsrc/README.md), then the relevant
experiment README. The [Russian report](report/README.md) summarizes the
scientific results. Fitness and strict task success are distinct measures;
an improvement in one does not imply an improvement in the other.

## Installation and first run

The verified environment is CPython 3.10.20 on Linux x86_64. Use a virtual or
Conda environment. There is one requirements file for training, evaluation,
notebooks, plotting and automated tests:

```bash
cd topubsrc
python -m pip install -r requirements.txt
python A_balance/src/experiment.py check --stage 1
python -m jupyter lab A_balance/src/activity.ipynb
```

Select the same Python environment as the notebook kernel. A notebook can
load a supplied genome and plot subsystem activity without training archives.

## Reproduction and data policy

The experiment READMEs distinguish `chain` (repeat the selected training
budgets) from `sweep` (repeat the full hyperparameter search). Each new output
directory must be unused. B and C contain local copies of their source
parents; within a chain, each stage uses the newly trained previous result.

Selected genome JSON files, stage configurations, small regression fixtures
and compact experiment figures remain in Git. Numerical populations, traces,
sweeps and console logs remain local under `topubsrc/results/` and
`topubsrc/log/`; only `.gitkeep` is tracked in these directories.

The former top-level JSON summaries are archived under
`topubsrc/results/legacy/metadata/`. The old `fresh_results` directory is now
`topubsrc/results/legacy/fresh_20261116/`. These are historical records, not
inputs to current training. Their original provenance paths are preserved.

The complete `topubsrc` directory can be moved or renamed while retaining its
internal layout. Scripts find shared code and inputs relative to their own
files. The external report's `--refresh` workflow expects the documented
sibling layout and retained numerical runs.

## Checks and report

From this project root, after installing `topubsrc/requirements.txt`:

```bash
python -m pytest -q topubsrc/tests
python -m unittest discover -s report/tests -v
python report/build_report.py
```

Report text remains in Russian. Ordinary report builds use the bundled
compact snapshot, without training archives. PDF generation additionally
requires Pandoc, LuaLaTeX and the fonts/packages listed in the report README.
These are system tools, not separate Python dependency profiles.
