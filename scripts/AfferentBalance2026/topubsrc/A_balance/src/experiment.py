"""The three-stage A balance experiment: train, evaluate, or run the chain.

All stage-specific inputs are data in configs/stage{1,2,3}.json. The shared
Numba dynamics, genome codec and GA live in topubsrc; no other experiment
or archived training result is imported or read by training.
"""
import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zipfile

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent
sys.path.insert(0, str(SOURCE))
from evolution import (make_genome, run_training, train_phase, finish_run,
                       validate_search, write_csv)
from genome import file_hash, load_solution, write_json
from model import evaluate_population, balance_banks
from progress import generation_progress

GENOMES = ('00_initial.json', '01_small_angles.json', '02_angles20.json', '03_angles50.json')


def read(path):
    return json.loads(Path(path).read_text())


def array_hash(value):
    """Hash exact array bytes; scientific comparisons also check shape/dtype."""
    return hashlib.sha256(np.asarray(value).tobytes()).hexdigest()


def history_hash(path):
    """Ignore wall time, retain every other recorded history value and order."""
    with Path(path).open() as stream:
        rows = [{k: v for k, v in row.items() if k != 'elapsed_s'}
                for row in csv.DictReader(stream)]
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def load_stage(stage, path=None):
    """Load one complete, independent stage configuration."""
    if stage not in (1, 2, 3):
        raise ValueError('stage must be 1, 2 or 3')
    spec = read(path or ROOT/'configs'/f'stage{stage}.json')
    if spec['stage'] != stage:
        raise ValueError('Configuration stage does not match --stage')
    make_genome(spec['configuration'])
    # Loading a profile for replay must work on a smaller machine. Validate
    # the configured worker count's type/range here, and the executable CPU
    # limit in run_training after CLI overrides have been applied.
    settings = spec['training']
    if type(settings['workers']) is not int or settings['workers'] < 1:
        raise ValueError('workers must be a positive integer')
    validate_search({**settings, 'workers': min(settings['workers'], numba.config.NUMBA_NUM_THREADS)})
    make_banks(spec['configuration'])
    return spec


def uniform_kick_banks(settings):
    """PCG64 streams: angles, velocities, kick times, signs, magnitudes.

    Each bank has its own seed. Its second half receives one velocity kick;
    cases have columns target, angle, speed, kick time, kick magnitude (SI).
    The draw order is fixed to preserve the selected training trajectories.
    """
    seeds = settings['bank_seeds']
    if set(seeds) != {'training', 'validation', 'test'} or len(set(seeds.values())) != 3:
        raise ValueError('Three independent bank_seeds are required')
    domain = settings['initial_conditions']
    angle = np.asarray(domain['angle_range_deg'], dtype=float)
    speed = np.asarray(domain['speed_range_rad_s'], dtype=float)
    for bounds in (angle, speed):
        if bounds.shape != (2,) or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError('Invalid initial_conditions bounds')
    banks = {}
    for name in ('training', 'validation', 'test'):
        count = settings[f'{name}_count']
        if type(count) is not int or count < 1:
            raise ValueError('Positive integer bank counts required')
        rng = np.random.default_rng(seeds[name])
        cases = np.zeros((count, 5))
        cases[:, 1] = np.deg2rad(rng.uniform(*angle, count))
        cases[:, 2] = rng.uniform(*speed, count)
        cases[:, 3] = -1.
        kicked = count-count//2
        cases[count//2:, 3] = rng.uniform(4., 6., kicked)
        cases[count//2:, 4] = rng.choice([-1., 1.], kicked)*rng.uniform(.15, .3, kicked)
        banks[name] = cases
    return banks


def make_banks(config, kind='none'):
    """Generate the configured banks without reading trained genomes."""
    if kind != 'none' or config['experiment'] != 'A_balance':
        raise ValueError('A balance uses no external command currents')
    settings = config['simulation']
    protocol = settings.get('bank_protocol')
    # Older portable results remain replayable, without keeping their profiles.
    if protocol is None:
        return balance_banks(settings)
    if protocol not in ('uniform_kicks_v1', 'historical_small_uniform_kicks_v1', 'A_wide_uniform_kicks_v1'):
        raise ValueError(f'Unknown A bank protocol: {protocol}')
    return uniform_kick_banks(settings)


def exact_center(genome, saved):
    """Transfer normalized genes exactly; reject different search domains."""
    source, unit = saved
    for key in ('experiment', 'dt_ms', 'parameters', 'mechanics'):
        if source.controller.data[key] != genome.controller.data[key]:
            raise ValueError(f'Parent differs in {key}; no clipping is permitted')
    if (source.kind != genome.kind or source.size != genome.size or
            source.controller.mirror_symmetry != genome.controller.mirror_symmetry):
        raise ValueError('Parent has different coordinates')
    np.testing.assert_array_equal(source.decode(unit)[0], genome.decode(unit)[0])
    return unit.copy()


def source_hashes():
    paths = [SOURCE/name for name in ('model.py', 'genome.py', 'evolution.py', 'progress.py')]
    paths += sorted((ROOT/'src').glob('*.py'))
    return {str(p.relative_to(SOURCE)): file_hash(p) for p in paths}


def verify_sources(expected):
    for name, digest in expected.items():
        if file_hash(SOURCE/name) != digest:
            raise ValueError(f'Source changed during calculation: {name}')


def train(spec, output, parent=None, *, progress=True):
    """Train a fresh population; stages 2/3 require an explicitly supplied parent."""
    stage = spec['stage']
    if (stage == 1) != (parent is None):
        raise ValueError('Stage 1 starts from configuration; stages 2/3 require --parent')
    config, settings = deepcopy(spec['configuration']), deepcopy(spec['training'])
    saved = load_solution(parent) if parent is not None else None
    if saved is not None:
        exact_center(make_genome(config), saved)
    hashes = source_hashes()

    def runner(config, settings, output, bank_factory, saved):
        write_json(output/'stage.json', spec)
        provenance = read(output/'provenance.json')
        provenance.update(stage=stage, supplemental_code_sha256=hashes,
                          stage_sha256=file_hash(output/'stage.json'))
        lineage = None
        if saved is not None:
            shutil.copy2(parent, output/'parent_genome.json')
            lineage = dict(stage=stage, method='fine_tuning',
                parent_coordinate_sha256=array_hash(saved[1]), exact_normalized_parent=True,
                rng_reset=True, schedule_reset=True,
                training={k: v for k, v in settings.items() if k != 'workers'},
                initial_conditions=config['simulation']['initial_conditions'])
            provenance.update(parent_sha256=file_hash(parent), finetuning=lineage)
        write_json(output/'provenance.json', provenance)
        # A self-contained source snapshot, including the effective stage input.
        with zipfile.ZipFile(output/'source_snapshot.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
            for name in hashes:
                archive.write(SOURCE/name, name)
            archive.write(output/'stage.json', f'A_balance/configs/stage{stage}.json')
            archive.write(ROOT/'README.md', 'A_balance/README.md')
            archive.write(SOURCE/'requirements.txt', 'requirements.txt')
        genome = make_genome(config)
        banks = bank_factory(config)
        with generation_progress(output/'training/progress.json', settings['generations'],
                                 f'A stage {stage}: generations', enabled=progress):
            winner = train_phase(genome, banks, settings, output/'training',
                                 center=exact_center(genome, saved) if saved is not None else None)
        result = finish_run(genome, winner, banks, output)
        if lineage is not None:
            result['finetuning'] = lineage
            write_json(output/'finetuning.json', lineage)
            write_json(output/'result.json', result)
            for path in [output/'best_genome.json', output/'training/best_genome.json',
                         *sorted((output/'training/best_genomes').glob('*genome.json'))]:
                payload = read(path)
                payload['metadata']['finetuning'] = lineage
                write_json(path, payload)
            selection = read(output/'training/selection.json')
            selection['genome_sha256'] = file_hash(output/'training'/selection['genome'])
            write_json(output/'training/selection.json', selection)
            with (output/'training/best_history.csv').open() as stream:
                rows = list(csv.DictReader(stream))
            for row in rows:
                row['genome_sha256'] = file_hash(output/'training'/row['genome'])
            write_csv(output/'training/best_history.csv', rows)
        verify_sources(hashes)
        return result

    return run_training(config, settings, output, make_banks, saved=saved, runner=runner)


def evaluate(spec, path, workers=1):
    """Evaluate a frozen genome on all three banks; never perform selection."""
    genome = make_genome(spec['configuration'])
    unit = exact_center(genome, load_solution(path))
    numba.set_num_threads(workers)
    reports = {}
    for name, cases in make_banks(spec['configuration']).items():
        scores, metrics = evaluate_population(genome, unit[None], cases,
                                              spec['configuration']['simulation']['duration_s'])
        m = metrics[0]
        reports[name] = dict(fitness=float(scores[0]), success=int(m[:, 5].sum()),
            cases=len(cases), mean_late_rmse_deg=float(np.degrees(m[:, 7]).mean()),
            mean_late_rate_hz=m[:, 11:13].mean(axis=0).tolist(),
            both_active_late_cases=int(((m[:, 9] > 0) & (m[:, 10] > 0)).sum()))
    return dict(stage=spec['stage'], genome_sha256=file_hash(path), used_for_selection=False, banks=reports)


def chain(output, workers=None, *, progress=True):
    """Run three selected budgets in sequence, passing only newly learned parents."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', stages=[])
    write_json(output/'status.json', state)
    parent = None
    try:
        for stage in (1, 2, 3):
            spec = load_stage(stage)
            if workers is not None:
                spec['training']['workers'] = workers
            state['active_stage'] = stage
            write_json(output/'status.json', state)
            result = train(spec, output/f'stage{stage}', parent, progress=progress)
            parent = output/f'stage{stage}'/'best_genome.json'
            state['stages'].append(dict(stage=stage, result=result))
            write_json(output/'status.json', state)
        state.update(status='completed', active_stage=None)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(output/'status.json', state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    training = sub.add_parser('train', help='Train one stage from its configuration or an explicit parent')
    test = sub.add_parser('evaluate', help='Replay train/validation/test for a frozen genome')
    check = sub.add_parser('check', help='Validate a stage and show bank sizes')
    for p in (training, test, check):
        p.add_argument('--stage', type=int, choices=(1, 2, 3), required=True)
        p.add_argument('--config', type=Path, help='Alternative complete stage JSON')
    training.add_argument('--parent', type=Path)
    training.add_argument('--output', type=Path, required=True)
    training.add_argument('--no-progress', action='store_true', help='Disable the generation progress bar')
    for name in ('population', 'generations', 'workers'):
        training.add_argument('--'+name, type=int)
    test.add_argument('--genome', type=Path, required=True)
    test.add_argument('--workers', type=int, default=1)
    test.add_argument('--output', type=Path)
    full = sub.add_parser('chain', help='Run all three selected trainings, from scratch')
    full.add_argument('--output', type=Path, required=True)
    full.add_argument('--workers', type=int)
    full.add_argument('--no-progress', action='store_true', help='Disable progress bars')
    args = parser.parse_args(argv)
    if args.command == 'chain':
        return chain(args.output, args.workers, progress=not args.no_progress)
    spec = load_stage(args.stage, args.config)
    if args.command == 'train':
        for name in ('population', 'generations', 'workers'):
            if getattr(args, name) is not None:
                spec['training'][name] = getattr(args, name)
        return train(spec, args.output, args.parent, progress=not args.no_progress)
    if args.command == 'evaluate':
        result = evaluate(spec, args.genome, args.workers)
        if args.output:
            write_json(args.output, result)
    else:
        result = dict(stage=args.stage, free_genes=make_genome(spec['configuration']).size,
                      training=spec['training'], banks={k: len(v) for k, v in make_banks(spec['configuration']).items()})
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
