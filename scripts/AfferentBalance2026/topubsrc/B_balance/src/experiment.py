"""B balance: import the A controller, then fine-tune at +/-20 and +/-50 deg.

All stage-specific inputs are data in configs/stage{1,2}.json. The shared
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

GENOMES = ('01_initial_B.json', '02_angles20.json', '03_angles50.json')
SOURCE_PARENT = '00_A_parent.json'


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
    if stage not in (1, 2):
        raise ValueError('stage must be 1 or 2')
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


def make_banks(config, kind='none'):
    """B's independent Latin hypercubes, training anchors, and no kicks."""
    if kind != 'none' or config['experiment'] != 'B_balance':
        raise ValueError('B balance uses no external command currents')
    settings = config['simulation']
    protocol = settings.get('bank_protocol')
    if protocol not in (None, 'lhs_balance_v1'):
        raise ValueError(f'Unknown B bank protocol: {protocol}')
    return balance_banks(settings)


def import_parent(source, output, spec=None):
    """Change the two w coordinate scales while preserving all 52 physical genes.

    No clipping, muscle rescaling or untrained reset is permitted. All other
    coordinate domains and the mechanics must match the A source. Copy the
    remaining normalized coordinates exactly; nearby floating point candidates
    compensate for exp/log representation when a changed scale needs it.
    """
    spec = load_stage(1) if spec is None else spec
    old, unit = load_solution(source)
    genome = make_genome(spec['configuration'])
    if old.controller.data['experiment'] != 'A_balance' or old.kind != 'none':
        raise ValueError('Import requires a portable A balance controller')
    if old.controller.data['mechanics'] != genome.controller.data['mechanics']:
        raise ValueError('A/B mechanics differ')
    if not np.array_equal(old.controller.free, genome.controller.free):
        raise ValueError('A/B mutable coordinates differ')
    for i, (a, b) in enumerate(zip(old.controller.data['parameters'], genome.controller.data['parameters'])):
        keys = ('name', 'mutable', 'scale') if i in (16, 23) else ('name', 'mutable', 'scale', 'minimum', 'maximum')
        if any(a.get(k) != b.get(k) for k in keys):
            raise ValueError(f'Unexpected A/B domain change: {a["name"]}')
    physical = old.decode(unit)[0]
    encoded = genome.controller.encode(physical)  # Reject any out-of-domain value.
    converted = unit.copy()
    for i in (16, 23):
        j = int(np.flatnonzero(genome.controller.free == i)[0])
        candidate = encoded[j]
        alternatives = [candidate]
        left = right = candidate
        for _ in range(32):
            left, right = np.nextafter(left, 0.), np.nextafter(right, 1.)
            alternatives.extend((left, right))
        for candidate in alternatives:
            converted[j] = candidate
            if genome.decode(converted)[0][i] == physical[i]:
                break
        else:
            raise ValueError(f'Cannot preserve physical {genome.controller.data["parameters"][i]["name"]} exactly')
    if genome.decode(converted)[0].tobytes() != physical.tobytes():
        raise AssertionError('Physical genes changed during A-to-B import')
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    genome.save(output, converted, stage=0, origin='A final controller, exact physical transfer',
        source_sha256=file_hash(source), physical_sha256=array_hash(physical),
        physical_genes_byte_identical=True,
        changed_normalized_coordinates=[int(np.flatnonzero(genome.controller.free == i)[0]) for i in (16, 23)],
        changed_coordinate_fields=['muscles.flexor.w', 'muscles.extensor.w'])
    return dict(status='imported', physical_genes_byte_identical=True,
                source_sha256=file_hash(source), imported_sha256=file_hash(output))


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
    """Start a new population around the explicit B parent; reset RNG/schedule."""
    stage = spec['stage']
    if parent is None:
        raise ValueError('Both B stages require --parent; use import-parent for the A source')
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
            archive.write(output/'stage.json', f'B_balance/configs/stage{stage}.json')
            archive.write(ROOT/'README.md', 'B_balance/README.md')
            archive.write(SOURCE/'requirements.txt', 'requirements.txt')
        genome = make_genome(config)
        banks = bank_factory(config)
        with generation_progress(output/'training/progress.json', settings['generations'],
                                 f'B stage {stage}: generations', enabled=progress):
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


def chain(output, workers=None, parent=None, *, progress=True):
    """Repeat the two selected budgets, passing the freshly learned stage-1 parent."""
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', stages=[])
    write_json(output/'status.json', state)
    parent = Path(parent) if parent else ROOT/'genomes'/GENOMES[0]
    try:
        for stage in (1, 2):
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
    training = sub.add_parser('train', help='Fine-tune one stage from an explicit parent')
    test = sub.add_parser('evaluate', help='Replay train/validation/test for a frozen genome')
    check = sub.add_parser('check', help='Validate a stage and show bank sizes')
    for p in (training, test, check):
        p.add_argument('--stage', type=int, choices=(1, 2), required=True)
        p.add_argument('--config', type=Path, help='Alternative complete stage JSON')
    training.add_argument('--parent', type=Path, required=True)
    training.add_argument('--output', type=Path, required=True)
    training.add_argument('--no-progress', action='store_true', help='Disable the generation progress bar')
    for name in ('population', 'generations', 'workers'):
        training.add_argument('--'+name, type=int)
    test.add_argument('--genome', type=Path, required=True)
    test.add_argument('--workers', type=int, default=1)
    test.add_argument('--output', type=Path)
    full = sub.add_parser('chain', help='Run the two selected fine-tuning budgets')
    full.add_argument('--output', type=Path, required=True)
    full.add_argument('--workers', type=int)
    full.add_argument('--parent', type=Path)
    full.add_argument('--no-progress', action='store_true', help='Disable progress bars')
    imported = sub.add_parser('import-parent', help='Import A with exact physical genes and B w bounds')
    imported.add_argument('--source', type=Path, default=ROOT/'genomes'/SOURCE_PARENT)
    imported.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'import-parent':
        result = import_parent(args.source, args.output)
        print(json.dumps(result, indent=2))
        return result
    if args.command == 'chain':
        return chain(args.output, args.workers, args.parent, progress=not args.no_progress)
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
