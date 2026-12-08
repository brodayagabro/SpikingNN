"""Search the configured M x G grid for one stage and one explicit parent.

Each grid cell starts a new RNG and mutation schedule. The overall winner is
the first run with maximal validation fitness; test outcomes never select it.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from A_balance.src.experiment import ROOT, load_stage, read, exact_center
from evolution import make_genome, validate_search, write_csv
from genome import load_solution, file_hash, write_json
from progress import ProgressBar


def grid(spec, workers=None):
    """Return independent searches in fixed generation/population order."""
    rows = []
    for key in ('populations', 'generations'):
        axis = spec['sweep'][key]
        if not axis or len(set(axis)) != len(axis) or any(type(v) is not int for v in axis):
            raise ValueError(f'sweep.{key} must be a nonempty list of distinct integers')
    for generations in spec['sweep']['generations']:
        for population in spec['sweep']['populations']:
            settings = deepcopy(spec['training'])
            settings.update(population=population, generations=generations)
            if workers is not None:
                settings['workers'] = workers
            validate_search(settings)
            rows.append(dict(run=f'G{generations}/N{population}', settings=settings))
    return rows


def select(rows):
    """Stable validation-only selection; input order is the declared grid order."""
    return max(rows, key=lambda r: r['validation_fitness'])


def sweep(spec, output, parent=None, jobs=2, workers=None, plan_only=False, *, progress=True):
    if jobs < 1:
        raise ValueError('jobs must be positive')
    if (spec['stage'] == 1) != (parent is None):
        raise ValueError('Stage 1 is fresh; stages 2/3 require --parent')
    if parent is not None:
        parent = Path(parent).resolve()
        exact_center(make_genome(spec['configuration']), load_solution(parent))
    plan = grid(spec, workers)
    if plan_only:
        result = dict(stage=spec['stage'], searches=len(plan), jobs=jobs, runs=plan)
        print(json.dumps(result, indent=2))
        return result
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    (root/'logs').mkdir()
    write_json(root/'stage.json', spec)
    if parent is not None:
        shutil.copy2(parent, root/'parent_genome.json')
        parent = root/'parent_genome.json'
    write_json(root/'plan.json', dict(stage=spec['stage'], runs=plan, jobs=jobs,
               parent_sha256=file_hash(parent) if parent else None,
               selection='maximum validation fitness; stable grid order for ties'))
    completed = {}

    def launch(index, item):
        settings = item['settings']
        command = [sys.executable, str(ROOT/'src/experiment.py'), 'train',
            '--stage', str(spec['stage']), '--config', str(root/'stage.json'),
            '--population', str(settings['population']), '--generations', str(settings['generations']),
            '--workers', str(settings['workers']), '--output', str(root/item['run']), '--no-progress']
        if parent is not None:
            command += ['--parent', str(parent)]
        env = os.environ.copy()
        env.update(OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OMP_NUM_THREADS=str(settings['workers']), NUMBA_NUM_THREADS=str(settings['workers']))
        with (root/'logs'/f'{index:03d}.log').open('w') as stream:
            subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        result = read(root/item['run']/'result.json')
        return dict(run=item['run'], population=settings['population'], generations=settings['generations'],
            **{f'{bank}_{key}': result[bank][key] for bank in ('training', 'validation', 'test')
               for key in ('fitness', 'success', 'cases')})

    state = dict(status='running', completed=0, total=len(plan))
    write_json(root/'status.json', state)
    try:
        with ProgressBar(len(plan), f'A stage {spec["stage"]}: sweep runs', enabled=progress) as bar, \
                ThreadPoolExecutor(max_workers=jobs) as pool:
            futures = {pool.submit(launch, i, item): i for i, item in enumerate(plan)}
            for future in as_completed(futures):
                completed[futures[future]] = future.result()
                rows = [completed[i] for i in sorted(completed)]
                write_csv(root/'summary.csv', rows)
                state.update(completed=len(rows), best_so_far=select(rows))
                write_json(root/'status.json', state)
                bar.update(len(rows))
        winner = select([completed[i] for i in sorted(completed)])
        shutil.copy2(root/winner['run']/'best_genome.json', root/'best_genome.json')
        state.update(status='completed', selected=winner, test_used_for_selection=False)
    except BaseException as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        write_json(root/'status.json', state)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=int, choices=(1, 2, 3), required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--workers', type=int)
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--no-progress', action='store_true', help='Disable the overall sweep progress bar')
    args = parser.parse_args(argv)
    return sweep(load_stage(args.stage, args.config), args.output, args.parent,
                 args.jobs, args.workers, args.plan_only, progress=not args.no_progress)


if __name__ == '__main__':
    main()
