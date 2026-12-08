"""Check a completed stage/chain against its frozen scientific references.

References are in stage JSONs. No archived run directory is needed. Metadata
paths and configuration packaging may change; normalized genes, physical
genes, metrics, populations, RNG states and learning histories must not.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from A_balance.src.experiment import (ROOT, GENOMES, read, load_stage, array_hash,
    history_hash, evaluate)
from genome import load_solution, write_json


def require_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f'Reproduction differs: {label}')


def verify(run, stage):
    """Check exact numerical hashes from the selected, original calculation."""
    run = Path(run)
    spec = load_stage(stage)
    ref = spec['reference']
    actual_settings, expected_settings = read(run/'training.json'), dict(spec['training'])
    actual_settings.pop('workers'); expected_settings.pop('workers')
    require_equal(actual_settings, expected_settings, 'training settings')
    result = read(run/'result.json')
    genome, unit = load_solution(run/'best_genome.json')
    original, target = load_solution(ROOT/'genomes'/GENOMES[stage])
    require_equal(array_hash(unit), ref['normalized_sha256'], 'selected genome')
    np.testing.assert_array_equal(unit, target)
    np.testing.assert_array_equal(genome.decode(unit)[0], original.decode(target)[0])
    for name in ('selected_generation', 'selected_individual'):
        require_equal(result[name], ref[name], name)
    for bank, expected in ref['results'].items():
        require_equal(result[bank], expected, bank+' results')
    checked = 1
    with np.load(run/'training/cases.npz') as saved:
        for name, digest in ref['banks'].items():
            require_equal(array_hash(saved[name]), digest, name+' cases'); checked += 1
    for name, digest in ref['metrics'].items():
        with np.load(run/name) as saved:
            require_equal(array_hash(saved['metrics']), digest, name); checked += 1
    for name, arrays in ref['populations'].items():
        with np.load(run/'training'/name) as saved:
            for key, digest in arrays.items():
                require_equal(array_hash(saved[key]), digest, name+':'+key); checked += 1
    for filename, key in [('history.csv', 'history_sha256'), ('validation_history.csv', 'validation_history_sha256')]:
        require_equal(history_hash(run/'training'/filename), ref[key], filename)
    report = dict(status='passed', stage=stage, exact_array_hashes=checked,
        genome_coordinates_identical=True, history_identical_except_elapsed=True,
        results=ref['results'])
    write_json(run/'reproducibility.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path, help='One completed training directory')
    group.add_argument('--chain', type=Path, help='Directory containing stage1, stage2, stage3')
    group.add_argument('--genomes', action='store_true', help='Reevaluate the three bundled genomes')
    parser.add_argument('--stage', type=int, choices=(1, 2, 3))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    if args.run:
        if args.stage is None:
            parser.error('--run requires --stage')
        report = verify(args.run, args.stage)
    elif args.chain:
        stages = [verify(args.chain/f'stage{s}', s) for s in (1, 2, 3)]
        for stage in (2, 3):
            require_equal((args.chain/f'stage{stage}'/'parent_genome.json').read_bytes(),
                (args.chain/f'stage{stage-1}'/'best_genome.json').read_bytes(), 'fresh parent')
        report = dict(status='passed', stages=stages, parents_are_fresh_predecessors=True)
        write_json(args.chain/'reproducibility.json', report)
    else:
        stages = []
        for stage in (1, 2, 3):
            spec = load_stage(stage)
            result = evaluate(spec, ROOT/'genomes'/GENOMES[stage], args.workers)
            for bank, expected in spec['reference']['results'].items():
                for key, value in expected.items():
                    require_equal(result['banks'][bank][key], value, f'stage{stage}/{bank}/{key}')
            stages.append(result)
        report = dict(status='passed', stages=stages)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    main()
