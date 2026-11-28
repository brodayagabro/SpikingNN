"""Repeat a B training from its saved parent, or check published numerical references."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from B_balance.src.experiment import (ROOT, GENOMES, read, load_stage, array_hash,
    history_hash, evaluate, train, verify_sources)
from genome import load_solution, write_json, file_hash


def require_equal(actual, expected, label):
    if actual != expected:
        raise AssertionError(f'Reproduction differs: {label}')


def reference(run):
    """Freeze scientific outputs after selection; this data never drives training."""
    run = Path(run)
    result = read(run/'result.json')
    _, unit = load_solution(run/'best_genome.json')
    ref = dict(normalized_sha256=array_hash(unit), genome_sha256=file_hash(run/'best_genome.json'),
        selected_generation=result['selected_generation'], selected_individual=result['selected_individual'],
        banks={}, metrics={}, populations={}, history_sha256=history_hash(run/'training/history.csv'),
        validation_history_sha256=history_hash(run/'training/validation_history.csv'),
        results={k:result[k] for k in ('training','validation','test')})
    with np.load(run/'training/cases.npz') as saved:
        ref['banks'] = {k:array_hash(saved[k]) for k in saved.files}
    for name in ('test_metrics.npz','selected_training.npz','training/selected_validation.npz'):
        with np.load(run/name) as saved:
            ref['metrics'][name] = array_hash(saved['metrics'])
    for name in ('initial_population.npz','final_population.npz'):
        with np.load(run/'training'/name) as saved:
            ref['populations'][name] = {k:array_hash(saved[k]) for k in ('normalized','rng_state')}
    return ref


def compare(first, second):
    """Require equal full genomes, all saved NPZ arrays, results and non-time histories."""
    first, second = Path(first), Path(second)
    for name in ('genome_cfg.json','result.json'):
        require_equal(read(first/name), read(second/name), name)
    settings = [read(root/'training.json') for root in (first,second)]
    for item in settings:item.pop('workers')
    require_equal(*settings, 'training settings')
    arrays = genomes = 0
    for pattern in ('*.npz','*genome.json','*history.csv'):
        paths = sorted(p.relative_to(first) for p in first.rglob(pattern))
        require_equal(paths, sorted(p.relative_to(second) for p in second.rglob(pattern)), pattern+' files')
        for path in paths:
            if pattern == '*.npz':
                with np.load(first/path) as a, np.load(second/path) as b:
                    require_equal(a.files,b.files,str(path))
                    for key in a.files:
                        require_equal(a[key].dtype,b[key].dtype,f'{path}/{key} dtype')
                        require_equal(a[key].shape,b[key].shape,f'{path}/{key} shape')
                        require_equal(a[key].tobytes(),b[key].tobytes(),f'{path}/{key} bytes')
                        arrays += 1
            elif pattern == '*genome.json':
                require_equal((first/path).read_bytes(),(second/path).read_bytes(),str(path));genomes += 1
            else:
                require_equal(history_hash(first/path),history_hash(second/path),str(path))
    return dict(status='passed',exact_genomes=genomes,exact_arrays=arrays,
                histories_identical_except_elapsed=True,best_genome_sha256=file_hash(second/'best_genome.json'))


def repeat(run, output, workers=None, *, progress=True):
    """Restart all generations from the ORIGINAL parent, never from the final winner."""
    run, output = Path(run), Path(output)
    provenance = read(run/'provenance.json')
    verify_sources(provenance['supplemental_code_sha256'])
    for name,key in [('genome_cfg.json','configuration_sha256'),('training.json','training_sha256'),
                     ('stage.json','stage_sha256'),('parent_genome.json','parent_sha256')]:
        require_equal(file_hash(run/name),provenance[key],name)
    spec = read(run/'stage.json')
    spec['configuration'] = read(run/'genome_cfg.json')
    spec['training'] = read(run/'training.json')
    if workers is not None:spec['training']['workers'] = workers
    train(spec,output,run/'parent_genome.json',progress=progress)
    result = compare(run,output)
    write_json(output/'reproducibility.json',result)
    return result


def verify(run, stage):
    run = Path(run)
    spec = load_stage(stage)
    if spec['reference'] is None:
        raise ValueError('No selected reference yet; complete the sweep and its repeat first')
    current = reference(run)
    require_equal(current,spec['reference'],'reference outputs')
    require_equal((run/'best_genome.json').read_bytes(),(ROOT/'genomes'/GENOMES[stage]).read_bytes(),'published genome')
    result = dict(status='passed',stage=stage,reference_identical=True,results=current['results'])
    write_json(run/'reproducibility.json',result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=Path,help='Compare one completed run to its published reference')
    group.add_argument('--repeat',type=Path,help='Repeat a selected training from its saved parent')
    group.add_argument('--chain',type=Path,help='Check both selected stages of a newly trained chain')
    group.add_argument('--genomes',action='store_true',help='Evaluate the two published B genomes')
    parser.add_argument('--stage',type=int,choices=(1,2))
    parser.add_argument('--output',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args(argv)
    if args.repeat:
        if args.output is None:parser.error('--repeat requires --output')
        result = repeat(args.repeat,args.output,args.workers)
    elif args.run:
        if args.stage is None:parser.error('--run requires --stage')
        result = verify(args.run,args.stage)
    elif args.chain:
        stages=[]
        for stage in (1,2):
            folder=args.chain/f'stage{stage}'
            if (folder/'repeat').is_dir():folder=folder/'repeat'
            stages.append(verify(folder,stage))
        first=args.chain/'stage1';second=args.chain/'stage2'
        if (first/'repeat').is_dir():first=first/'repeat'
        if (second/'repeat').is_dir():second=second/'repeat'
        require_equal((first/'best_genome.json').read_bytes(),(second/'parent_genome.json').read_bytes(),'fresh predecessor')
        result=dict(status='passed',stages=stages,parents_are_fresh_predecessors=True)
        write_json(args.chain/'reproducibility.json',result)
    else:
        stages=[]
        for stage in (1,2):
            spec=load_stage(stage)
            if spec['reference'] is None:raise ValueError(f'Stage {stage} has no selected reference yet')
            item=evaluate(spec,ROOT/'genomes'/GENOMES[stage],args.workers)
            for bank,expected in spec['reference']['results'].items():
                for key,value in expected.items():require_equal(item['banks'][bank][key],value,f'{stage}/{bank}/{key}')
            stages.append(item)
        result=dict(status='passed',stages=stages)
    print(json.dumps(result,indent=2))
    return result


if __name__ == '__main__':
    main()
