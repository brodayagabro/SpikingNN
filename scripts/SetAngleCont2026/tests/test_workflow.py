"""Standalone training, exact repeats and a small hyperparameter grid."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from src import experiment as exp
from src.sweep import sweep


def small_config(tmp_path):
    spec=exp.read(exp.ROOT/'configs/experiment.json')
    spec['banks'].update(training_count=2,validation_count=2,test_count=2,hold_s=.001,ramp_s=.001)
    spec['training'].update(population=3,generations=2,validation_every=1)
    spec['sweep']=dict(populations=[3,4],generations=[2])
    path=tmp_path/'config.json';path.write_text(json.dumps(spec));return path


@pytest.mark.parametrize('mode',['command_only','joint'])
def test_training_and_exact_repeat(tmp_path,mode):
    config=small_config(tmp_path)
    result=exp.train(config,tmp_path/'run',workers=1,mode=mode)
    assert result['status']=='completed'
    audit=exp.repeat(tmp_path/'run',tmp_path/'repeat',workers=1)
    assert audit['status']=='passed' and audit['exact_arrays']>10
    cfg,_,_,_,data=exp.load_solution(tmp_path/'run/parent_genome.json');n=cfg.size
    if mode=='command_only':
        with np.load(tmp_path/'run/training/generation_002.npz') as saved:
            np.testing.assert_array_equal(saved['population'][:,:n],np.tile(data['normalized'][:n],(3,1)))


def test_small_sweep_selects_validation_and_repeats(tmp_path):
    config=small_config(tmp_path)
    plan=sweep(config,tmp_path/'absent',plan_only=True)
    assert len(plan['runs'])==2 and not (tmp_path/'absent').exists()
    result=sweep(config,tmp_path/'grid')
    assert result['status']=='completed' and result['completed']==2
    assert result['repeat']['status']=='passed'
    runs=[exp.read(tmp_path/f'grid/G2/N{n}/result.json') for n in (3,4)]
    assert result['selected']['validation_fitness']==max(r['validation_fitness'] for r in runs)
    assert sweep(config,tmp_path/'grid',resume=True)['selected']==result['selected']


def test_only_local_source_imports_and_portable_paths():
    import ast
    for path in (exp.ROOT/'src').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom):
                assert not (node.module or '').startswith(('scripts.','SpikingNN','AfferentBalance2026'))
    assert exp.resolve('genomes/slow_muscle.json').is_file()


def test_serial_and_parallel_evaluation_are_identical():
    spec,path,genome,unit,tau=exp.load_inputs(exp.ROOT/'configs/experiment.json')
    from src.trajectory import sine_case
    from src.evolution import reflect
    banks={'training':[sine_case(amplitude=5,period=.01,hold=.001,ramp=.001),
                       sine_case(amplitude=5,period=.02,initial_angle=2,hold=.001,ramp=.001)]}
    rng=np.random.default_rng(42)
    population=reflect(unit+rng.normal(0,.005,(3,len(unit))))
    with exp.Evaluator(genome,banks,workers=1) as serial:
        scores,metrics=serial.evaluate(population,'training',tau)
    with exp.Evaluator(genome,banks,workers=2) as parallel:
        other_scores,other_metrics=parallel.evaluate(population,'training',tau)
    assert scores.tobytes()==other_scores.tobytes()
    assert metrics.tobytes()==other_metrics.tobytes()
