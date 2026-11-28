"""Public B chain: exact A transfer, bounded search, selection and full replay."""
import ast
from copy import deepcopy
from pathlib import Path
import re
import sys

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0, str(SOURCE))
from B_balance.src import experiment as exp
from B_balance.src import sweep
from B_balance.src.verify import compare, repeat
from evolution import make_genome, initial_population, reproduce
from genome import load_solution
from model import simulate


def test_public_layout_and_no_other_experiment_imports():
    assert {p.name for p in exp.ROOT.iterdir()} == {'README.md','configs','genomes','figures','src'}
    assert {p.name for p in (exp.ROOT/'configs').iterdir()} == {'stage1.json','stage2.json'}
    assert {p.name for p in (exp.ROOT/'src').glob('*.py')} == {'experiment.py','sweep.py','verify.py','figures.py'}
    for path in (exp.ROOT/'src').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(('A_balance', 'C_setpoint_balance', 'experiments'))
    for link in re.findall(r'\]\(([^)]+)\)', (exp.ROOT/'README.md').read_text()):
        assert (exp.ROOT/link).exists(), link


def test_domains_match_copied_A_except_neuromuscular_synapses():
    source, unit = load_solution(exp.ROOT/'genomes'/exp.SOURCE_PARENT)
    spec = exp.load_stage(1)
    genome = make_genome(spec['configuration'])
    np.testing.assert_array_equal(source.controller.free, genome.controller.free)
    assert genome.size == 46
    assert source.controller.data['mechanics'] == spec['configuration']['mechanics']
    for index, (a,b) in enumerate(zip(source.controller.data['parameters'],spec['configuration']['parameters'])):
        for key in ('name','mutable','scale','minimum','maximum'):
            if index in (16,23) and key in ('minimum','maximum'):continue
            assert a.get(key) == b.get(key), (index,key)
        assert b['value'] == source.decode(unit)[0][index]
    for index in (16,23):
        assert spec['configuration']['parameters'][index]['minimum'] == .02
        assert spec['configuration']['parameters'][index]['maximum'] == np.nextafter(.1,0.)
    assert spec['configuration']['fitness'] == source.controller.data['fitness']
    assert 'max_firing_rate_hz' not in spec['configuration']['simulation']


def test_import_preserves_physical_values_and_trajectory_exactly(tmp_path):
    source = exp.ROOT/'genomes'/exp.SOURCE_PARENT
    path = tmp_path/'imported.json'
    exp.import_parent(source,path)
    a,x = load_solution(source);b,y = load_solution(path)
    pa,pb = a.decode(x)[0],b.decode(y)[0]
    assert pa.tobytes() == pb.tobytes()
    expected = load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])[1]
    assert y.tobytes() == expected.tobytes()
    changed = exp.read(path)['metadata']['changed_normalized_coordinates']
    assert changed == [16,21]
    assert np.array_equal(x[np.delete(np.arange(len(x)),changed)],y[np.delete(np.arange(len(y)),changed)])
    case = exp.make_banks(exp.load_stage(1)['configuration'])['test'][0]
    ma,ta = simulate(pa,case,a.controller.mechanics,duration_s=10.,stride=100)
    mb,tb = simulate(pb,case,b.controller.mechanics,duration_s=10.,stride=100)
    assert ma.tobytes() == mb.tobytes() and ta.tobytes() == tb.tobytes()
    spec = exp.load_stage(1)
    spec['configuration']['parameters'][16]['minimum'] = .05
    spec['configuration']['parameters'][16]['value'] = .05
    with pytest.raises(ValueError):exp.import_parent(source,tmp_path/'clipped.json',spec)
    assert not (tmp_path/'clipped.json').exists()


def test_banks_and_population_keep_B_protocol_and_A_bounds():
    for stage, angle in ((1,20),(2,50)):
        spec = exp.load_stage(stage)
        banks = exp.make_banks(spec['configuration'])
        for name,count in [('training',24),('validation',48),('test',96)]:
            cases = banks[name]
            assert cases.shape == (count,5)
            assert np.max(abs(cases[:,1])) <= np.deg2rad(angle)
            assert np.max(abs(cases[:,2])) <= 1.
            assert np.all(cases[:,3] == -1.) and np.all(cases[:,4] == 0.)
        genome=make_genome(spec['configuration'])
        center=exp.exact_center(genome,load_solution(exp.ROOT/'genomes'/exp.GENOMES[0]))
        rng=np.random.default_rng(42)
        population=initial_population(center,50,rng,sigma=.1)
        assert population[0].tobytes() == center.tobytes()
        for _ in range(3):
            physical=np.array([genome.decode(row)[0] for row in population])
            assert np.all((physical[:,[16,23]] >= .02) & (physical[:,[16,23]] < .1))
            assert np.all((physical[:,[49,50]] >= 0) & (physical[:,[49,50]] < .1))
            np.testing.assert_array_equal(physical[:,[19,20,26,27]],np.tile([71,130,71,130],(50,1)))
            population=reproduce(population,rng.random(50),rng,.2,.3)
    a,b=[exp.load_stage(s)['configuration']['simulation'] for s in (1,2)]
    assert a['bank_seeds'] != b['bank_seeds']


def test_grid_validation_only_and_parent_required(tmp_path,monkeypatch):
    for stage in (1,2):
        plan=sweep.grid(exp.load_stage(stage),1)
        assert len(plan)==81 and len({r['run'] for r in plan})==81
        assert sum(r['settings']['population']*r['settings']['generations'] for r in plan)==729000
        assert {(r['settings']['population'],r['settings']['generations']) for r in plan} == {
            (n,g) for n in range(10,51,5) for g in range(100,501,50)}
        with pytest.raises(ValueError,match='require'):exp.train(exp.load_stage(stage),tmp_path/'absent')
    rows=[dict(validation_fitness=.8,test_success=96,name='a'),
          dict(validation_fitness=.9,test_success=0,name='b'),
          dict(validation_fitness=.9,test_success=96,name='c')]
    assert sweep.select(rows)['name']=='b'
    monkeypatch.setattr(sweep.subprocess,'run',lambda *a,**kw:pytest.fail('Plan started training'))
    report=sweep.chain(tmp_path/'absent',workers=1,plan_only=True)
    assert report['order']==['sweep20','repeat20','sweep50','repeat50'] and not (tmp_path/'absent').exists()


def test_small_sweep_repeats_and_uses_fresh_parent(tmp_path, capsys):
    spec=exp.load_stage(1);spec['sweep']=dict(populations=[3,4],generations=[2])
    spec['training']['workers']=1
    root=tmp_path/'sweep'
    report=sweep.sweep(spec,root,jobs=1,workers=1)
    selected=root/report['selected']['run']
    audit=repeat(selected,tmp_path/'repeat',workers=1)
    assert audit['status']=='passed' and audit['exact_arrays']>20
    progress=capsys.readouterr().err
    assert 'sweep runs' in progress and '0/2' in progress and '2/2' in progress
    assert ': generations [' in progress
    for log in (root/'logs').glob('*.log'):
        assert ': generations [' not in log.read_text()
    resumed=sweep.sweep(spec,root,jobs=1,workers=1,resume=True)
    assert resumed['selected']==report['selected']
    progress=capsys.readouterr().err
    assert '2/2' in progress and '0/2' not in progress
    second=exp.load_stage(2);second['training'].update(population=3,generations=2,workers=1)
    parent=tmp_path/'repeat/best_genome.json'
    exp.train(second,tmp_path/'stage2',parent)
    assert (tmp_path/'stage2/parent_genome.json').read_bytes()==parent.read_bytes()
    assert repeat(tmp_path/'stage2',tmp_path/'repeat2',workers=1)['status']=='passed'
    path=tmp_path/'repeat2/test_metrics.npz'
    with np.load(path) as data:arrays={key:data[key] for key in data.files}
    arrays['metrics'][0,0]=np.nextafter(arrays['metrics'][0,0],np.inf)
    np.savez(path,**arrays)
    with pytest.raises(AssertionError,match='bytes'):compare(tmp_path/'stage2',tmp_path/'repeat2')
