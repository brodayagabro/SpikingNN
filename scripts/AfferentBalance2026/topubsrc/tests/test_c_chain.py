"""C's cubic target commands, exact transfer, independent banks and repeatability."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

import numba
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
from C_setpoint.src import experiment as exp
from C_setpoint.src import sweep,verify,figures
from evolution import initial_population,reproduce
from genome import load_solution as load_balance
from model import evaluate_population,simulate


def test_layout_and_dependencies():
    assert {p.name for p in exp.ROOT.iterdir()}=={'README.md','configs','genomes','figures','src'}
    assert {p.name for p in (exp.ROOT/'configs').glob('*.json')}=={f'stage{s}.json' for s in exp.STAGES}|{'muscle_times.json'}
    assert {p.name for p in (exp.ROOT/'src').glob('*.py')}=={'experiment.py','sweep.py','verify.py','figures.py','muscle_times.py','parent_sweep.py'}
    for path in (exp.ROOT/'src').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node,ast.ImportFrom) and node.module:
                assert not node.module.startswith(('A_balance','B_balance','C_setpoint_balance','experiments'))
    for link in re.findall(r'\]\(([^)]+)\)',(exp.ROOT/'README.md').read_text()):
        # Documented local calculation artifacts are optional in a source checkout.
        if (SOURCE/'results').resolve() in (exp.ROOT/link).resolve().parents:
            continue
        assert (exp.ROOT/link).exists(),link


def test_exact_B_transfer_and_all_domains(tmp_path):
    source=exp.ROOT/'genomes'/exp.SOURCE_PARENT
    b,z=load_balance(source);path=tmp_path/'import.json'
    exp.import_parent(source,path)
    c,u=exp.load_solution(path)
    assert u[:46].tobytes()==z.tobytes()
    assert c.size==54 and c.decode(u)[0].tobytes()==b.decode(z)[0].tobytes()
    np.testing.assert_array_equal(c.decode(u)[1],np.zeros((2,4)))
    assert exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])[1].tobytes()==u.tobytes()
    for a,d in zip(b.controller.data['parameters'],c.controller.data['parameters']):
        for key in ('name','minimum','maximum','mutable','scale'):assert a.get(key)==d.get(key)
    case=np.array([0.,.1,-.2,-1.,0.])
    kw=dict(duration_s=.1,fitness_window_s=.05,stride=1)
    ma,ta=simulate(b.decode(z)[0],case,b.controller.mechanics,**kw)
    mb,tb=simulate(c.decode(u)[0],case,c.controller.mechanics,currents=c.currents(c.decode(u)[1],case[None])[0],**kw)
    assert ma.tobytes()==mb.tobytes() and ta.tobytes()==tb.tobytes()


def test_five_independent_banks_and_held_out_intermediate_targets():
    seed_sets=[]
    for stage in exp.STAGES:
        spec=exp.load_stage(stage);c=spec['configuration'];banks=exp.make_banks(c)
        h=stage*10;seed_sets.extend(c['simulation']['bank_seeds'].values())
        assert c['simulation']['initial_conditions']['angle_range_deg']==[-h,h]
        assert c['setpoint']['angle_scale_deg']==50
        sets=[]
        for name,count,targets_count in [('training',40,5),('validation',108,9),('test',408,17)]:
            cases=banks[name];assert cases.shape==(count,5)
            assert len(np.unique(cases[:,0]))==targets_count
            assert np.max(abs(cases[:,0]))==np.deg2rad(h)
            assert np.max(abs(cases[:,1]))<=np.deg2rad(h)
            assert np.max(abs(cases[:,2]))<=1
            assert np.all(cases[:,3]==-1) and np.all(cases[:,4]==0)
            sets.append(set(map(tuple,cases)))
        assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
        assert len(set(banks['test'][:,0])-set(banks['training'][:,0]))==12
        selected=figures.choose_test_cases(banks['test'])
        assert len(set(selected))==10 and 0. in banks['test'][selected,0]
        assert set(banks['test'][selected,0])>={-np.deg2rad(h),np.deg2rad(h)}
    assert len(set(seed_sets))==15


def test_cubic_depends_on_target_only_and_has_stage_independent_scale():
    c1=exp.make_genome(exp.load_stage(1)['configuration'])
    c5=exp.make_genome(exp.load_stage(5)['configuration'])
    coefficients=np.array([[1.,2.,3.,4.],[-2.,5.,-6.,7.]])
    cases=np.zeros((5,5));cases[:,0]=np.deg2rad([-50,-20,0,20,50])
    x=cases[:,0]/np.deg2rad(50)
    expected=np.column_stack([sum(row[k]*x**k for k in range(4)) for row in coefficients])
    actual=c1.currents(coefficients,cases)
    np.testing.assert_allclose(actual,expected,atol=1e-14)
    assert actual.tobytes()==c5.currents(coefficients,cases).tobytes()
    cases[:,1:]=np.random.default_rng(7).normal(size=(5,4))
    assert actual.tobytes()==c1.currents(coefficients,cases).tobytes()
    p,u=exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])
    assert exp.exact_center(c5,(p,u)).tobytes()==u.tobytes()


@pytest.mark.parametrize('key,value',[('degree',2),('angle_scale_deg',0),('coefficient_bound',float('nan'))])
def test_invalid_command_config_and_portable_payload(key,value):
    config=exp.load_stage(1)['configuration'];config['setpoint'][key]=value
    with pytest.raises(ValueError):exp.make_genome(config)
    genome,unit=exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])
    data=genome.payload(unit);data['physical'][-1]=1.
    with pytest.raises(ValueError,match='physical'):exp.load_solution(data)
    other=deepcopy(genome.controller.data);other['setpoint']['angle_scale_deg']=45
    with pytest.raises(ValueError,match='scale'):exp.exact_center(exp.make_genome(other),(genome,unit))


def test_population_constraints_and_initial_draws():
    genome,center=exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])
    rng=np.random.default_rng(42);population=initial_population(center,30,rng,sigma=.1)
    assert population[0].tobytes()==center.tobytes()
    for _ in range(3):
        decoded=[genome.decode(row) for row in population]
        p=np.array([v[0] for v in decoded]);coeff=np.array([v[1] for v in decoded])
        assert np.all((p[:,[16,23]]>=.02)&(p[:,[16,23]]<.1))
        assert np.all(p[:,[49,50]]<.1) and np.all(abs(coeff)<=1000)
        np.testing.assert_array_equal(p[:,[19,20,26,27]],np.tile([71,130,71,130],(30,1)))
        population=reproduce(population,rng.random(30),rng,.2,.3)


def test_serial_parallel_and_recorded_current_replay():
    genome,unit=exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])
    config=deepcopy(genome.controller.data);config['simulation']['fitness_window_s']=.05
    genome=exp.make_genome(config)
    pop=initial_population(unit,3,np.random.default_rng(42))
    cases=exp.make_banks(config)['test'][[0,200,407]]
    before=numba.get_num_threads()
    try:
        numba.set_num_threads(1);serial=evaluate_population(genome,pop,cases,.1)
        numba.set_num_threads(min(2,numba.config.NUMBA_NUM_THREADS));parallel=evaluate_population(genome,pop,cases,.1)
    finally:numba.set_num_threads(before)
    for a,b in zip(serial,parallel):assert a.tobytes()==b.tobytes()
    p,commands=genome.decode(pop[1]);currents=genome.currents(commands,cases)
    for i,case in enumerate(cases):
        m,_=simulate(p,case,genome.controller.mechanics,currents=currents[i],duration_s=.1,
                     fitness_window_s=.05,settle_angle_deg=5.,stride=1)
        assert serial[1][1,i].tobytes()==m.tobytes()


def test_grid_and_test_exclusion(tmp_path,monkeypatch):
    for stage in exp.STAGES:
        grid=sweep.grid(exp.load_stage(stage),1)
        assert len(grid)==81 and sum(r['settings']['population']*r['settings']['generations'] for r in grid)==729000
    rows=[dict(name='a',validation_fitness=.8,test_success=408),
          dict(name='b',validation_fitness=.9,test_success=0),dict(name='c',validation_fitness=.9,test_success=408)]
    assert sweep.select(rows)['name']=='b'
    monkeypatch.setattr(sweep.subprocess,'run',lambda *a,**kw:pytest.fail('Plan started a process'))
    plan=sweep.chain(tmp_path/'absent',workers=1,plan_only=True)
    assert len(plan['stages'])==5 and plan['order'][-1]=='isolated_full_chain_repeat'
    assert not (tmp_path/'absent').exists()


def test_small_search_repeat_and_corruption_detection(tmp_path):
    spec=exp.load_stage(1);spec['sweep']=dict(populations=[3],generations=[2]);spec['training']['workers']=1
    status=sweep.sweep(spec,tmp_path/'sweep',jobs=1,workers=1)
    selected=tmp_path/'sweep'/status['selected']['run']
    report=verify.repeat(selected,tmp_path/'repeat',workers=1)
    assert report['status']=='passed' and report['exact_arrays']>=30
    assert sweep.sweep(spec,tmp_path/'sweep',jobs=1,workers=1,resume=True)['selected']==status['selected']
    initial=exp.load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])[1]
    with np.load(selected/'training/initial_population.npz') as data:
        expected=initial_population(initial,3,np.random.default_rng(42),sigma=.1)
        assert data['normalized'].tobytes()==expected.tobytes()
    path=tmp_path/'repeat/test_metrics.npz'
    with np.load(path) as data:arrays={k:data[k] for k in data.files}
    arrays['metrics'][0,0]=np.nextafter(arrays['metrics'][0,0],np.inf);np.savez(path,**arrays)
    with pytest.raises(AssertionError,match='bytes'):verify.compare(selected,tmp_path/'repeat')
