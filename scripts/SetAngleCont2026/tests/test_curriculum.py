"""Transfers, bank independence, activity counters and deterministic new D training."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import pytest
from src import experiment as exp
from src import curriculum
from src.genome import load_solution,file_hash
from src.transfer import convert
from src.trajectory import trajectory_banks,replay,measure_tracking_trace,sine_case,sine_reference
from src.evolution import initial_population,fitness
from src.fitness import fitness_parameters,FITNESS_VERSION
from src.controller import AngleController

ROOT=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('branch',['A','B','C'])
def test_transfer_preserves_physical_genes_and_domains(tmp_path,branch):
    source=ROOT/'genomes'/f'from_{branch}'/f'source_{branch}.json'
    original=json.loads(source.read_text());dest=tmp_path/'d.json'
    audit=convert(source,dest);cfg,p,c,tau,data=load_solution(dest)
    assert p.tobytes()==np.asarray(original['physical'][:52]).tobytes()
    assert cfg.data['parameters']==original['configuration']['parameters']
    assert tau==0 and data['configuration']['trajectory']['angle_limit_deg']==50
    assert np.array_equal(p[[19,20,26,27]],[71,130,71,130])
    assert np.all(p[[49,50]]<.1)
    assert audit['maximum_command_roundoff']<2e-12
    assert file_hash(source)==audit['source_sha256']
    if branch!='C':np.testing.assert_array_equal(c,np.zeros((2,4)))
    controller=AngleController(dest,target_angle_deg=50)
    assert controller.target_angle_deg==50
    with pytest.raises(ValueError):controller.target_angle_deg=50.1


def test_identical_frequency_banks_and_exact_search_grid():
    expected=[.1,.2,.5,1,2,3,5]
    for stage in range(1,6):
        banks=[]
        for branch in curriculum.BRANCHES:
            spec=exp.read(curriculum.config_path(branch,stage))
            assert spec['sweep']==dict(populations=[10,30,50],generations=[100,300,500])
            banks.append(trajectory_banks(spec['banks']))
        assert banks[0]==banks[1]==banks[2]
        for name,count in [('training',14),('validation',14),('test',28)]:
            cases=banks[0][name];assert len(cases)==count
            assert sorted(set(1/s['period_s'] for s in cases))==expected
            for s in cases:
                assert s['amplitude_deg']==10*stage
                window=s['duration_s']-s['scoring_start_s']
                assert window>=4 and window>=2*s['period_s']-1e-12
                assert s['scoring_start_s']==6
        encoded=[set(tuple(sorted(s.items())) for s in cases) for cases in banks[0].values()]
        assert all(not a&b for i,a in enumerate(encoded) for b in encoded[i+1:])
    plan=curriculum.plan(curriculum.BRANCHES)
    assert plan['total_searches']==135 and plan['winner_repeats']==15
    ref=sine_reference(banks[0]['training'][-1])
    assert np.max(abs(ref[:,0]))<=np.deg2rad(50)+1e-15


def test_thirteen_metrics_keep_dynamics_and_count_all_spikes():
    cfg,p,c,tau,_=load_solution(ROOT/'genomes/from_B/00_initial_D.json')
    spec=sine_case(amplitude=10,period=.1,hold=.001,ramp=.001,scoring_start_s=.002,angle_limit_deg=50)
    old=replay(p,c,cfg.mechanics,spec,tau_s=tau,stride=1)
    new=replay(p,c,cfg.mechanics,spec,tau_s=tau,stride=1,activity=True)
    thin=replay(p,c,cfg.mechanics,spec,tau_s=tau,stride=100,activity=True)
    assert old['trace'].tobytes()==new['trace'].tobytes()
    assert old['metrics'].tobytes()==new['metrics'][:9].tobytes()
    assert thin['metrics'].tobytes()==new['metrics'].tobytes()
    independent=measure_tracking_trace(new['trace'],new['reference'],spec,activity=True)
    np.testing.assert_array_equal(new['metrics'][9:],independent[9:])
    np.testing.assert_allclose(new['metrics'][:9],independent[:9],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(new['metrics'][11:],new['metrics'][9:11]/.2)


def test_penalties_and_legacy_objective():
    p=fitness_parameters({});m=np.zeros((3,13));m[:,0]=1;m[:,9:]=[40,40,20,20]
    assert fitness(m,p)==1.
    m[:,9:]=[100,0,100,0];assert fitness(m,p)==pytest.approx(.85)
    assert fitness(m,dict(p,lam=0))==fitness(m[:,:9])
    m[0,0]=-2;assert fitness(m,p)==-2.


def test_new_training_initial_population_and_exact_repeat(tmp_path):
    spec=exp.read(curriculum.config_path('B',1))
    spec['source_genome']=str(ROOT/'genomes/from_B/00_initial_D.json')
    spec['banks'].update(frequencies_hz=[5],hold_s=.001,ramp_s=.001,min_scoring_s=.01,
                         replicates=dict(training=2,validation=2,test=2))
    spec['training'].update(population=3,generations=2,validation_every=1)
    config=tmp_path/'config.json';config.write_text(json.dumps(spec))
    result=exp.train(config,tmp_path/'run',workers=1)
    assert result['fitness_version']==FITNESS_VERSION
    assert result['fitness_protocol']['f_cap']==50 and result['fitness_protocol']['f_scale']==25
    cfg,p,c,tau,parent=load_solution(spec['source_genome'])
    expected=initial_population(np.asarray(parent['normalized']),3,np.random.default_rng(42))
    with np.load(tmp_path/'run/training/initial_population.npz') as saved:
        assert saved['population'].tobytes()==expected.tobytes()
    with np.load(tmp_path/'run/test_metrics.npz') as saved:assert saved['metrics'].shape==(2,13)
    assert exp.repeat(tmp_path/'run',tmp_path/'repeat',workers=2)['status']=='passed'


def test_chain_transfers_the_fresh_winner(tmp_path,monkeypatch):
    calls=[]
    def fake_sweep(config,root,parent,*args,**kw):
        if calls:assert Path(parent)==calls[-1]/'best_genome.json'
        else:assert Path(parent)==ROOT/'genomes/from_A/00_initial_D.json'
        root.mkdir();(root/'repeat').mkdir()
        (root/'best_genome.json').write_bytes(Path(parent).read_bytes())
        (root/'repeat/result.json').write_text(json.dumps(dict(banks={})))
        calls.append(root)
        return dict(status='completed',selected={},repeat=dict(status='passed'))
    monkeypatch.setattr(curriculum,'sweep',fake_sweep)
    result=curriculum.branch_run('A',tmp_path/'chain',jobs=1,workers=1,resume=False,publish=False)
    assert result['status']=='completed' and len(calls)==5
    assert [s['amplitude_deg'] for s in result['stages']]==[10,20,30,40,50]
