"""Configurable strict angular half-width and the afferent ±50 experiment."""
import json
from pathlib import Path
import sys

import numba
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
import model
import evolution
import run
from genome import load_solution, write_json
from A_balance.src.experiment import make_banks

PROFILE=SOURCE/'tests/fixtures/regression/afferent50_window10'


def configuration():
    return json.loads((PROFILE/'genome_cfg.json').read_text())


@pytest.mark.parametrize('value',[0,-1,90,100,np.nan,np.inf,-np.inf,True,'5',None])
def test_invalid_settle_angles(value):
    with pytest.raises(ValueError,match='settle_angle_deg'):
        model.validate_settle_angle(value)


def test_five_degree_half_width_changes_only_success_and_settling():
    g=evolution.make_genome(configuration());p,_=g.decode(evolution.seed_coordinates(g))
    case=np.array([0,np.deg2rad(4.),0,-1,0])
    args=dict(duration_s=.01,fitness_window_s=.005,stride=1)
    old,trace=model.simulate(p,case,g.controller.mechanics,**args)
    same,same_trace=model.simulate(p,case,g.controller.mechanics,settle_angle_deg=3.,**args)
    new,new_trace=model.simulate(p,case,g.controller.mechanics,settle_angle_deg=5.,**args)
    np.testing.assert_array_equal(old,same)
    np.testing.assert_array_equal(trace,same_trace)
    np.testing.assert_array_equal(trace,new_trace)
    keep=[i for i in range(13) if i not in (0,5,6)]
    np.testing.assert_array_equal(old[keep],new[keep])
    assert old[5]==0 and new[5]==1
    assert old[6]==.01 and new[6]==0
    assert new[0]-old[0]==pytest.approx(.15,abs=1e-15)
    independently=model.measure_trace(new_trace[1:],duration_s=.01,fitness_window_s=.005,
                                      initial_theta=case[1],settle_angle_deg=5.)
    np.testing.assert_allclose(new,independently,atol=1e-12,rtol=1e-12)


@pytest.mark.parametrize('angle,omega,success',[(5.,0.,1.),(-5.,0.,1.),(5.000001,0.,0.),
                                               (-5.000001,0.,0.),(0.,.350001,0.)])
def test_boundary_is_inclusive_and_speed_limit_is_unchanged(angle,omega,success):
    trace=np.zeros((100,len(model.TRACE_COLUMNS)))
    trace[:,0]=np.arange(1,101)/10000
    trace[:,1]=np.deg2rad(angle);trace[:,2]=omega
    m=model.measure_trace(trace,duration_s=.01,fitness_window_s=.005,settle_angle_deg=5.)
    assert m[5]==success


def test_profile_changes_only_afferents_and_strict_tolerance():
    old=json.loads((SOURCE/'tests/fixtures/regression/fixed_tau_71_130_n100/genome_cfg.json').read_text())
    new=configuration()
    assert new['simulation']==dict(old['simulation'],settle_angle_deg=5.)
    assert {k:v for k,v in old.items() if k not in ('simulation','parameters')}=={
        k:v for k,v in new.items() if k not in ('simulation','parameters')}
    for i,(a,b) in enumerate(zip(old['parameters'],new['parameters'])):
        assert b==(dict(a,minimum=-50.,maximum=50.,value=.1*np.sign(a['value'])) if 30<=i<42 else a)
    expected=np.array([[-.1,-.1,-.1,.1,.1,0],[.1,.1,0,-.1,-.1,-.1]])
    g=evolution.make_genome(new);assert g.size==46
    np.testing.assert_array_equal(g.controller.initial_physical[30:42].reshape(2,6),expected)
    np.testing.assert_allclose(g.decode(evolution.seed_coordinates(g))[0][30:42].reshape(2,6),expected,atol=1e-12)
    for name,cases in make_banks(old).items():np.testing.assert_array_equal(cases,make_banks(new)[name])
    rng=np.random.default_rng(42)
    pop=evolution.initial_population(evolution.seed_coordinates(g),50,rng,sigma=.1)
    physical=np.array([g.decode(u)[0] for u in pop])
    assert np.all((physical[:,30:42]>=-50)&(physical[:,30:42]<=50))
    assert np.any(physical[1:,35]!=0) and np.any(physical[1:,38]!=0)  # Zero mask is initial only.
    assert not np.all(np.sign(physical[1:,30:42])==np.sign(expected.ravel()))


def test_population_replay_and_saved_config_agree(tmp_path):
    c=configuration();c['simulation'].update(duration_s=.01,fitness_window_s=.005)
    g=evolution.make_genome(c);u=evolution.seed_coordinates(g)
    old_threads=numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        replay=model.replay_genome(g,u,angle_deg=4.,duration_s=.01,stride=1)
        scores,metrics=model.evaluate_population(g,u[None],replay['case'][None],.01)
        numba.set_num_threads(min(2,numba.config.NUMBA_NUM_THREADS))
        parallel=model.evaluate_population(g,u[None],replay['case'][None],.01)
    finally:numba.set_num_threads(old_threads)
    assert replay['settle_angle_deg']==5.
    assert replay['metrics'][5]==1
    np.testing.assert_array_equal(replay['metrics'],metrics[0,0])
    np.testing.assert_array_equal(scores,parallel[0]);np.testing.assert_array_equal(metrics,parallel[1])
    assert scores[0]==model.fitness(replay['metrics'][None])
    g.save(tmp_path/'genome.json',u)
    restored,unit=load_solution(tmp_path/'genome.json')
    np.testing.assert_array_equal(model.replay_genome(restored,unit,angle_deg=4.,duration_s=.01,stride=1)['metrics'],replay['metrics'])
    assert model.replay_genome(restored,unit,angle_deg=4.,duration_s=.01,settle_angle_deg=3.)['metrics'][5]==0


def test_invalid_tolerance_rejected_before_creating_output(tmp_path):
    c=configuration();c['simulation']['settle_angle_deg']=0
    settings=json.loads((PROFILE/'training.json').read_text())
    settings['workers']=1
    with pytest.raises(ValueError,match='settle_angle_deg'):
        evolution.run_training(c,settings,tmp_path/'bad',make_banks)
    assert not (tmp_path/'bad').exists()


def test_full_grid_pipeline_uses_saved_five_degree_tolerance(tmp_path):
    c=configuration();c['simulation'].update(duration_s=.01,fitness_window_s=.005)
    cfg=tmp_path/'configuration.json';write_json(cfg,c)
    output=tmp_path/'trial'
    run.main(['grid','--experiments','A','--config',str(cfg),'--populations','3',
              '--generation-range','2','2','1','--seeds','42','--mutation-probabilities','.3',
              '--initial-sigma','.1','--jobs','1','--workers','1','--output',str(output)])
    state=json.loads((output/'study.json').read_text());assert state['status']=='completed'
    folder=output/state['runs'][0]['run']
    for name in ('provenance.json','result.json','activity.json'):
        assert json.loads((folder/name).read_text())['settle_angle_deg']==5.
    best=json.loads((folder/'best_genome.json').read_text())
    assert best['metadata']['settle_angle_deg']==5.
    report=json.loads((output/'verification.json').read_text())
    assert report['status']=='passed'
    assert report['results'][0]['settle_angle_deg']==5.
    assert report['results'][0]['max_absolute_metric_difference']==0.
