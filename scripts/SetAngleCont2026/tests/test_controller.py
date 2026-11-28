"""Streaming state, frozen legacy oracle and original D genotype variants."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from src.controller import AngleController
from src.genome import load_solution,TrajectoryGenome
from src.dynamics import PARAMETERS,initial_state
from src.trajectory import replay,sine_case,trajectory_banks,stream,command_currents,DT_S

ROOT=Path(__file__).resolve().parents[1]
ORACLE=json.loads((ROOT/'tests/fixtures/legacy_reference.json').read_text())
CONFIG=json.loads((ROOT/'configs/experiment.json').read_text())


@pytest.mark.parametrize('name',['fast_muscle','slow_muscle','slow_muscle_mirror'])
def test_existing_genomes_match_all_original_banks_and_trace(name):
    path=ROOT/'genomes'/f'{name}.json';expected=ORACLE['genomes'][name]
    assert hashlib.sha256(path.read_bytes()).hexdigest()==expected['sha256']
    assert tuple(ORACLE['parameters'])==PARAMETERS
    cfg,p,c,tau,_=load_solution(path);banks=trajectory_banks(CONFIG['banks'])
    assert banks==ORACLE['banks']
    for key,cases in banks.items():
        actual=np.array([replay(p,c,cfg.mechanics,s,tau_s=tau,stride=0)['metrics'] for s in cases])
        assert actual.tobytes()==np.asarray(expected['metrics'][key]).tobytes()
    example=replay(p,c,cfg.mechanics,sine_case(**CONFIG['example']),tau_s=tau,stride=100)
    for key,digest in expected['example_hashes'].items():
        assert hashlib.sha256(example[key].tobytes()).hexdigest()==digest,key
    controller=AngleController(path)
    for angle,expected_snapshot in zip((0,10,-10,20),expected['snapshots']):
        actual=controller.advance(angle,.05)
        for key,value in actual.items():np.testing.assert_array_equal(value,expected_snapshot[key])


@pytest.mark.parametrize('tau',[0.,.1])
def test_command_changes_preserve_state_and_match_batch(tau):
    path=ROOT/'genomes/slow_muscle.json';cfg,p,c,_,_=load_solution(path)
    controller=AngleController(path,current_tau_s=tau)
    targets=[0.,15.,-15.,5.];parts=[]
    for angle in targets:
        before=controller.snapshot();controller.target_angle_deg=angle;after=controller.snapshot()
        for key in before:
            if key!='target_angle_deg':np.testing.assert_array_equal(before[key],after[key])
        block=controller.advance_trace(duration_s=.02)
        parts.append(block['trace'] if not parts else block['trace'][1:])
    reference=np.zeros((801,2));reference[:-1,0]=np.repeat(np.deg2rad(targets),200);reference[-1]=reference[-2]
    state=initial_state(p,0.,0.);current=command_currents(c,0.)
    result=stream(p,c,cfg.mechanics,state,current,reference,tau,0,1)
    assert result[5]==0
    assert np.concatenate(parts).tobytes()==result[1].tobytes()
    assert controller.snapshot()['time_s']==.08
    snapshot=controller.snapshot();snapshot['calcium'][:]=999
    assert np.all(controller.snapshot()['calcium']!=999)


def test_invalid_inputs_fall_and_reset():
    controller=AngleController(ROOT/'genomes/slow_muscle.json')
    for target in (-46,46,float('nan'),float('inf')):
        with pytest.raises(ValueError):controller.advance(target)
    for duration in (0,-1,.00015,float('nan')):
        with pytest.raises(ValueError):controller.advance(10,duration)
    assert controller.snapshot()['time_s']==0
    controller.reset(89.9,100,0)
    assert controller.advance(0,.01)['failure']=='fall'
    with pytest.raises(RuntimeError):controller.step()
    controller.reset();assert controller.step()['failure']=='none'


@pytest.mark.parametrize('name,dimensions',[('fast_muscle',56),('slow_muscle',56),('slow_muscle_mirror',28)])
def test_mirror_and_genome_roundtrip(name,dimensions,tmp_path):
    cfg,p,c,tau,data=load_solution(ROOT/'genomes'/f'{name}.json')
    genome=TrajectoryGenome(cfg);assert genome.size==dimensions
    path=tmp_path/'genome.json';genome.save(path,data['normalized'],current_tau_s=tau)
    _,p2,c2,tau2,_=load_solution(path)
    assert p.tobytes()==p2.tobytes() and c.tobytes()==c2.tobytes() and tau==tau2
