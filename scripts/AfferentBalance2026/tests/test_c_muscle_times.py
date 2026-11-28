"""Four-coordinate C follow-up: freeze all other genes and reproduce selection."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'topubsrc'))
from C_setpoint.src import muscle_times as study
from C_setpoint.src import experiment as exp
from evolution import initial_population, reproduce
from model import evaluate_population

PARENT=exp.ROOT/'genomes/06_angles50.json'


def test_only_four_times_change_and_initial_controller_is_exact():
    spec=exp.read(study.DEFAULT_CONFIG)
    genome=study.validate_parent(spec,PARENT)
    old,unit=exp.load_solution(PARENT);physical,command=old.decode(unit)
    assert genome.size==4 and genome.center.shape==(4,)
    assert genome.decode(genome.center)[0].tobytes()==physical.tobytes()
    assert genome.command.tobytes()==command.tobytes()
    rng=np.random.default_rng(42)
    population=initial_population(genome.center,50,rng,sigma=.1)
    for _ in range(5):
        for candidate in population:
            p,c=genome.decode(candidate)
            assert p[study.FROZEN_INDICES].tobytes()==physical[study.FROZEN_INDICES].tobytes()
            assert c.tobytes()==command.tobytes()
            assert np.all((p[study.TIME_INDICES]>=50)&(p[study.TIME_INDICES]<=250))
        population=reproduce(population,rng.random(50),rng,.2,.3)
    assert len(study.grid(spec,1))==81


def test_conversion_keeps_banks_commands_and_all_original_metrics():
    spec=exp.read(study.DEFAULT_CONFIG);genome=study.validate_parent(spec,PARENT)
    old,unit=exp.load_solution(PARENT)
    banks=exp.make_banks(spec['configuration']);old_banks=exp.make_banks(old.controller.data)
    for name,cases in banks.items():
        assert cases.tobytes()==old_banks[name].tobytes()
        assert genome.currents(genome.command,cases).tobytes()==old.currents(old.decode(unit)[1],cases).tobytes()
        a,ma=evaluate_population(old,unit[None],cases,10.)
        b,mb=evaluate_population(genome,genome.center[None],cases,10.)
        assert a.tobytes()==b.tobytes() and ma.tobytes()==mb.tobytes()


@pytest.mark.parametrize('field',['physical','command','fitness','bank'])
def test_accidental_changes_to_frozen_inputs_rejected(field):
    spec=exp.read(study.DEFAULT_CONFIG)
    if field=='physical':spec['configuration']['parameters'][0]['value']*=1.01
    if field=='command':spec['fixed_command_normalized'][0]+=.01
    if field=='fitness':spec['configuration']['fitness']['lam']*=2
    if field=='bank':spec['configuration']['simulation']['bank_seeds']['test']+=1
    with pytest.raises(ValueError,match='Frozen'):
        study.validate_parent(spec,PARENT)


def test_export_loads_in_existing_C_replay_with_frozen_commands(tmp_path):
    spec=exp.read(study.DEFAULT_CONFIG);genome=study.MuscleTimesGenome(spec)
    candidate=np.array([0.,1.,.25,.75]);path=tmp_path/'genome.json'
    genome.save(path,candidate)
    replay,unit=exp.load_solution(path)
    assert unit.shape==(12,)
    for a,b in zip(genome.decode(candidate),replay.decode(unit)):
        assert a.tobytes()==b.tobytes()
    payload=exp.read(path)
    assert sum(p['mutable'] for p in payload['parameters'])==4
    assert payload['metadata']['muscle_times_only']['search_coordinates']==4
    assert replay.controller.data['simulation']==spec['configuration']['simulation']


def test_small_sweep_repeat_export_and_resume(tmp_path):
    spec=exp.read(study.DEFAULT_CONFIG)
    spec['sweep']=dict(populations=[3,4],generations=[2])
    spec['training']['workers']=1
    result=study.study(spec,tmp_path/'study',PARENT,jobs=1,workers=1,progress=False)
    assert result['status']=='completed' and result['repeat']['status']=='passed'
    root=tmp_path/'study'
    assert exp.read(root/'sweep/status.json')['completed']==2
    selected=root/'sweep'/result['selected']['run']
    assert (selected/'best_genome.json').read_bytes()==(root/'best_genome.json').read_bytes()
    old,u=exp.load_solution(PARENT);old_p,old_c=old.decode(u)
    with np.load(selected/'training/final_population.npz') as archive:
        assert archive['normalized'].shape[1]==4
        values=archive['physical']
        np.testing.assert_array_equal(values[:,study.FROZEN_INDICES],np.tile(old_p[study.FROZEN_INDICES],(len(values),1)))
        np.testing.assert_array_equal(values[:,52:],np.tile(old_c.ravel(),(len(values),1)))
    assert (root/'figures/learning_and_dynamics.png').stat().st_size>1000
    again=study.study(spec,root,PARENT,jobs=1,workers=1,resume=True,progress=False)
    assert again['selected']==result['selected'] and again['repeat']==result['repeat']
