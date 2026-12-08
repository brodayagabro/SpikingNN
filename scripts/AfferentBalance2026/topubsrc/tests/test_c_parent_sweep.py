"""Independent parent transfer, fair grids/ranking, and oscillation diagnostics."""
from copy import deepcopy
from pathlib import Path
import json

import numpy as np
import pytest

from C_setpoint.src import experiment as exp
from C_setpoint.src import parent_sweep as study
from genome import load_solution as load_balance

SOURCE=Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('parent',['A','B'])
def test_parent_transfer_preserves_all_physical_genes(parent,tmp_path):
    source=SOURCE/f'{parent}_balance/genomes/03_angles50.json'
    output=tmp_path/'initial.json';old,z=load_balance(source)
    study.transfer(source,exp.load_stage(3)['configuration'],output)
    new,u=exp.load_solution(output)
    assert new.decode(u)[0].tobytes()==old.decode(z)[0].tobytes()
    np.testing.assert_array_equal(new.decode(u)[1],np.zeros((2,4)))
    for stage in (3,4,5):
        assert exp.exact_center(exp.make_genome(exp.load_stage(stage)['configuration']),(new,u)).tobytes()==u.tobytes()


def test_common_grid_and_original_banks(tmp_path):
    inputs=tmp_path/'inputs'
    study.prepare(SOURCE/'A_balance/genomes/03_angles50.json',SOURCE/'B_balance/genomes/03_angles50.json',inputs)
    rows=study.plan(inputs)
    assert len(rows)==1026 and sum(r['work'] for r in rows)==16929000
    assert {r['branch'] for r in rows[:6]}==set(study.BRANCHES)
    for branch in study.BRANCHES:
        assert sum(r['branch']==branch for r in rows)==171
        config=exp.read(inputs/f'{branch}.json')['configuration'];stage=int(branch[-1])
        old=exp.make_banks(exp.load_stage(stage)['configuration']);new=exp.make_banks(config)
        for bank in old:assert old[bank].tobytes()==new[bank].tobytes()
        assert config['historical_protocol']['validation_generations'][-1]==1000


def test_restricted_weights_preserve_other_genes_and_allow_zero(tmp_path):
    from model import simulate
    from genome import GenomeConfig
    inputs=tmp_path/'restricted'
    manifest=study.prepare(SOURCE/'A_balance/genomes/03_angles50.json',
        SOURCE/'B_balance/genomes/03_angles50.json',inputs,muscle_weight_max=.02)
    keep=np.setdiff1d(np.arange(52),[16,23])
    for label in ('A','B'):
        old,z=load_balance(SOURCE/f'{label}_balance/genomes/03_angles50.json')
        genome,u=exp.load_solution(inputs/'parents'/f'{label}_initial_C.json')
        physical,command=genome.decode(u)
        assert physical[keep].tobytes()==old.decode(z)[0][keep].tobytes()
        np.testing.assert_array_equal(physical[[16,23]],[.02,.02])
        assert not command.any() and len(manifest['parents'][label]['physical_adjustments'])==2
        for index in (16,23):
            field=genome.controller.data['parameters'][index]
            assert (field['minimum'],field['maximum'],field['scale'])==(0.,.02,'linear')
            u[np.flatnonzero(genome.controller.free==index)[0]]=0.
        zero=genome.decode(u)[0]
        GenomeConfig.validate_physical(zero)
        metrics,trace=simulate(zero,np.array([0.,.1,0.,-1.,0.]),genome.controller.mechanics,
                               duration_s=.1,fitness_window_s=.05,stride=1)
        assert np.isfinite(metrics).all() and np.isfinite(trace).all()
        assert not trace[:,3:5].any() and not trace[:,9:11].any()
        zero[16]=-.001
        with pytest.raises(ValueError):GenomeConfig.validate_physical(zero)
    for branch in study.BRANCHES:
        new=exp.make_banks(exp.read(inputs/f'{branch}.json')['configuration'])
        old=exp.make_banks(exp.load_stage(int(branch[-1]))['configuration'])
        for bank in old:assert old[bank].tobytes()==new[bank].tobytes()


def test_top_five_excludes_tests_and_removes_duplicate_physical_genomes():
    rows=[dict(index=i,validation_fitness=v,test_fitness=t,physical_sha256=h) for i,v,t,h in
          [(0,.9,-1,'same'),(1,.9,1,'same'),(2,.8,1,'b'),(3,.8,-1,'c'),(4,.7,1,'d'),(5,.6,1,'e'),(6,.5,1,'f')]]
    picked=study.top_unique(rows)
    assert [r['index'] for r in picked]==[0,2,3,4,5]
    changed=deepcopy(rows)
    for row in changed:row['test_fitness']=-row['test_fitness']*100
    assert [r['index'] for r in study.top_unique(changed)]==[0,2,3,4,5]
    with pytest.raises(ValueError):study.top_unique(rows,0)


def synthetic(amplitude=0.,frequency=2.,bias=0.,drift=0.):
    t=np.arange(0.,10.00001,.001);trace=np.zeros((len(t),26));trace[:,0]=t
    trace[:,1]=np.deg2rad(bias+amplitude*np.sin(2*np.pi*frequency*t)+drift*t)
    trace[:,2]=np.deg2rad(amplitude*2*np.pi*frequency*np.cos(2*np.pi*frequency*t)+drift)
    return trace


def test_small_centered_oscillation_distinguished_from_bias_and_drift():
    metrics=np.zeros(13);case=np.zeros(5)
    row=study.trace_diagnostics(synthetic(amplitude=3.),case,metrics)
    assert row['speed_only_failure'] and row['oscillation_tolerant_diagnostic']
    assert row['angle_frequency_hz']==pytest.approx(2.,abs=.01)
    assert abs(row['late_bias_deg'])<.01
    assert not study.trace_diagnostics(synthetic(amplitude=1.,bias=7.),case,metrics)['oscillation_tolerant_diagnostic']
    assert not study.trace_diagnostics(synthetic(drift=.3),case,metrics)['oscillation_tolerant_diagnostic']
    stationary=study.trace_diagnostics(synthetic(),case,metrics)
    assert stationary['oscillation_tolerant_diagnostic'] and stationary['angle_frequency_hz'] is None
    short=synthetic()[:200]
    assert not study.trace_diagnostics(short,case,metrics)['oscillation_tolerant_diagnostic']


def test_diagnostic_cases_cover_all_targets_without_outcome_selection():
    cases=exp.make_banks(exp.load_stage(5)['configuration'])['test']
    indices=study.diagnostic_indices(cases)
    assert len(indices)==51 and len(set(indices))==51
    for target in np.unique(cases[:,0]):
        selected=cases[indices][cases[indices,0]==target]
        assert len(selected)==3
        available=cases[cases[:,0]==target,1]
        assert selected[0,1]==available.min() and selected[-1,1]==available.max()
