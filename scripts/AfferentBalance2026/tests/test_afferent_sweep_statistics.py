"""Force-frequency diagnostics and unbiased test-case selection for chain A."""
from pathlib import Path
import sys
import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0,str(SOURCE))
from A_balance.src import figures as analysis
from A_balance.src.experiment import load_stage,make_banks,ROOT,GENOMES,array_hash
from A_balance.src.sweep import grid
from genome import load_solution
from model import simulate


def test_first_stage_grid_and_validation_horizon():
    spec=load_stage(1);rows=grid(spec)
    assert len(rows)==len({r['run'] for r in rows})==135
    assert sum(r['settings']['population']*r['settings']['generations'] for r in rows)==1822500
    assert spec['configuration']['historical_protocol']['validation_generations']==[30,60,*range(100,801,50)]


@pytest.mark.parametrize('phase',[0,.3,2.1])
def test_force_four_hz_separated_from_neural_spikes(phase):
    t=np.arange(1,20001)/10000
    row=analysis.muscle_frequency(3+np.sin(2*np.pi*4*t+phase))
    assert row['oscillation_status']=='measured'
    assert row['dominant_hz']==4
    assert row['peak_frequency_hz']==pytest.approx(4,abs=.002)
    assert row['spectral_resolution_hz']==.5
    assert row['peak_spectral_agreement'] is True


@pytest.mark.parametrize('force',[np.full(20000,3.),np.linspace(1,2,20000),
    3+1e-9*np.sin(2*np.pi*4*np.arange(20000)/10000)])
def test_constant_force_and_drift_are_missing_not_zero_hz(force):
    row=analysis.muscle_frequency(force)
    assert row['peak_frequency_hz'] is None and row['dominant_hz'] is None


def test_insufficient_cycles_not_misreported_as_zero_frequency():
    t=np.arange(20000)/10000
    row=analysis.muscle_frequency(2+np.sin(2*np.pi*.5*t))
    assert row['peak_frequency_hz'] is None and row['significant_peaks']<3


@pytest.mark.parametrize('x',[[1,2],[[1,2,3]],[1,float('nan'),3]])
def test_invalid_signal_rejected(x):
    with pytest.raises(ValueError):analysis.muscle_frequency(x)


@pytest.mark.parametrize('stage',[1,2,3])
def test_ten_plotted_cases_are_outcome_independent_and_all_metrics_reproduce(stage):
    spec=load_stage(stage);config=spec['configuration'];sim=config['simulation']
    cases=make_banks(config)['test'];indices=analysis.choose_test_cases(cases)
    assert len(indices)==len(set(indices))==10
    assert (cases[indices,3]>=0).sum()==5
    assert np.all(np.diff(cases[indices,1])>=0)
    genome,unit=load_solution(ROOT/'genomes'/GENOMES[stage]);p,_=genome.decode(unit)
    metrics=[]
    for case in cases:
        m,trace=simulate(p,case,genome.controller.mechanics,stride=1,
            duration_s=sim['duration_s'],fitness_window_s=sim['fitness_window_s'],settle_angle_deg=sim['settle_angle_deg'])
        metrics.append(m)
        mask=trace[:,0]>sim['duration_s']-sim['fitness_window_s']+1e-12
        np.testing.assert_array_equal((trace[mask,19:21]>0).sum(axis=0),m[9:11])
    assert array_hash(np.asarray(metrics))==spec['reference']['metrics']['test_metrics.npz']
