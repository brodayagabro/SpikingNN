"""The final stage is data-configured and preserves population initialization."""
from pathlib import Path
import sys
import numpy as np

SOURCE=Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0,str(SOURCE))
from A_balance.src.experiment import load_stage,make_banks,exact_center,ROOT,GENOMES
from A_balance.src.sweep import grid
from evolution import make_genome,initial_population
from genome import load_solution


def test_stage3_grid_and_domain():
    spec=load_stage(3);rows=grid(spec,workers=2)
    assert len(rows)==len({r['run'] for r in rows})==81
    assert sum(r['settings']['population']*r['settings']['generations'] for r in rows)==729000
    assert {r['settings']['population'] for r in rows}==set(range(10,51,5))
    assert {r['settings']['generations'] for r in rows}==set(range(100,501,50))
    c=spec['configuration']
    assert c['simulation']['initial_conditions']==dict(angle_range_deg=[-50.,50.],speed_range_rad_s=[-.35,.35])
    earlier=load_stage(2)['configuration']
    assert not set(c['simulation']['bank_seeds'].values()) & set(earlier['simulation']['bank_seeds'].values())
    for row in rows:
        s=row['settings']
        assert (s['seed'],s['mutation_probability'],s['initial_sigma'],s['sigma_start'],s['sigma_end'])==(42,.3,.1,.2,.015)


def test_parent_is_exact_and_banks_are_deterministic():
    spec=load_stage(3);genome=make_genome(spec['configuration'])
    saved=load_solution(ROOT/'genomes'/GENOMES[2]);center=exact_center(genome,saved)
    for size in (10,30,50):
        population=initial_population(center,size,np.random.default_rng(42),sigma=.1)
        assert population[0].tobytes()==saved[1].tobytes()
    for name,cases in make_banks(spec['configuration']).items():
        np.testing.assert_array_equal(cases,make_banks(spec['configuration'])[name])
        assert 20 < np.max(abs(np.degrees(cases[:,1]))) <= 50
        assert np.max(abs(cases[:,2])) <= .35
