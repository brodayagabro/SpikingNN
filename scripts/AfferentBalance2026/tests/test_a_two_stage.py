"""Exact banks, initial populations and unchanged physics for sequential A."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0,str(SOURCE))
from A_balance.src import experiment as exp
from A_balance.src.sweep import grid
from evolution import make_genome,initial_population,reflect
from genome import load_solution


@pytest.mark.parametrize('stage',[1,2,3])
def test_banks_match_frozen_numerical_hashes(stage):
    spec=exp.load_stage(stage)
    for name,cases in exp.make_banks(spec['configuration']).items():
        assert exp.array_hash(cases)==spec['reference']['banks'][name]
        assert (cases[:,3]>=0).sum()==len(cases)//2
        assert np.all(cases[:len(cases)//2,3]==-1)


def test_wider_domain_changes_only_initial_angle():
    config=exp.load_stage(2)['configuration']
    changed=deepcopy(config)
    changed['simulation']['initial_conditions']['angle_range_deg']=[-40.,40.]
    before,after=exp.make_banks(config),exp.make_banks(changed)
    for name in before:
        np.testing.assert_array_equal(before[name][:,[0,2,3,4]],after[name][:,[0,2,3,4]])
        np.testing.assert_array_equal(before[name][:,1]*2,after[name][:,1])


@pytest.mark.parametrize('stage',[2,3])
def test_parent_coordinates_and_population_draw_order_are_exact(stage):
    spec=exp.load_stage(stage)
    saved=load_solution(exp.ROOT/'genomes'/exp.GENOMES[stage-1])
    genome=make_genome(spec['configuration']);center=exp.exact_center(genome,saved)
    assert center.tobytes()==saved[1].tobytes()
    for size in range(10,51,5):
        rng=np.random.default_rng(42)
        expected=reflect(center+rng.normal(0,.1,(size,len(center))))
        expected[0]=center
        immigrants=size//4
        expected[-immigrants:]=rng.random((immigrants,len(center)))
        actual=initial_population(center,size,np.random.default_rng(42),sigma=.1)
        assert actual.tobytes()==expected.tobytes()
    altered=deepcopy(spec['configuration']);altered['parameters'][30]['maximum']=51
    with pytest.raises(ValueError,match='parameters'):
        exp.exact_center(make_genome(altered),saved)


def test_all_stages_share_mechanics_genes_and_mutation_settings():
    first=exp.load_stage(1)
    for stage in (2,3):
        spec=exp.load_stage(stage)
        for key in ('parameters','mechanics','fitness','dt_ms'):
            assert spec['configuration'][key]==first['configuration'][key]
        for key in ('initial_sigma','sigma_start','sigma_end','seed','mutation_probability'):
            assert spec['training'][key]==first['training'][key]
    rows=grid(exp.load_stage(2),workers=2)
    assert len(rows)==len({r['run'] for r in rows})==135
    assert sum(r['settings']['population']*r['settings']['generations'] for r in rows)==1822500
