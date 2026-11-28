"""Curriculum data separation, parent preservation, gate and exact replay."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0,str(SOURCE))
import curriculum
import evolution
import run
from genome import file_hash, write_json
from verify import compare_runs


def inputs():
    return curriculum.load_protocol(Path(__file__).parent/'fixtures/a_legacy/curriculum/protocol.json',workers=1,jobs=1)


def test_fresh_plan_constraints_and_separate_banks(tmp_path, monkeypatch):
    def forbidden(*args,**kwargs):
        raise AssertionError('Plan must not read a trained genome or start workers')
    monkeypatch.setattr(curriculum,'load_solution',forbidden)
    monkeypatch.setattr(curriculum.subprocess,'run',forbidden)
    result=run.main(['curriculum','A','--protocol',str(Path(__file__).parent/'fixtures/a_legacy/curriculum/protocol.json'),'--plan-only','--output',str(tmp_path/'absent')])
    assert result['searches_per_phase']==dict(small=315,large=315)
    assert result['training_individual_evaluations_per_phase']==dict(small=2835000,large=2835000)
    assert not result['external_archive_genomes_used'] and not (tmp_path/'absent').exists()
    protocol,base,plans=inputs()
    codec=evolution.make_genome(base)
    assert codec.size==44
    a=json.loads((Path(__file__).parent/'fixtures/a_legacy/baseline/genome_cfg.json').read_text())
    b=json.loads((Path(__file__).parent/'fixtures/b_legacy/fixed_tau_71_130_restoring_feedback/genome_cfg.json').read_text())
    for index,field in enumerate(base['parameters']):
        assert field==(a if index in (16,23) else b)['parameters'][index]
    banks=[]
    for phase in curriculum.PHASES:
        config=curriculum.phase_config(base,protocol,phase)
        stage_banks=curriculum.balance_banks(config['simulation'])
        bounds=protocol[phase]['angle_range_deg']
        np.testing.assert_allclose(np.degrees(stage_banks['training'][[0,2],1]),bounds)
        banks.extend(stage_banks.values())
    banks.append(curriculum.screening_cases(base,protocol['screening']))
    assert len({bank.tobytes() for bank in banks})==7
    for a,b in zip(plans['small'],plans['large']):
        for key in ('initial_sigma','sigma_start','sigma_end'):
            assert a['training'][key]==2*b['training'][key]


@pytest.mark.parametrize('size',[10,20,30,40,50])
@pytest.mark.parametrize('parents',[5,10])
def test_every_parent_survives_initialization_and_rng_is_reproducible(size,parents):
    protocol,base,_=inputs()
    codec=evolution.make_genome(base)
    pool=np.random.default_rng(9).random((parents,codec.size))
    rng=np.random.default_rng(42)
    actual=evolution.initial_population(pool[0],size,rng,sigma=.5,pool=pool)
    expected_rng=np.random.default_rng(42)
    centers=pool[np.arange(size)%parents]
    expected=evolution.reflect(centers+expected_rng.normal(0,.5,(size,codec.size)))
    expected[:parents]=pool
    immigrants=min(max(1,size//4),size-parents)
    if immigrants:expected[-immigrants:]=expected_rng.random((immigrants,codec.size))
    np.testing.assert_array_equal(actual,expected)
    np.testing.assert_array_equal(actual[:parents],pool)
    assert rng.bit_generator.state==expected_rng.bit_generator.state
    physical=np.asarray([codec.decode(unit)[0] for unit in actual])
    np.testing.assert_array_equal(physical[:,[19,20,26,27]],np.tile([71,130,71,130],(size,1)))
    assert np.all(abs(physical[:,[8,11]])<=.2)
    assert np.all(physical[:,[49,50]]<.1)
    assert np.all((physical[:,[16,23]]>=.0001)&(physical[:,[16,23]]<=1.))


def test_candidate_selection_uses_all_validation_individuals_and_no_tests(tmp_path):
    _,base,_=inputs()
    codec=evolution.make_genome(base)
    plan=[dict(run='first',training={}),dict(run='second',training={})]
    pool=np.random.default_rng(5).random((31,codec.size))
    for item in plan:
        folder=tmp_path/item['run']/'training'
        folder.mkdir(parents=True)
        codec.save(folder/'initial_genome.json',pool[0])
        np.savez_compressed(folder/'baseline_validation.npz',scores=[0.])
        # Duplicate candidates across checkpoints and runs must count only once.
        for g in (1,20):
            np.savez_compressed(folder/f'validation_{g:04d}.npz',normalized=pool[1:],scores=np.arange(1,31)/31)
        (folder.parent/'test_metrics.npz').write_bytes(b'not a valid npz: selection must never open this')
    selected=curriculum.select_candidates(tmp_path,plan,base,20)
    assert len(selected)==20 and len({row['physical_sha256'] for row in selected})==20
    assert all(row['source_run']=='first' and row['generation']==1 for row in selected)
    assert [row['individual'] for row in selected]==list(range(29,9,-1))
    for row in selected:
        _,unit=curriculum.load_solution(tmp_path/row['genome'])
        np.testing.assert_array_equal(unit,pool[row['individual']+1])


@pytest.mark.parametrize('eligible',[0,4,5,10,15])
def test_threshold_is_inclusive_and_minimum_never_relaxes(eligible):
    protocol,_,_=inputs()
    rows=[dict(rank=i+1,screening_fitness=.6 if i<eligible else np.nextafter(.6,0)) for i in range(20)]
    selected,count=curriculum.eligible_parents(rows,protocol['screening'])
    assert count==eligible
    assert len(selected)==(min(eligible,10) if eligible>=5 else 0)
    assert [row['rank'] for row in selected]==list(range(1,len(selected)+1))


def test_pool_run_repeat_is_exact_with_different_workers_and_tamper_rejected(tmp_path):
    from A_balance.src.experiment import make_banks
    protocol,base,plans=inputs()
    config=curriculum.phase_config(base,protocol,'large')
    codec=evolution.make_genome(config)
    pool=np.random.default_rng(27).random((5,codec.size))
    pool_file=tmp_path/'parents.json'
    # Whitespace is deliberately noncanonical; stored provenance must hash the stored copy.
    pool_file.write_text(json.dumps(dict(origin='current_curriculum',normalized=pool.tolist())))
    settings=dict(plans['large'][0]['training'],generations=3,validation_every=1)
    first,second=tmp_path/'first',tmp_path/'second'
    evolution.run_training(config,settings,first,make_banks,initial_pool=pool,pool_source=pool_file)
    run.repeat(first,second,workers=2)
    assert compare_runs(first,second)['status']=='passed'
    with np.load(first/'training/initial_population.npz') as data:
        np.testing.assert_array_equal(data['normalized'][:5],pool)
    provenance=json.loads((first/'provenance.json').read_text())
    assert provenance['pool_source_origin']=='current_curriculum'
    assert provenance['pool_sha256']==file_hash(first/'initial_pool.npz')
    altered=pool.copy();altered[0,0]*=.5
    np.savez_compressed(first/'initial_pool.npz',normalized=altered)
    with pytest.raises(ValueError,match='pool coordinates'):
        run.repeat(first,tmp_path/'tampered',workers=1)
    assert not (tmp_path/'tampered').exists()


@pytest.mark.parametrize('pass_gate',[False,True])
def test_real_phases_follow_gate_and_export_reproducible_metrics(tmp_path,monkeypatch,pass_gate):
    """Full 10 s simulation; mock only gate scores to exercise both branches."""
    protocol,base,_=inputs()
    protocol=deepcopy(protocol)
    protocol['grid'].update(populations=[10],generations=[3],mutation_probabilities=[.1])
    protocol['screening'].update(candidate_count=10,maximum_parents=5)
    write_json(tmp_path/'protocol.json',protocol)
    write_json(tmp_path/'genome_cfg.json',base)
    original_screen=curriculum.screen_candidates
    original_evaluate=curriculum.evaluate_population
    phases=[]
    original_execute=curriculum.execute_phase
    def execute(*args,**kwargs):
        phases.append(args[1])
        if args[1]=='large':
            report=json.loads((args[0]/'02_screening/selection.json').read_text())
            assert report['selected']==5 and phases==['small','screening','large']
        return original_execute(*args,**kwargs)
    def screen(*args,**kwargs):
        assert phases==['small']
        phases.append('screening')
        def evaluate(*values):
            scores,metrics=original_evaluate(*values)
            scores[:]=.7 if pass_gate else .59
            return scores,metrics
        with monkeypatch.context() as local:
            local.setattr(curriculum,'evaluate_population',evaluate)
            return original_screen(*args,**kwargs)
    monkeypatch.setattr(curriculum,'execute_phase',execute)
    monkeypatch.setattr(curriculum,'screen_candidates',screen)
    output=tmp_path/'result'
    state=curriculum.curriculum(output,tmp_path/'protocol.json',workers=1,jobs=1)
    assert not state['external_archive_genomes_used']
    assert state['status']==('completed' if pass_gate else 'stopped_at_screening')
    if pass_gate:
        verification=json.loads((output/'verification.json').read_text())
        assert verification['status']=='passed' and verification['test_episodes']==96
        assert verification['results'][0]['max_absolute_metric_difference']==0
        assert (output/'activity.json').exists()
        pool=json.loads((output/'02_screening/parents.json').read_text())
        assert len(pool['normalized'])==5 and not pool['external_archive_genomes_used']
        provenance=json.loads((output/'03_large/expanded_A/G3/N10_p0.1_seed42/provenance.json').read_text())
        assert provenance['initialization']=='explicit_population_pool'
    else:
        assert phases==['small','screening']
        assert state['stages']['large']['status']=='not_started'
        assert not (output/'03_large').exists() and not (output/'best_genome.json').exists()
