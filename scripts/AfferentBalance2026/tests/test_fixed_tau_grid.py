"""Fresh fixed-muscle-time search: complete axes, invariant genes and isolation."""
from pathlib import Path
import json
import sys

import numpy as np
import pytest

SOURCE=Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0,str(SOURCE))
import evolution
import run
from genome import file_hash, load_solution, write_json
from verify import compare_runs

LEGACY=Path(__file__).parent/'fixtures/b_legacy'
CONFIG=LEGACY/'fixed_tau_71_130/genome_cfg.json'
FIXED={19:71.,20:130.,26:71.,27:130.}
DIAGONAL=(8,11)


def test_exact_requested_grid_and_unchanged_single_probability_grid():
    specs=run.grid_specs(experiments=('B',),populations=(10,20,30,40,50),
        generations=tuple(range(100,501,50)),seeds=(42,),mutation_probabilities=(.2,.3,.4,.5))
    assert len(specs)==len({name for _,name,_ in specs})==180
    assert {v['mutation_probability'] for _,_,v in specs}=={.2,.3,.4,.5}
    assert sum(v['population']*v['generations'] for _,_,v in specs)==1_620_000
    assert specs[0][1]=='expanded_B/G100/N10_p0.2_seed42'
    assert specs[-1][1]=='expanded_B/G500/N50_p0.5_seed42'
    assert run.grid_specs()==run.grid_specs(mutation_probabilities=(.3,))


@pytest.mark.parametrize('probabilities',[(),(.2,.2),(-.1,),(.2,1.1),(float('nan'),),(True,)])
def test_invalid_probability_axes(probabilities):
    with pytest.raises(ValueError):run.grid_specs(mutation_probabilities=probabilities)


def test_only_muscle_times_and_diagonal_bounds_change_and_survive_reproduction():
    config=json.loads(CONFIG.read_text())
    base,_=evolution.profile_inputs(LEGACY,'fast')
    assert {k:v for k,v in config.items() if k!='parameters'}=={k:v for k,v in base.items() if k!='parameters'}
    for i,field in enumerate(config['parameters']):
        if i in DIAGONAL:
            assert field=={**base['parameters'][i],'minimum':-.2,'maximum':.2}
            assert field['value']==0 and field['mutable'] and field['scale']=='linear'
        elif i not in FIXED:assert field==base['parameters'][i]
        else:
            assert field['value']==field['minimum']==field['maximum']==FIXED[i]
            assert field['mutable'] is False
    genome=evolution.make_genome(config)
    assert genome.size==44
    for size in (10,20,30,40,50):
        rng=np.random.default_rng(42)
        population=evolution.initial_population(evolution.seed_coordinates(genome),size,rng)
        for _ in range(3):
            physical=np.array([genome.decode(row)[0] for row in population])
            for index,value in FIXED.items():np.testing.assert_array_equal(physical[:,index],np.full(size,value))
            assert np.all(physical[:,[49,50]]<.1)
            assert np.all(np.abs(physical[:,DIAGONAL])<=.2)
            assert np.all(np.ptp(physical[:,DIAGONAL],axis=0)>0)
            assert np.ptp(physical[:,17])>0 and np.ptp(physical[:,24])>0
            population=evolution.reproduce(population,rng.random(size),rng,.2,.5)


def test_configured_plan_only_does_not_read_genomes_or_create_output(tmp_path,monkeypatch):
    def forbidden(*args,**kwargs):raise AssertionError('No trained genome or process allowed')
    monkeypatch.setattr(evolution,'load_solution',forbidden)
    monkeypatch.setattr(run.subprocess,'run',forbidden)
    output=tmp_path/'uncreated'
    report=run.main(['grid','--experiments','B','--config',str(CONFIG),'--population-range','10','50','10',
        '--generation-range','100','500','50','--seeds','42','--mutation-probabilities','.2','.3','.4','.5',
        '--workers','1','--output',str(output),'--plan-only'])
    assert report['searches']==180 and report['profiles']==['B:configured']
    assert not report['archive_genomes_used'] and not output.exists()
    with pytest.raises(SystemExit):
        run.main(['grid','--config',str(CONFIG),'--output',str(output),'--plan-only'])
    assert not output.exists()


def test_full_pipeline_is_fresh_local_and_reproducible(tmp_path):
    guarded=[SOURCE/'README.md',SOURCE/'B_balance/README.md',SOURCE/'B_balance/genomes/01_initial_B.json']
    before={p:file_hash(p) for p in guarded}
    output=tmp_path/'grid'
    run.main(['grid','--experiments','B','--config',str(CONFIG),'--population-range','3','3','1',
        '--generation-range','2','2','1','--seeds','42','--mutation-probabilities','.2','.5',
        '--workers','1','--jobs','2','--output',str(output)])
    state=json.loads((output/'study.json').read_text())
    assert state['status']=='completed' and state['completed']==state['expected']==2
    assert not state['archive_genomes_used'] and state['initialization']=='configuration'
    readme=(output/'README.md').read_text()
    assert '--config' in readme and '--mutation-probabilities 0.2 0.5' in readme and 'PCG64' in readme
    assert '| `synapses.W.0.0` | 0 | -0.2 | 0.2 | True |' in readme
    assert '| `synapses.W.1.1` | 0 | -0.2 | 0.2 | True |' in readme
    assert 'Completed **2/2**' in readme
    verification=json.loads((output/'verification.json').read_text())
    assert verification['status']=='passed' and verification['test_episodes']==96
    assert verification['results'][0]['max_absolute_metric_difference']==0
    for item in state['runs']:
        folder=output/item['run'];provenance=json.loads((folder/'provenance.json').read_text())
        assert provenance['initialization']=='configuration' and not provenance['archive_genomes_used']
        assert not (folder/'source_genome.json').exists()
        genome,unit=load_solution(folder/'best_genome.json')
        for index,value in FIXED.items():assert genome.decode(unit)[0][index]==value
        assert np.all(np.abs(genome.decode(unit)[0][list(DIAGONAL)])<=.2)
    a,b=[output/item['run']/'training/initial_population.npz' for item in state['runs']]
    with np.load(a) as x,np.load(b) as y:np.testing.assert_array_equal(x['normalized'],y['normalized'])
    first=output/state['runs'][0]['run'];second=tmp_path/'repeat'
    run.repeat(first,second,workers=2)
    assert compare_runs(first,second)['status']=='passed'
    assert {p:file_hash(p) for p in guarded}==before
