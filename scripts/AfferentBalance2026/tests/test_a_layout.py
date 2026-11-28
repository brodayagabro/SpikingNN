"""The public A tree contains one documented chain, with no retired imports."""
import ast
import json
from pathlib import Path
import re
import sys

import pytest

SOURCE = Path(__file__).resolve().parents[1]/'topubsrc'
sys.path.insert(0, str(SOURCE))
from A_balance.src import experiment as exp
from A_balance.src.sweep import grid, select
from evolution import make_genome, seed_coordinates
from genome import load_solution


def test_public_layout_and_imports_are_closed_over_shared_core():
    root = SOURCE/'A_balance'
    assert {p.name for p in root.iterdir()} == {'README.md','configs','genomes','figures','src'}
    assert {p.name for p in (root/'configs').iterdir()} == {f'stage{s}.json' for s in (1,2,3)}
    assert {p.name for p in (root/'genomes').iterdir()} == set(exp.GENOMES)
    assert {p.name for p in (root/'src').glob('*.py')} == {'experiment.py','sweep.py','verify.py','figures.py'}
    for path in (root/'src').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('A_balance'):
                assert node.module == 'A_balance.src.experiment'
    for link in re.findall(r'\]\(([^)]+)\)', (root/'README.md').read_text()):
        assert (root/link).exists(), link


def test_config_values_and_reference_coordinates():
    for stage, budget in enumerate(((30,500),(45,250),(45,400)), 1):
        spec = exp.load_stage(stage)
        assert (spec['training']['population'],spec['training']['generations']) == budget
        genome, unit = load_solution(exp.ROOT/'genomes'/exp.GENOMES[stage])
        assert exp.array_hash(unit) == spec['reference']['normalized_sha256']
        assert genome.controller.data == spec['configuration']
    first = exp.load_stage(1)
    initial = load_solution(exp.ROOT/'genomes'/exp.GENOMES[0])[1]
    assert initial.tobytes() == seed_coordinates(make_genome(first['configuration'])).tobytes()


def test_unknown_stage_and_wrong_stage_config_are_rejected():
    with pytest.raises(ValueError, match='stage'):
        exp.load_stage(0)
    with pytest.raises(ValueError, match='stage'):
        exp.load_stage(1, exp.ROOT/'configs/stage2.json')


def test_profile_can_be_loaded_for_single_thread_replay(monkeypatch):
    monkeypatch.setattr(exp.numba.config, 'NUMBA_NUM_THREADS', 1)
    assert exp.load_stage(1)['training']['workers'] == 10


def test_training_requires_explicit_parent_without_reading_archives(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Fresh training must not read a saved genome')
    monkeypatch.setattr(exp,'load_solution',forbidden)
    observed=[]
    monkeypatch.setattr(exp,'run_training',lambda *a,**kw:observed.append(kw['saved']))
    exp.train(exp.load_stage(1),tmp_path/'fresh')
    assert observed == [None]
    with pytest.raises(ValueError, match='require'):
        exp.train(exp.load_stage(2),tmp_path/'missing')
    with pytest.raises(ValueError, match='Stage 1'):
        exp.train(exp.load_stage(1),tmp_path/'wrong',tmp_path/'any.json')


def test_sweep_validation_only_selection_and_plan_does_not_train(tmp_path, monkeypatch):
    from A_balance.src import sweep
    def forbidden(*a,**kw):raise AssertionError('Plan-only started a process')
    monkeypatch.setattr(sweep.subprocess,'run',forbidden)
    plan=sweep.sweep(exp.load_stage(1),tmp_path/'absent',plan_only=True)
    assert len(plan['runs'])==135 and not (tmp_path/'absent').exists()
    rows=[dict(validation_fitness=.8,test_success=48,name='first'),
          dict(validation_fitness=.9,test_success=0,name='second'),
          dict(validation_fitness=.9,test_success=48,name='third')]
    assert select(rows)['name']=='second'


def test_small_real_sweep_saves_ranked_results(tmp_path, capsys):
    from A_balance.src.sweep import sweep
    spec = exp.load_stage(1)
    spec['sweep'] = dict(populations=[3,4], generations=[2])
    spec['training']['workers'] = 1
    result = sweep(spec, tmp_path/'grid', jobs=1, workers=1)
    assert result['status'] == 'completed' and result['completed'] == 2
    root = tmp_path/'grid'
    runs = [exp.read(root/f'G2/N{n}/result.json') for n in (3,4)]
    assert result['selected']['validation_fitness'] == max(r['validation_fitness'] for r in runs)
    assert (root/'best_genome.json').read_bytes() == (root/result['selected']['run']/'best_genome.json').read_bytes()
    progress = capsys.readouterr().err
    assert 'sweep runs' in progress and '0/2' in progress and '2/2' in progress
    assert '135' not in progress
    for log in (root/'logs').glob('*.log'):
        assert ': generations [' not in log.read_text()
