"""A: a symmetric untrained centre and strict cross-muscle bounds everywhere."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'topubsrc'
sys.path.insert(0, str(SOURCE))
import evolution
import run
from A_balance.src.experiment import make_banks
from genome import MIRROR_INDICES, load_solution
from verify import compare_runs

PROFILE = SOURCE / '../tests/fixtures/a_legacy/symmetric_start_cross01'
BASE = SOURCE / '../tests/fixtures/a_legacy/historical_small'
CAP = float(np.nextafter(.1, 0.))


def config(folder=PROFILE):
    return json.loads((folder / 'genome_cfg.json').read_text())


def test_only_cross_bounds_change_and_start_is_exactly_mirror_symmetric():
    old, new = config(BASE), config()
    assert {k:v for k,v in new.items() if k != 'parameters'} == {
        k:v for k,v in old.items() if k != 'parameters'}
    for i, field in enumerate(new['parameters']):
        assert field == ({**old['parameters'][i], 'minimum':0., 'maximum':CAP}
                         if i in (49,50) else old['parameters'][i])
    genome = evolution.make_genome(new)
    assert genome.size == 50 and not genome.controller.mirror_symmetry
    assert 'max_firing_rate_hz' not in new['simulation']
    physical = genome.decode(evolution.seed_coordinates(genome))[0]
    np.testing.assert_array_equal(physical, physical[MIRROR_INDICES])
    np.testing.assert_array_equal(physical[48:52].reshape(2,2), np.eye(2))
    saved, unit = load_solution(PROFILE / 'initial_genome.json')
    np.testing.assert_array_equal(saved.decode(unit)[0], physical)
    for bank, cases in make_banks(new).items():
        np.testing.assert_array_equal(cases, make_banks(old)[bank])


@pytest.mark.parametrize('size', [10,30,50,100])
def test_paired_initial_populations_only_change_physical_cross_weights(size):
    old, new = [evolution.make_genome(config(folder)) for folder in (BASE, PROFILE)]
    populations = [evolution.initial_population(evolution.seed_coordinates(g), size, np.random.default_rng(42))
                   for g in (old,new)]
    np.testing.assert_array_equal(*populations)
    a, b = [np.array([g.decode(unit)[0] for unit in population])
            for g, population in zip((old,new), populations)]
    keep = [i for i in range(52) if i not in (49,50)]
    np.testing.assert_array_equal(a[:,keep], b[:,keep])
    assert np.all((b[:,[49,50]] >= 0) & (b[:,[49,50]] < .1))
    assert np.any(b[1:] != b[1:][:,MIRROR_INDICES])  # Only the centre must be symmetric.


def test_strict_bounds_survive_endpoints_reproduction_and_seed_transfer():
    genome = evolution.make_genome(config())
    for unit in (np.zeros(genome.size), np.ones(genome.size)):
        p = genome.decode(unit)[0]
        assert np.all((p[[49,50]] >= 0) & (p[[49,50]] < .1))
    assert np.all(genome.decode(np.ones(genome.size))[0][[49,50]] == CAP)
    rng = np.random.default_rng(42)
    population = evolution.initial_population(evolution.seed_coordinates(genome), 50, rng)
    for _ in range(20):
        population = evolution.reproduce(population, rng.random(50), rng, .2, 1.)
        physical = np.array([genome.decode(row)[0] for row in population])
        assert np.all((physical[:,[49,50]] >= 0) & (physical[:,[49,50]] < .1))
    broad = evolution.make_genome(config(BASE))
    with pytest.raises(ValueError, match='does not fit'):
        evolution.seed_coordinates(genome, (broad, np.full(broad.size, .5)))


def test_requested_grid_plan_reports_actual_bound_and_starts_no_process(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Fresh plan must not load a trained genome or spawn workers')
    monkeypatch.setattr(evolution, 'load_solution', forbidden)
    monkeypatch.setattr(run.subprocess, 'run', forbidden)
    output = tmp_path / 'grid'
    plan = run.main(['grid', '--experiments', 'A', '--config', str(PROFILE / 'genome_cfg.json'),
        '--populations', '10','30','50','100', '--generation-range','200','200','1',
        '--seeds','42','--mutation-probabilities','.1','.3','.6','--initial-sigma','.1',
        '--workers','1','--output',str(output),'--plan-only'])
    assert plan['searches'] == 12 and plan['cross_output_upper_exclusive'] == .1
    assert not plan['archive_genomes_used'] and not output.exists()


def test_full_pipeline_archives_respect_bounds_and_repeat_exactly(tmp_path):
    output = tmp_path / 'grid'
    run.main(['grid','--experiments','A','--config',str(PROFILE / 'genome_cfg.json'),
        '--populations','3','--generation-range','3','3','1','--seeds','42',
        '--mutation-probabilities','.1','.6','--initial-sigma','.1',
        '--jobs','2','--workers','1','--output',str(output)])
    state = json.loads((output / 'study.json').read_text())
    assert state['status'] == 'completed' and state['completed'] == 2
    assert state['cross_output_upper_exclusive'] == .1 and state['initial_genome_mirror_symmetric']
    assert not state['mirror_symmetry_enforced'] and state['max_firing_rate_hz'] is None
    for item in state['runs']:
        folder = output / item['run']
        provenance = json.loads((folder / 'provenance.json').read_text())
        assert provenance['initialization'] == 'configuration' and not provenance['archive_genomes_used']
        for path in folder.rglob('*genome.json'):
            genome, unit = load_solution(path)
            p = genome.decode(unit)[0]
            assert np.all((p[[49,50]] >= 0) & (p[[49,50]] < .1))
        for name in ('initial_population.npz', 'validation_0003.npz', 'final_population.npz'):
            with np.load(folder / 'training' / name) as data:
                physical = np.array([genome.decode(row)[0] for row in data['normalized']])
                assert np.all(physical[:,[49,50]] < .1)
    readme = (output / 'README.md').read_text()
    assert 'output.P.0.1' in readme and str(CAP) in readme and 'Completed **2/2**' in readme
    verification = json.loads((output / 'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['test_episodes'] == 48
    first = output / state['runs'][0]['run']
    repeat = tmp_path / 'repeat'
    run.repeat(first, repeat, workers=2)
    assert compare_runs(first, repeat)['status'] == 'passed'
