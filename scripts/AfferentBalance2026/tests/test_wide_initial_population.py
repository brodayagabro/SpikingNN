"""Initial coverage and probability cooling reach real training and saved repeats."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'topubsrc'
sys.path.insert(0, str(SOURCE))
import evolution
import run
from genome import file_hash, load_solution
from verify import compare_runs

CONFIG = Path(__file__).parent / 'fixtures/b_legacy/fixed_tau_71_130_restoring_feedback/genome_cfg.json'


@pytest.mark.parametrize('sigma', [0., -1., float('nan'), float('inf'), True, None])
def test_invalid_initial_dispersion_rejected_without_random_draws(sigma):
    rng = np.random.default_rng(42)
    before = rng.bit_generator.state
    with pytest.raises(ValueError):
        evolution.initial_population(np.full(44, .5), 10, rng, sigma=sigma)
    assert rng.bit_generator.state == before


def test_wider_initial_cohort_covers_domain_and_keeps_immigrants_and_fixed_genes():
    genome = evolution.make_genome(json.loads(CONFIG.read_text()))
    center = evolution.seed_coordinates(genome)
    narrow = evolution.initial_population(center, 50, np.random.default_rng(42))
    wide = evolution.initial_population(center, 50, np.random.default_rng(42), sigma=1.)
    np.testing.assert_array_equal(wide[0], narrow[0])
    np.testing.assert_array_equal(wide[-12:], narrow[-12:])
    assert wide[1:38].std(axis=0).mean() > 2*narrow[1:38].std(axis=0).mean()
    assert np.all((wide >= 0) & (wide <= 1))
    rng = np.random.default_rng(19)
    for _ in range(4):
        physical = np.array([genome.decode(row)[0] for row in wide])
        np.testing.assert_array_equal(physical[:,[19,20,26,27]], np.tile([71,130,71,130], (50,1)))
        assert np.all(np.abs(physical[:,[8,11]]) <= .2)
        assert np.all(physical[:,[49,50]] < .1)
        assert np.all(np.abs(physical[:,[31,34,37,40]]) <= 50)
        wide = evolution.reproduce(wide, rng.random(50), rng, .2, .7)


def test_cooling_controls_actual_reproduction_and_resume(monkeypatch):
    center = np.linspace(.2, .8, 8)
    schedule = evolution.Schedule(.2, .015, .7, .1)
    probabilities = []
    original = evolution.reproduce

    def measured(population, scores, rng, sigma, probability):
        probabilities.append(probability)
        return original(population, scores, rng, sigma, probability)

    monkeypatch.setattr(evolution, 'reproduce', measured)

    def evaluate(population):
        scores = -((population-.4)**2).sum(axis=1)
        return scores, np.zeros((len(population), 2, 13))

    checkpoint = {}

    def observe(g, population, scores, metrics, history, rng):
        if g == 2:
            checkpoint.update(population=population.copy(), scores=scores.copy(), generation=g,
                              history=[dict(row) for row in history], rng_state=rng)

    full = evolution.optimize(center, evaluate, size=10, generations=5, seed=42,
                              initial_sigma=1., schedule=schedule, on_state=observe)
    np.testing.assert_allclose(probabilities, [.6121320343559643, .4, .18786796564403577, .1])
    probabilities.clear()
    resumed = evolution.optimize(center, evaluate, size=10, generations=5, seed=42,
                                 initial_sigma=1., schedule=schedule, resume_state=checkpoint)
    np.testing.assert_array_equal(full[0], resumed[0])
    np.testing.assert_array_equal(full[1], resumed[1])
    assert full[-1] == resumed[-1]
    np.testing.assert_allclose(probabilities, [.4, .18786796564403577, .1])


def test_requested_axes_and_invalid_endpoints(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Plan-only must not load a trained genome or launch a process')
    monkeypatch.setattr(evolution, 'load_solution', forbidden)
    monkeypatch.setattr(run.subprocess, 'run', forbidden)
    output = tmp_path/'absent'
    result = run.main(['grid','--experiments','B','--config',str(CONFIG),
                      '--population-range','10','50','10','--generation-range','100','500','50',
                      '--seeds','42','--mutation-probabilities','.1','.2','.3','.4','.5','.6','.7',
                      '--mutation-probability-end','.1','--initial-sigma','1.',
                      '--workers','1','--output',str(output),'--plan-only'])
    specs = run.grid_specs(**result['grid'])
    assert len(specs) == 315
    assert sum(s['population']*s['generations'] for _,_,s in specs) == 2_835_000
    assert all(s['initial_sigma']==1. and s['mutation_probability_end']==.1 for _,_,s in specs)
    assert not result['archive_genomes_used'] and not output.exists()
    for end in (-.1, .2, float('nan'), True):
        with pytest.raises(ValueError):
            run.grid_specs(mutation_probabilities=(.1,.7), mutation_probability_end=end)


def test_full_episode_pipeline_cools_and_repeats_exactly(tmp_path):
    guarded = [SOURCE/'README.md', SOURCE/'B_balance/README.md', CONFIG,
               SOURCE/'B_balance/genomes/01_initial_B.json']
    before = {p:file_hash(p) for p in guarded}
    output = tmp_path/'grid'
    run.main(['grid','--experiments','B','--config',str(CONFIG),
              '--population-range','3','3','1','--generation-range','3','3','1',
              '--seeds','42','--mutation-probabilities','.1','.7',
              '--mutation-probability-end','.1','--initial-sigma','1.',
              '--workers','1','--jobs','2','--output',str(output)])
    state = json.loads((output/'study.json').read_text())
    assert state['status']=='completed' and state['completed']==2
    assert not state['archive_genomes_used']
    readme = (output/'README.md').read_text()
    assert '--initial-sigma 1.0' in readme and '--mutation-probability-end 0.1' in readme
    assert 'initial_sigma=1.0' in readme and 'p снижается' in readme
    assert 'Initial σ' in readme and 'p start → end' in readme
    config = json.loads(CONFIG.read_text())
    genome = evolution.make_genome(config)
    expected = evolution.initial_population(evolution.seed_coordinates(genome),3,
                                            np.random.default_rng(42),sigma=1.)
    for item in state['runs']:
        folder = output/item['run']
        settings = json.loads((folder/'training.json').read_text())
        assert settings['initial_sigma']==1. and settings['mutation_probability_end']==.1
        provenance = json.loads((folder/'provenance.json').read_text())
        assert provenance['initialization']=='configuration' and not provenance['archive_genomes_used']
        assert not (folder/'source_genome.json').exists()
        with np.load(folder/'training/initial_population.npz') as data:
            np.testing.assert_array_equal(data['normalized'],expected)
        with (folder/'training/history.csv').open() as stream:
            history = list(csv.DictReader(stream))
        start = settings['mutation_probability']
        np.testing.assert_allclose([float(r['mutation_probability']) for r in history],
                                   [start, .5*(start+.1), .1])
        selected = json.loads((folder/'training/selection.json').read_text())
        assert selected['initial_sigma']==1. and selected['mutation_probability_end']==.1
        solution, z = load_solution(folder/'best_genome.json')
        np.testing.assert_array_equal(solution.decode(z)[0][[19,20,26,27]], [71,130,71,130])
    first = output/state['runs'][1]['run']
    run.repeat(first,tmp_path/'repeat',workers=2)
    assert compare_runs(first,tmp_path/'repeat')['status']=='passed'
    verification = json.loads((output/'verification.json').read_text())
    assert verification['status']=='passed' and verification['test_episodes']==96
    assert verification['results'][0]['max_absolute_metric_difference']==0
    leaderboard = json.loads((output/'leaderboard.json').read_text())
    assert leaderboard['leaders'][0]['initial_sigma']==1.
    assert leaderboard['leaders'][0]['mutation_probability_end']==.1
    assert {p:file_hash(p) for p in guarded} == before
