"""Historical A initialization, bank identity, checkpoint selection and replay."""
import hashlib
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
from genome import file_hash, load_solution
from verify import compare_runs

PROFILE = SOURCE / '../tests/fixtures/a_legacy/historical_small'
CONFIG = PROFILE / 'genome_cfg.json'


def configuration():
    return json.loads(CONFIG.read_text())


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype='<f8').tobytes()).hexdigest()


def test_original_git_blob_and_all_parameter_fields_are_preserved():
    assert file_hash(PROFILE / 'original_genome_cfg.json') == (
        '526f900d681965328ccbcf53a48d3054c6ac2903817e84abb9c3b96a2b754f35')
    config = configuration()
    original = json.loads((PROFILE / 'original_genome_cfg.json').read_text())
    assert config['parameters'] == original['parameters']
    assert config['mechanics'] == original['mechanics']
    assert 'max_firing_rate_hz' not in config['simulation']
    genome = evolution.make_genome(config)
    assert genome.size == 50
    copied, unit = load_solution(PROFILE / 'initial_genome.json')
    np.testing.assert_array_equal(copied.decode(unit)[0], genome.decode(evolution.seed_coordinates(genome))[0])
    np.testing.assert_array_equal(unit, evolution.seed_coordinates(genome))


@pytest.mark.parametrize('size,expected', [
    (10, '9bec9837ca79c6eaf4fedf5fb5ab7a9107eba7ce8fce47c67dab7a7a3fb064d8'),
    (30, 'dbe7c4eb0f583faf335486288a34544f9312f2b03374a0ea6f2522e1e0cbf52d'),
    (50, 'eb99075454e8b793721b2291cc43b63f943c0b79180adbf0c0cd2bef77c18a51'),
    (100, '473dfce9407f7334e04bcf4eff794793e2c76890606fa00270b2415b0ab78399'),
])
def test_population_matches_execution_of_original_54c0e79_code(size, expected):
    genome = evolution.make_genome(configuration())
    population = evolution.initial_population(
        evolution.seed_coordinates(genome), size, np.random.default_rng(42))
    assert digest(population) == expected


def test_all_three_banks_match_execution_of_original_ee2162e_code():
    expected = {
        'training': (12, 'd564532ba3f9c4f4b205bb6c9d3eb9b36cd117eef07532041b4ca8ce553c3b15'),
        'validation': (24, 'd4c2151aa6bb0a8932ffd5455d39c659b768dab94313a105e86465326abafbce'),
        'test': (48, '435b058c854bbbfe1db170817afcbf6c758b38a719a70a94eedb33bd0b98c5ed'),
    }
    for name, bank in make_banks(configuration()).items():
        count, reference = expected[name]
        assert bank.shape == (count, 5) and digest(bank) == reference
        assert np.all(np.abs(np.degrees(bank[:, 1])) <= 8)
        assert np.all(bank[:count//2, 3] == -1)
        assert np.all((bank[count//2:, 3] >= 4) & (bank[count//2:, 3] <= 6))
    with pytest.raises(ValueError, match='protocol'):
        config = configuration()
        config['simulation']['bank_protocol'] = 'typo'
        make_banks(config)


def test_validation_uses_only_checkpoint_populations_even_if_baseline_is_better(tmp_path, monkeypatch):
    config = configuration()
    config['historical_protocol']['validation_generations'] = [3, 7]
    settings = json.loads((PROFILE / 'training.json').read_text())
    settings.update(population=3, generations=7, validation_every=1, workers=1)
    banks = make_banks(config)
    validations = []

    def evaluate(genome, population, cases, duration):
        assert cases is not banks['test'], 'Test bank must never guide selection'
        scores = np.arange(len(population)) * .01 + .1
        if cases is banks['validation']:
            validations.append(len(population))
            scores += 10 if len(population) == 1 else len(validations)
        metrics = np.zeros((len(population), len(cases), 13))
        metrics[:, :, 0] = scores[:, None]
        return scores, metrics

    monkeypatch.setattr(evolution, 'evaluate_population', evaluate)
    winner = evolution.train_phase(evolution.make_genome(config), banks, settings, tmp_path)
    assert validations == [1, 3, 3]
    assert winner['generation'] == 7 and winner['fitness'] < 10
    assert sorted(p.name for p in tmp_path.glob('validation_*.npz')) == [
        'validation_0003.npz', 'validation_0007.npz']
    assert not (tmp_path / 'best_genomes/g0000_genome.json').exists()
    selection = json.loads((tmp_path / 'selection.json').read_text())
    assert selection['rate_limit_feasible'] is None
    assert selection['test_used_for_selection'] is False


def test_historical_grid_is_explicit_and_plan_only_does_not_start_training(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('No trained genomes or subprocesses in a fresh plan')
    monkeypatch.setattr(evolution, 'load_solution', forbidden)
    monkeypatch.setattr(run.subprocess, 'run', forbidden)
    output = tmp_path / 'grid'
    report = run.main(['grid', '--experiments', 'A', '--config', str(CONFIG),
        '--populations', '10', '30', '50', '100', '--generation-range', '200', '200', '1',
        '--seeds', '42', '--mutation-probabilities', '.1', '.3', '.6',
        '--initial-sigma', '.1', '--workers', '1', '--output', str(output), '--plan-only'])
    assert report['searches'] == 12 and report['profiles'] == ['A:configured']
    assert report['initialization'] == 'configuration' and not report['archive_genomes_used']
    assert not output.exists()
    with pytest.raises(SystemExit):
        run.main(['grid', '--experiments', 'A', '--output', str(output), '--plan-only'])
    assert not output.exists()


def test_full_narrow_pipeline_and_repeat_are_exact_without_rate_constraint(tmp_path):
    output = tmp_path / 'grid'
    # A short GA budget but full 10-second episodes and complete 12/24/48 banks.
    run.main(['grid', '--experiments', 'A', '--config', str(CONFIG),
        '--populations', '3', '--generation-range', '3', '3', '1', '--seeds', '42',
        '--mutation-probabilities', '.1', '.3', '--initial-sigma', '.1',
        '--workers', '1', '--jobs', '2', '--output', str(output)])
    state = json.loads((output / 'study.json').read_text())
    assert state['status'] == 'completed' and state['completed'] == state['expected'] == 2
    assert state['max_firing_rate_hz'] is None  # No hard ISI limit; the new mean-rate penalty is soft.
    assert state['firing_rate_used_for_selection'] and state['coactivity_used_for_selection']
    assert state['cross_output_upper_exclusive'] is None and not state['archive_genomes_used']
    reference_banks = make_banks(configuration())
    initial_populations = []
    for item in state['runs']:
        folder = output / item['run']
        provenance = json.loads((folder / 'provenance.json').read_text())
        assert provenance['initialization'] == 'configuration' and not provenance['archive_genomes_used']
        assert not (folder / 'source_genome.json').exists()
        assert not (folder / 'training/validation_0001.npz').exists()
        with np.load(folder / 'training/cases.npz') as banks:
            for name, expected in reference_banks.items():
                np.testing.assert_array_equal(banks[name], expected)
        with np.load(folder / 'training/initial_population.npz') as data:
            initial_populations.append(data['normalized'].copy())
        result = json.loads((folder / 'result.json').read_text())
        assert [result[b]['cases'] for b in reference_banks] == [12, 24, 48]
        assert result['selected_generation'] == 3 and 'rate_limit_feasible' not in result
    np.testing.assert_array_equal(*initial_populations)
    verification = json.loads((output / 'verification.json').read_text())
    assert verification['status'] == 'passed' and verification['test_episodes'] == 48
    assert verification['results'][0]['max_absolute_metric_difference'] == 0
    assert 'Completed **2/2**' in (output / 'README.md').read_text()
    first = output / state['runs'][0]['run']
    repeated = tmp_path / 'repeat'
    run.repeat(first, repeated, workers=2)
    assert compare_runs(first, repeated)['status'] == 'passed'
