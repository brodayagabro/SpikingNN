"""Fitness v3: quadratic rate penalty, sentinel and unchanged dynamics."""
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numba
import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / 'topubsrc'
sys.path.insert(0, str(SOURCE))
import model
from evolution import make_genome, seed_coordinates, initial_population

FIXTURE = json.loads((Path(__file__).parent / 'fixtures/fitness_metrics_v1.json').read_text())


def metrics(scores=(1., 1., 1.), n1=40, n2=40, f1=20, f2=20):
    result = np.zeros((len(scores), 13))
    result[:, 0] = scores
    result[:, 9:] = n1, n2, f1, f2
    return result


def legacy_fitness(m):
    # Frozen original bank reduction, independent of the production helper.
    scores = np.sort(m[:, 0])
    if scores[0] < -1.:
        return float(scores[0])
    tail = max(1, int(np.ceil(len(scores)/4)))
    return float(.5*scores.mean()+.3*scores[:tail].mean()+.2*scores[0])


@pytest.mark.parametrize('f_scale', [1e-300, 25., 50., 1e300])
def test_sentinel_does_not_call_either_penalty(monkeypatch, f_scale):
    def forbidden(*args, **kwargs):
        raise AssertionError('Sentinel must return before penalties')
    monkeypatch.setattr(model, '_coactivation_penalty', forbidden)
    monkeypatch.setattr(model, '_rate_penalty', forbidden)
    assert model.fitness(metrics([-2, 0, 0], n1=100, n2=0, f1=1e300, f2=0), f_scale=f_scale) == -2.


def test_ideal_and_silent_neuron():
    assert model.fitness(metrics()) == pytest.approx(1., abs=1e-12)
    assert model.fitness(metrics(n1=100, n2=0, f1=100, f2=0)) == pytest.approx(.85, abs=1e-12)
    assert model.fitness(metrics(n1=0, n2=0, f1=0, f2=0)) == pytest.approx(.895)


@pytest.mark.parametrize('rate,penalty', [(0, 0), (20, 0), (25, 0), (49.9, 0), (50, 0),
                                       (55, .04), (60, .16), (62.5, .25), (65, .36),
                                       (70, .64), (75, 1), (100, 1), (1000, 1)])
def test_frequency_quadratic_threshold_and_saturation(rate, penalty):
    assert model._rate_penalty(rate, rate) == pytest.approx(penalty, abs=1e-12)
    # Positive equal counts isolate the frequency penalty.
    assert model.fitness(metrics(f1=rate, f2=rate)) == pytest.approx(1-.15*.3*penalty)


def test_count_symmetry_and_exact_zero_cases():
    p = model._coactivation_penalty(np.array([0, 1, 0, 30, 10, 10]),
                                    np.array([0, 0, 1, 10, 30, 10]))
    np.testing.assert_array_equal(p[:3], [1., 1., 1.])
    assert p[3] == p[4] == 20/(40+1e-9)
    assert p[5] == 0
    assert model._coactivation_penalty(100, 0) == 1.


def test_penalty_reduction_emphasizes_largest_quarter():
    p = np.array([.1, .2, .9, .3, .5])
    assert model._reduce_penalty(p) == .5*p.mean()+.3*np.mean([.9,.5])+.2*.9
    assert model._reduce_score(p) == .5*np.sort(p).mean()+.3*np.mean([.1,.2])+.2*.1


def test_non_sentinel_floor_and_explicit_zero_lambda_compatibility():
    m = metrics([-1., -1.], n1=100, n2=0, f1=100, f2=0)
    assert model.fitness(m) == -.999
    assert model.fitness(m, lam=0) == -1.
    for base in np.linspace(-1, -.8, 31):
        assert model.fitness(metrics([base], n2=0)) >= -.999
    m[0, 0] = np.nextafter(-1., -np.inf)
    assert model.fitness(m) == m[0, 0]


@pytest.mark.parametrize('f_scale', [1e-300, 25., 50., 1e300])
def test_zero_lambda_is_bitwise_legacy_even_at_boundary(f_scale):
    rng = np.random.default_rng(42)
    for scores in ([1], [-1], [-2, 0, 0], [-1, -.99], *[rng.uniform(-1, 1, k) for k in range(1, 70)]):
        m = metrics(scores, n2=0, f1=1000)
        assert model.fitness(m, lam=0, f_scale=f_scale).hex() == legacy_fitness(m).hex()


@pytest.mark.parametrize('m', [np.zeros((3, 9)), np.zeros((0, 13)), np.zeros(13),
                              np.zeros((1, 2, 13)), np.full((1, 13), np.nan),
                              np.full((1, 13), np.inf)])
def test_invalid_metrics_raise(m):
    with pytest.raises(ValueError):
        model.fitness(m)


@pytest.mark.parametrize('kwargs', [dict(w_coact=.6), dict(w_rate=.4), dict(w_rate=-.1, w_coact=1.1),
                                   dict(lam=-1), dict(f_cap=0), dict(f_cap=np.inf), dict(lam=True)])
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        model.fitness(metrics(), **kwargs)
    with pytest.raises(ValueError):
        model.fitness_parameters({'fitness': kwargs})


def test_weight_tolerance_and_config_defaults():
    model.fitness(metrics(), w_rate=.3+5e-10)
    with pytest.raises(ValueError):
        model.fitness(metrics(), w_rate=.3+2e-9)
    assert model.fitness_parameters({}) == dict(lam=.15, w_coact=.7, w_rate=.3, f_cap=50., f_scale=25.)
    with pytest.raises(ValueError):
        model.fitness_parameters({'fitness': {'lambda': 0}})


@pytest.mark.parametrize('f_scale', [0., -1., np.nan, np.inf, -np.inf, True, '25', None])
def test_invalid_scale_rejected_before_sentinel_or_zero_lambda(f_scale):
    for lam in (0., .15):
        with pytest.raises(ValueError, match='f_scale'):
            model.fitness(metrics([-2, 0]), lam=lam, f_scale=f_scale)
    with pytest.raises(ValueError, match='f_scale'):
        model._rate_penalty(20, 20, f_scale=f_scale)
    with pytest.raises(ValueError, match='f_scale'):
        model.fitness_parameters({'fitness': {'f_scale': f_scale}})


@pytest.mark.parametrize('key', ['rate_power', 'shape', 'f_scal'])
def test_no_configurable_exponent_or_unknown_keys(key):
    with pytest.raises(ValueError, match='fitness configuration'):
        model.fitness_parameters({'fitness': {key: 2}})


def test_four_key_configuration_uses_new_scale_and_version():
    old = dict(lam=.15, w_coact=.7, w_rate=.3, f_cap=50.)
    effective = model.fitness_parameters({'fitness': old})
    assert effective == {**old, 'f_scale': 25.}
    metadata = model.fitness_metadata({'fitness': old})
    assert metadata['fitness_version'] == metadata['version'] == 'v3_rate_quad'
    # With equal positive counts at 70 Hz the former linear P2 was 0.4.
    assert model.fitness(metrics(f1=70, f2=70), **effective) == pytest.approx(1-.15*.3*.64)
    assert model.fitness(metrics(f1=70, f2=70), **effective) != 1-.15*.3*.4
    assert model._rate_penalty(70, 0, f_scale=50) == pytest.approx(.16)


def test_monotonicity_continuity_and_quadratic_saturation():
    rates = np.arange(0, 200.5, .5)
    penalties = model._rate_penalty(rates, 0.)
    assert np.all(np.diff(penalties) >= 0)
    assert np.all((penalties >= 0) & (penalties <= 1))
    assert model._rate_penalty(50, 0) == 0
    h = 1e-7
    assert float(model._rate_penalty(50+h, 0))/h < 1e-8
    assert model._rate_penalty(50-h, 0) == 0
    assert model.fitness(metrics(f1=75, f2=75)).hex() == model.fitness(metrics(f1=1000, f2=1000)).hex()


def test_broadcast_does_not_change_input_flags_or_emit_warnings():
    a = np.array([50., 60., 70., 75.])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        result = model._rate_penalty(a, 0.)
    assert a.flags.writeable
    np.testing.assert_allclose(result, [0., .16, .64, 1.], atol=1e-12)


def test_extreme_rates_and_scales_stay_bounded_without_overflow():
    rates = np.array([0., 50., np.nextafter(50., np.inf), 75., 1e200, np.finfo(float).max])
    for scale in (np.nextafter(0., 1.), 25., np.finfo(float).max):
        with np.errstate(all='raise'):
            penalty = model._rate_penalty(rates, rates[::-1], f_scale=scale)
        assert np.isfinite(penalty).all() and np.all((penalty >= 0) & (penalty <= 1))
        combined = .7*model._coactivation_penalty(np.arange(len(rates)), 0) + .3*penalty
        assert 0 <= model._reduce_penalty(combined) <= 1
        for rate in rates:
            assert model.fitness(metrics([-1.], n2=0, f1=rate), f_scale=scale) >= -.999


def test_rate_kernel_compiles_in_nopython_serial_and_parallel():
    @numba.njit
    def serial(rates):
        out = np.empty(len(rates))
        for i in range(len(rates)):
            out[i] = model._rate_penalty_scalar(rates[i,0], rates[i,1], 50., 25.)
        return out

    @numba.njit(parallel=True)
    def parallel(rates):
        out = np.empty(len(rates))
        for i in numba.prange(len(rates)):
            out[i] = model._rate_penalty_scalar(rates[i,0], rates[i,1], 50., 25.)
        return out

    rates = np.random.default_rng(42).uniform(0, 200, (100,2))
    old_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', numba.core.errors.NumbaWarning)
            expected = serial(rates)
            np.testing.assert_array_equal(expected, parallel(rates))
            np.testing.assert_array_equal(expected, model._rate_penalty(rates[:,0], rates[:,1]))
        assert not [w for w in caught if issubclass(w.category, numba.core.errors.NumbaWarning)]
    finally:
        numba.set_num_threads(old_threads)
    assert serial.nopython_signatures and parallel.nopython_signatures


def test_random_population_fitness_is_identical_serial_and_parallel():
    config = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/genome_cfg.json').read_text())
    config['simulation']['fitness_window_s'] = .02
    genome = make_genome(config)
    population = initial_population(seed_coordinates(genome), 8, np.random.default_rng(42))
    rng = np.random.default_rng(73)
    cases = np.zeros((5,5))
    cases[:,1:3] = rng.uniform(-.1,.1,(5,2))
    cases[:,3] = -1
    old_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        serial = model.evaluate_population(genome, population, cases, .05)
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        parallel = model.evaluate_population(genome, population, cases, .05)
    finally:
        numba.set_num_threads(old_threads)
    for a,b in zip(serial,parallel):
        np.testing.assert_array_equal(a,b)
    assert serial[1].shape == (8,5,13)


@pytest.mark.parametrize('case', FIXTURE['cases'], ids=lambda c: c['name'])
def test_integrator_preserves_frozen_metrics_and_trace(case):
    args = {key: case[key] for key in ('currents', 'duration_s', 'fitness_window_s', 'max_firing_rate_hz')}
    m, trace = model.simulate(case['physical'], case['case'], case['mechanics'], stride=1, **args)
    assert m.shape == (13,) and np.isfinite(m).all()
    np.testing.assert_array_equal(m[:9], case['metrics'])
    assert list(trace.shape) == case['trace_shape']
    assert hashlib.sha256(np.asarray(trace, dtype='<f8').tobytes()).hexdigest() == case['trace_sha256']
    late_start = round(max(0., case['duration_s']-case['fitness_window_s'])*10000)
    n = np.count_nonzero(trace[1:][late_start:, 19:21] > 0, axis=0)
    np.testing.assert_array_equal(m[9:11], n)
    np.testing.assert_array_equal(m[11:13], n/case['fitness_window_s'])
    for stride in (0, 7):
        other, _ = model.simulate(case['physical'], case['case'], case['mechanics'], stride=stride, **args)
        np.testing.assert_array_equal(m, other)
    if 'numerical_failure' not in case['name']:
        measured = model.measure_trace(trace[1:], initial_theta=case['case'][1], **{
            key: case[key] for key in ('duration_s','fitness_window_s','max_firing_rate_hz')})
        np.testing.assert_allclose(m, measured, rtol=1e-12, atol=1e-12)


def test_window_start_is_exclusive_and_end_inclusive():
    trace = np.zeros((1000, len(model.TRACE_COLUMNS)))
    trace[:, 0] = np.arange(1, 1001)/10000
    # Planned window (0.05, 0.1]: exclude the spike exactly at its start.
    trace[[498, 499, 500, 999], 19] = 1
    trace[[499, 999], 20] = 1
    m = model.measure_trace(trace, duration_s=.1, fitness_window_s=.05)
    np.testing.assert_array_equal(m[9:], [2, 1, 40, 20])
    with pytest.raises(ValueError, match='full-resolution'):
        model.measure_trace(trace[::2], duration_s=.1, fitness_window_s=.05)


def test_parallel_numba_13_columns_without_new_warnings():
    row = FIXTURE['cases'][0]
    physical = np.array([row['physical'], row['physical']])
    cases = np.array([row['case'], row['case']])
    currents = np.broadcast_to(row['currents'], (2, 2, 2)).copy()
    old_threads = numba.get_num_threads()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', numba.core.errors.NumbaWarning)
            numba.set_num_threads(1)
            serial = model._population_metrics(physical, currents, cases, np.array(row['mechanics']), .12, .035)
            numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
            parallel = model._population_metrics(physical, currents, cases, np.array(row['mechanics']), .12, .035)
        assert not [w for w in caught if issubclass(w.category, numba.core.errors.NumbaWarning)]
    finally:
        numba.set_num_threads(old_threads)
    assert serial.shape == (2, 2, 13)
    np.testing.assert_array_equal(serial, parallel)
    np.testing.assert_array_equal(serial[:, :, 11:], serial[:, :, 9:11]/.035)
    np.testing.assert_array_equal(serial[0,0,:9], row['metrics'])


def test_configured_lambda_changes_only_objective_not_population_or_metrics():
    config = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/genome_cfg.json').read_text())
    config['simulation']['fitness_window_s'] = .01
    measurements, populations = [], []
    old_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        for lam in (0., .15):
            config['fitness'] = {'lam': lam}
            genome = make_genome(config)
            population = initial_population(seed_coordinates(genome), 3, np.random.default_rng(42))
            populations.append(population)
            measurements.append(model.evaluate_population(genome, population, np.array([[0,.02,.01,-1,0]]), .02))
    finally:
        numba.set_num_threads(old_threads)
    np.testing.assert_array_equal(*populations)
    np.testing.assert_array_equal(measurements[0][1], measurements[1][1])
    assert np.any(measurements[0][0] > measurements[1][0])
    for lam, (scores, measured) in zip((0., .15), measurements):
        np.testing.assert_array_equal(scores, [model.fitness(m, lam=lam) for m in measured])


def test_legacy_nine_column_references_are_checked_explicitly(tmp_path):
    from A_balance.src.experiment import make_banks
    from genome import file_hash, write_json
    from verify import verify
    from run import activity
    config = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/genome_cfg.json').read_text())
    config['simulation'].update(duration_s=.02, fitness_window_s=.01)
    genome = make_genome(config)
    unit = seed_coordinates(genome)
    genome.save(tmp_path/'best_genome.json', unit)
    banks = make_banks(config)
    old_threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        scores, measured = model.evaluate_population(genome, unit[None], banks['test'], .02)
    finally:
        numba.set_num_threads(old_threads)
    raw = legacy_fitness(measured[0])
    np.savez_compressed(tmp_path/'test_metrics.npz', cases=banks['test'], metrics=measured[0,:,:9], scores=[raw])
    (tmp_path/'training').mkdir()
    np.savez_compressed(tmp_path/'training/cases.npz', **banks)
    catalogue = tmp_path/'catalogue.json'
    write_json(catalogue, [dict(genome=str(tmp_path/'best_genome.json'),
        published_file_sha256=file_hash(tmp_path/'best_genome.json'),
        reference_metrics=str(tmp_path/'test_metrics.npz'),
        reference_metrics_sha256=file_hash(tmp_path/'test_metrics.npz'),
        test_success=int(measured[0,:,5].sum()), experiment='A', domain='legacy test')])
    report = verify(workers=1, catalogue=catalogue)['results'][0]
    assert report['reference_metric_columns'] == 9
    assert not report['fitness_comparable'] and report['recomputed_reference_fitness'] is None
    assert report['reference_fitness'] == raw
    assert report['current_fitness'] == scores[0]
    assert report['current_fitness'] != report['reference_fitness']
    audit = activity(tmp_path)
    assert audit['compared_metric_columns'] == 9 and audit['legacy_metrics']


@pytest.mark.parametrize('version', ['coactivation-rate50-v1', 'v2_rate_linear', None, 'v3_rate_quad'])
def test_verification_labels_incompatible_archived_fitness(tmp_path, monkeypatch, capsys, version):
    from A_balance.src.experiment import make_banks
    from genome import file_hash, write_json
    import verify
    config = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/genome_cfg.json').read_text())
    genome = make_genome(config)
    unit = seed_coordinates(genome)
    metadata = {} if version is None else {'fitness_protocol': {'version': version}}
    genome.save(tmp_path/'genome.json', unit, **metadata)
    banks = make_banks(config)
    measured = metrics(np.ones(len(banks['test'])), n1=140, n2=140, f1=70, f2=70)
    current = model.fitness(measured)
    archived = current if version == model.FITNESS_VERSION else 1-.15*.3*.4
    reference = tmp_path/'reference.npz'
    np.savez_compressed(reference, metrics=measured, scores=[archived], cases=banks['test'])
    catalogue = tmp_path/'catalogue.json'
    item = dict(genome=str(tmp_path/'genome.json'), published_file_sha256=file_hash(tmp_path/'genome.json'),
                reference_metrics=str(reference), reference_metrics_sha256=file_hash(reference),
                test_success=0, experiment='A', domain='version check')
    write_json(catalogue, [item])
    before = {p: file_hash(p) for p in (reference, catalogue, tmp_path/'genome.json')}
    monkeypatch.setattr(verify, 'evaluate_population', lambda *args: (np.array([current]), measured[None]))
    report = verify.verify(catalogue=catalogue)
    row = report['results'][0]
    assert row['current_fitness'] == row['recomputed_reference_fitness'] == current
    assert row['reference_fitness'] == archived
    if version == model.FITNESS_VERSION:
        assert report['status'] == 'passed' and row['fitness_comparable']
        assert row['reference_fitness_verified']
        # A current-version archive must still fail on a changed saved score.
        np.savez_compressed(reference, metrics=measured, scores=[archived+.01], cases=banks['test'])
        write_json(catalogue, [{**item, 'reference_metrics_sha256': file_hash(reference)}])
        with pytest.raises(AssertionError):
            verify.verify(catalogue=catalogue)
    else:
        assert report['status'] == 'metrics_passed_fitness_incomparable'
        assert not row['fitness_comparable'] and not row['reference_fitness_verified']
        assert verify.FITNESS_INCOMPARABLE in capsys.readouterr().out
        assert all(file_hash(p) == digest for p,digest in before.items())


def test_compare_runs_rejects_other_fitness_versions_explicitly(tmp_path):
    from genome import write_json
    from verify import compare_runs, FITNESS_INCOMPARABLE
    for name,version in [('old','v2_rate_linear'),('new','v3_rate_quad')]:
        (tmp_path/name).mkdir()
        write_json(tmp_path/name/'result.json', {'fitness_version': version})
    with pytest.raises(ValueError, match=FITNESS_INCOMPARABLE):
        compare_runs(tmp_path/'old', tmp_path/'new')


@pytest.mark.parametrize('scale', [None, 12.5])
def test_training_records_effective_five_parameters_and_version(tmp_path, scale):
    from A_balance.src.experiment import make_banks
    from evolution import run_training
    config = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/genome_cfg.json').read_text())
    config['simulation'].update(duration_s=.02, fitness_window_s=.01)
    if scale is not None:
        config['fitness'] = {'f_scale': scale}
    settings = json.loads((SOURCE/'../tests/fixtures/a_legacy/symmetric_start_cross01/training.json').read_text())
    settings.update(population=3, generations=2, workers=1)
    output = tmp_path/'training'
    old_threads = numba.get_num_threads()
    try:
        run_training(config, settings, output, make_banks)
    finally:
        numba.set_num_threads(old_threads)
    records = [json.loads((output/name).read_text()) for name in ('result.json','provenance.json')]
    best = [output/'best_genome.json',output/'training/best_genome.json',
            *output.glob('training/best_genomes/*.json')]
    assert len(best) >= 3
    records += [json.loads(path.read_text())['metadata'] for path in best]
    for record in records:
        assert record['fitness_version'] == 'v3_rate_quad'
        protocol = record['fitness_protocol']
        assert protocol['fitness_version'] == 'v3_rate_quad'
        assert {key:protocol[key] for key in ('lam','w_coact','w_rate','f_cap','f_scale')} == {
            'lam': .15, 'w_coact': .7, 'w_rate': .3, 'f_cap': 50., 'f_scale':25. if scale is None else scale}
