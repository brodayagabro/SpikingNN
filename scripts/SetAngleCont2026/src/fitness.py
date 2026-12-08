"""D tracking reduction with the same coactivation/rate penalties as A/B/C.

The first nine columns retain D tracking semantics; counts/rates refer to the
configured steady tracking window. Legacy D fitness remains in evolution.py.
"""
import numpy as np
from numba import njit
FITNESS_VERSION = 'D_tracking_v2_rate_quad'
FITNESS_PROTOCOL = dict(fitness_version=FITNESS_VERSION, activity_penalty_version='v3_rate_quad',
    lam=.15,w_coact=.7,w_rate=.3,f_cap=50.,f_scale=25.,eps=1e-9,score_floor=-.999,
    zero_lambda_policy='exact legacy reduction, without the floor',
    rate_penalty='quadratic soft penalty; not a hard frequency constraint')


def _reduce_score(scores):
    """Old reduction: 0.5 mean + 0.3 worst-quarter mean + 0.2 minimum."""
    scores = np.sort(np.asarray(scores, dtype=float))
    tail = max(1, int(np.ceil(len(scores) / 4)))
    return .5 * scores.mean() + .3 * scores[:tail].mean() + .2 * scores[0]


def _reduce_penalty(p):
    """Penalty reduction: 0.5 mean + 0.3 largest-quarter mean + 0.2 maximum."""
    p = np.sort(np.asarray(p, dtype=float))[::-1]
    tail = max(1, int(np.ceil(len(p) / 4)))
    return .5 * p.mean() + .3 * p[:tail].mean() + .2 * p[0]


def _coactivation_penalty(n1, n2, eps=1e-9):
    """P1 = abs(n1-n2)/(n1+n2+eps), with exactly 1 if either count is zero.

    Counts must be finite and nonnegative, eps positive and finite. Both silent
    neurons receive 1; equal positive counts receive 0. Nonzero counts follow
    the eps-regularized formula. This balances counts, not spike coincidence.
    """
    n1, n2 = np.broadcast_arrays(np.asarray(n1, dtype=float), np.asarray(n2, dtype=float))
    if (not np.isfinite(eps) or eps <= 0 or not np.isfinite(n1).all() or
            not np.isfinite(n2).all() or np.any(n1 < 0) or np.any(n2 < 0)):
        raise ValueError('Spike counts must be finite and nonnegative; eps must be positive and finite')
    total = n1 + n2
    p = np.ones_like(total, dtype=float)
    both = (n1 > 0) & (n2 > 0)
    p[both] = np.abs(n1[both] - n2[both]) / (total[both] + eps)
    return p


@njit(cache=True, inline='always')
def _rate_penalty_scalar(f1, f2, f_cap=50.0, f_scale=25.0):
    """Allocation-free P2 for validated finite rates and positive cap/scale.

    P2=0 below cap, min(((max(f1,f2)-cap)/scale)**2, 1) above.
    Test saturation before dividing/squaring to avoid overflow at huge rates
    or tiny scales. This scalar kernel is callable in Numba nopython code.
    """
    excess = max(f1, f2) - f_cap
    if excess <= 0.:
        return 0.
    if excess >= f_scale:
        return 1.
    x = excess / f_scale
    return min(x * x, 1.)


@njit(cache=True)
def _rate_penalties(f1, f2, f_cap, f_scale):
    """Allocate one output for the bank, using scalar arithmetic per episode."""
    result = np.empty(f1.shape, dtype=np.float64)
    for i in range(f1.size):
        result.flat[i] = _rate_penalty_scalar(f1.flat[i], f2.flat[i], f_cap, f_scale)
    return result


def _validate_rate_scale(f_scale):
    if (isinstance(f_scale, (bool, np.bool_)) or
            not isinstance(f_scale, (int, float, np.integer, np.floating)) or
            not np.isfinite(f_scale) or f_scale <= 0):
        raise ValueError('f_scale must be positive and finite')


def _rate_penalty(f1, f2, f_cap=50.0, f_scale=25.0):
    """Quadratic P2: min((positive_part(max(f1,f2)-f_cap)/f_scale)**2, 1).

    Rates must be finite and nonnegative, f_cap positive and finite. The
    scale f_scale is positive and finite, independently of f_cap. P2 is in
    [0,1], monotone, zero with zero derivative at f_cap, and saturated at
    f_cap+f_scale (75 Hz by default). Broadcasting is supported; the Numba
    kernel uses scalar arithmetic without allocating arrays per episode.
    This is a soft penalty and does not change the minimum-ISI sentinel.
    """
    _validate_rate_scale(f_scale)
    f1, f2 = np.asarray(f1, dtype=float), np.asarray(f2, dtype=float)
    shape = np.broadcast_shapes(f1.shape, f2.shape)
    # Explicit read-only views avoid NumPy's writeable-broadcast deprecation
    # when Numba inspects the inputs, without changing the caller's flags.
    f1, f2 = np.broadcast_to(f1, shape), np.broadcast_to(f2, shape)
    if (not np.isfinite(f_cap) or f_cap <= 0 or not np.isfinite(f1).all() or
            not np.isfinite(f2).all() or np.any(f1 < 0) or np.any(f2 < 0)):
        raise ValueError('Rates must be finite and nonnegative; f_cap must be positive and finite')
    return _rate_penalties(f1, f2, f_cap, f_scale)


def _validate_fitness_parameters(lam, w_coact, w_rate, f_cap, f_scale):
    _validate_rate_scale(f_scale)
    values = (lam, w_coact, w_rate, f_cap)
    if (any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in values)
            or not np.isfinite(values).all() or lam < 0 or f_cap <= 0 or
            w_coact < 0 or w_rate < 0 or not np.isclose(w_coact+w_rate, 1., rtol=0, atol=1e-9)):
        raise ValueError('Require lam >= 0, f_cap > 0 and nonnegative finite weights summing to 1 within 1e-9')


def fitness_parameters(config):
    """Resolve optional config['fitness'] overrides for a reproducible comparison."""
    keys = ('lam', 'w_coact', 'w_rate', 'f_cap', 'f_scale')
    overrides = config.get('fitness', {})
    if not isinstance(overrides, dict) or set(overrides)-set(keys):
        raise ValueError('fitness configuration accepts only lam, w_coact, w_rate, f_cap, f_scale')
    parameters = {key: overrides.get(key, FITNESS_PROTOCOL[key]) for key in keys}
    _validate_fitness_parameters(**parameters)
    return parameters


def fitness_metadata(config):
    """Record the objective separately from the unchanged physical-model version."""
    return dict(FITNESS_PROTOCOL, **fitness_parameters(config))


def fitness(metrics, lam=0.15, w_coact=0.7, w_rate=0.3, f_cap=50.0, f_scale=25.0):
    """Score a nonempty finite K x 13 matrix, preserving the score < -1 sentinel.

    Columns: 0 episode score; 1..8 unchanged auxiliary metrics; 9/10 spike
    counts n1/n2; 11/12 mean rates f1/f2 = n1/n2 divided by fitness_window_s.
    A sentinel episode returns the worst raw score BEFORE calling penalties.
    Otherwise return max(-0.999, _reduce_score(scores) - lam *
    _reduce_penalty(w_coact*P1 + w_rate*P2)). Penalty reduction emphasizes the
    largest quarter, while score reduction emphasizes the smallest quarter.
    Weights must be nonnegative and sum to 1 within 1e-9 (absolute tolerance).
    lam is a constant nonnegative scale; f_cap is a positive soft threshold.
    P2 is quadratic, saturated at f_cap+f_scale; f_scale must be positive
    and finite. All configuration validation precedes the sentinel check.

    At lam=0 return the old reduction exactly, including -1. This deliberate
    compatibility exception disables the floor for the unpenalized control;
    at lam>0 non-sentinel results never enter [-1, -0.999).
    Counts/rates are supplied by the integrator; they do not alter column 0.
    """
    metrics = np.asarray(metrics, dtype=float)
    if metrics.ndim != 2 or not len(metrics) or metrics.shape[1] != 13:
        raise ValueError("Expected a nonempty K x 13 matrix of episode metrics")
    if not np.isfinite(metrics).all():
        raise ValueError("Episode metrics must be finite")
    _validate_fitness_parameters(lam, w_coact, w_rate, f_cap, f_scale)
    scores = metrics[:,0]
    worst = scores.min()
    if worst < -1.:
        return float(worst)
    base = _reduce_score(scores)
    if lam == 0:
        return float(base)
    p_coact = _coactivation_penalty(metrics[:,9], metrics[:,10])
    p_rate = _rate_penalty(metrics[:,11], metrics[:,12], f_cap, f_scale)
    episode_penalty = w_coact * p_coact + w_rate * p_rate
    result = base - lam * _reduce_penalty(episode_penalty)
    return float(max(-.999, result))
