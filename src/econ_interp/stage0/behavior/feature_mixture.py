"""Recorded DEF-17 feature-scored extension; supports unseen gain lotteries.

This is a study extension, not a reproduction of free-item Bradley–Terry.
Training-only unique-lottery scaling is saved with every fitted model.
"""
import numpy as np
from fractions import Fraction
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.shared.lotteries import Lottery


def canonical_lottery(option):
    masses = {}
    for p, x in option['outcomes']:
        p, x = Fraction(p), Fraction(x)
        if p < 0:
            raise ValueError('Negative lottery probability')
        masses[x] = masses.get(x, Fraction(0)) + p
    return Lottery(tuple((p, x) for x, p in sorted(masses.items()) if p)).as_dict()


def features(option, scale):
    if scale <= 0:
        raise ValueError('Positive payoff scale required')
    masses = {}
    for p, x in Lottery.from_dict(canonical_lottery(option)).outcomes:
        masses[float(x)] = masses.get(float(x), 0.) + float(p)
    masses = {x: p for x, p in masses.items() if p > 0}
    if not masses or min(masses) < 0:
        raise ValueError('Feature mixture is defined on nonnegative gain lotteries')
    x = np.array(sorted(masses)) / scale
    p = np.array([masses[v] for v in sorted(masses)])
    return np.array([p @ x, p @ (x*x), p @ np.sqrt(x), x.min(), x.max(),
                     p[0], p[-1], p.max(), p[x > 0].sum(), float(len(x) == 1)])


def matrix(rows, fitted):
    mean, scale = np.asarray(fitted['feature_mean']), np.asarray(fitted['feature_scale'])
    payoff_scale = fitted['payoff_scale']
    a = np.array([features(r['a'], payoff_scale) for r in rows])
    b = np.array([features(r['b'], payoff_scale) for r in rows])
    active = np.asarray(fitted['feature_active'], dtype=bool)
    return ((a - mean) / scale - (b - mean) / scale) * active


def unpack(theta, components, width):
    end = components * width
    beta = theta[:end].reshape(components, width)
    position, label, lapse = theta[end:end+3]
    logits = np.r_[theta[end+3:], 0.]
    weights = np.exp(logits - logsumexp(logits))
    return beta, position, label, lapse, weights


def objective(theta, x, sign, label_sign, observed, components):
    beta, position, label, lapse, weights = unpack(theta, components, x.shape[1])
    z = x @ beta.T + position * sign[:, None] + label * label_sign[:, None]
    # Log-space mixture likelihood remains finite for saturated components.
    logw = np.log(weights)
    logq = -np.logaddexp(0, -z)
    lognq = -np.logaddexp(0, z)
    logp = np.logaddexp(np.log1p(-lapse) + logsumexp(logq + logw, axis=1), np.log(lapse/2))
    lognp = np.logaddexp(np.log1p(-lapse) + logsumexp(lognq + logw, axis=1), np.log(lapse/2))
    loss = -np.mean(observed * logp + (1-observed) * lognp)
    q = expit(z)
    mix = q @ weights
    p = np.exp(logp)
    derivative = (p-observed) / (p*np.exp(lognp)) / len(x)
    dz = derivative[:, None] * (1-lapse) * weights * q * (1-q)
    dbeta = dz.T @ x
    dposition = np.sum(dz * sign[:, None])
    dlabel = np.sum(dz * label_sign[:, None])
    dlapse = np.sum(derivative * (.5-mix))
    dweights = np.sum(derivative[:, None]*(1-lapse)*weights*(q-mix[:, None]), axis=0)[:-1]
    return float(loss), np.r_[dbeta.ravel(), dposition, dlabel, dlapse, dweights]


def fit(rows, *, components, seed, specification):
    if components not in {2, 3} or not rows or any(r['split'] != 'pilot' for r in rows):
        raise ValueError('Feature mixture fits K=2/3 to pilot rows only')
    spec = specification
    f = spec['features']
    unique = {digest(canonical_lottery(r[key])): canonical_lottery(r[key]) for r in rows for key in ('a', 'b')}
    values = np.array([features(unique[k], f['payoff_scale']) for k in sorted(unique)])
    mean, sd = values.mean(axis=0), values.std(axis=0)
    active = sd > 0
    sd[~active] = 1.
    base = {'kind': 'feature_scored_Bradley_Terry_mixture', 'components': components,
            'feature_mean': mean.tolist(), 'feature_scale': sd.tolist(), 'feature_active': active.tolist(),
            'payoff_scale': f['payoff_scale'], 'fit_splits': ['pilot'], 'seed': seed,
            'training_rows_sha256': digest(rows), 'specification_sha256': digest(spec)}
    x = matrix(rows, base)
    sign = np.array([r['a_first_sign'] for r in rows], dtype=float)
    label_sign = np.array([r['a_label_sign'] for r in rows], dtype=float)
    y = np.array([r['observed_probability'] for r in rows], dtype=float)
    if not np.isfinite(y).all() or np.any((y < 0) | (y > 1)) or not set(sign) <= {-1, 1}:
        raise ValueError('Finite conditional probabilities and listing signs required')
    if set(label_sign) != {-1, 1}:
        raise ValueError('A label term needs rows from both label assignments')
    bounds = f['parameter_bounds']
    full_bounds = ([tuple(bounds['beta'])] * (components*x.shape[1]) +
                   [tuple(bounds['position']), tuple(bounds['label']), tuple(bounds['lapse'])] +
                   [tuple(bounds['weight_logits'])] * (components-1))
    rng = np.random.default_rng(seed)
    attempts, candidates = [], []
    for restart in range(spec['restarts']):
        initial = np.r_[rng.normal(0, spec['initial_beta_sd'], components*x.shape[1]),
                        spec['initial_position'], spec['initial_label'], spec['initial_lapse'], np.zeros(components-1)]
        result = minimize(objective, initial, args=(x, sign, label_sign, y, components), jac=True,
                          bounds=full_bounds, method=spec['optimizer']['method'], options=spec['optimizer']['options'])
        finite = bool(np.isfinite(result.fun) and np.isfinite(result.x).all())
        attempts.append({'restart': restart, 'converged': bool(result.success and finite),
                         'loss': float(result.fun) if finite else None, 'message': str(result.message),
                         'iterations': int(result.nit)})
        if result.success and finite:
            candidates.append((float(result.fun), restart, result.x))
    if not candidates:
        from econ_interp.shared.guards import FitFailure
        raise FitFailure('No converged feature mixture; no substitute rival result',
                         {**base, 'attempts': attempts, 'converged_count': 0, 'measurement_status': 'NUMERICAL_FAILURE'})
    loss, restart, theta = min(candidates, key=lambda item: item[:2])
    beta, position, label, lapse, weights = unpack(theta, components, x.shape[1])
    return {**base, 'beta': beta.tolist(), 'position': float(position), 'label': float(label), 'lapse': float(lapse),
            'weights': weights.tolist(), 'loss': loss, 'restart': restart, 'attempts': attempts}


def component_probabilities(rows, fitted):
    x = matrix(rows, fitted)
    signs = np.array([r['a_first_sign'] for r in rows])
    label_signs = np.array([r['a_label_sign'] for r in rows])
    return expit(x @ np.asarray(fitted['beta']).T + fitted['position'] * signs[:, None]
                 + fitted['label'] * label_signs[:, None])


def predict(row, fitted):
    mix = component_probabilities([row], fitted)[0] @ np.asarray(fitted['weights'])
    return float((1-fitted['lapse'])*mix + fitted['lapse']/2)


def dominant_scope(rows, fitted):
    weights = np.asarray(fitted['weights'])
    indices = np.flatnonzero(weights == weights.max())
    if len(indices) != 1:
        raise Blocked('Tied dominant mixture component')
    probabilities = component_probabilities(rows, fitted)[:, indices[0]]
    return [r['id'] for r, p in zip(rows, probabilities)
            if p != .5 and r['observed_probability'] != .5
            and (p > .5) == (r['observed_probability'] > .5)]
