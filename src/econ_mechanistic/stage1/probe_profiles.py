"""Deterministic probe profile primitives for the synthetic acceptance cases."""
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.metrics import r2_score

from econ_interp.shared.analysis.bootstrap import resample_indices
from econ_interp.shared.guards import Blocked


def grid_profile(grid, targets, predictions, rows, mask, *, behavioral_ci, min_gain, repetitions, seed):
    """Score prefit readouts on the validation subset and resample the grid argmax."""
    grid = np.asarray(grid, dtype=float)
    targets, predictions = np.asarray(targets, dtype=float), np.asarray(predictions, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if (len(set(grid)) != len(grid) or 1. not in grid or min(grid) <= 0 or repetitions < 2
            or targets.shape != (len(grid), len(rows)) or targets.shape != predictions.shape
            or mask.shape != (len(rows),) or not np.isfinite([targets, predictions]).all()):
        raise ValueError('Complete aligned settings required for a probe profile')
    selected = [row for row, retain in zip(rows, mask) if retain]
    if len({r['cluster_id'] for r in selected}) < 2:
        return {'decision': 'UNINFORMATIVE', 'reason': 'too_few_validation_clusters'}
    y, fitted = targets[:, mask], predictions[:, mask]

    def score(indices):
        if np.any(np.std(y[:, indices], axis=1) == 0):
            return None
        return [r2_score(a[indices], b[indices], force_finite=False) for a, b in zip(y, fitted)]

    point = score(np.arange(len(selected)))
    if point is None or point.count(max(point)) != 1:
        return {'decision': 'UNINFORMATIVE', 'reason': 'constant_target_or_tied_peak'}
    rng = np.random.default_rng(seed)
    peaks = []
    for _ in range(repetitions):
        draw = score(resample_indices(selected, rng, True))
        if draw is not None and draw.count(max(draw)) == 1:
            peaks.append(grid[int(np.argmax(draw))])
    location = float(grid[np.argmax(point)])
    gain = max(point)-point[list(grid).index(1.)]
    low, high = behavioral_ci
    interval = np.quantile(peaks, [.025, .975]).tolist() if len(peaks) == repetitions else None
    if interval is None or interval[1]-interval[0] > high-low:
        decision = 'UNINFORMATIVE'
    else:
        decision = 'PASS' if low <= location <= high and gain >= min_gain else 'FAIL'
    return {'decision': decision, 'n': len(selected), 'clusters': len({r['cluster_id'] for r in selected}),
            'grid': grid.tolist(), 'validation_r2': point, 'peak': location, 'peak_ci95': interval, 'gain_at_one': gain}


def rsa_power_curve(features, payoffs, grid):
    """Correlation of residual distances with absolute differences of powered magnitudes."""
    x, payoffs, grid = (np.asarray(value, dtype=float) for value in (features, payoffs, grid))
    if (x.ndim != 2 or payoffs.shape != (len(x),) or len(x) < 3 or np.any(payoffs < 0)
            or len(np.unique(grid)) != len(grid) or not (grid > 0).all()
            or not all(np.isfinite(a).all() for a in (x, payoffs, grid))):
        raise ValueError('RSA requires finite aligned vectors and nonnegative payoff magnitudes')
    residual = pdist(x)
    scores = []
    for power in grid:
        expected = pdist((payoffs**power)[:, None])
        if not np.std(expected) or not np.std(residual):
            raise Blocked('Constant distances leave number geometry unresolved')
        scores.append(float(np.corrcoef(expected, residual)[0, 1]))
    return {'grid': grid.tolist(), 'correlations': scores,
            'peak': float(grid[np.argmax(scores)]) if scores.count(max(scores)) == 1 else None}


def rsa_alpha_difference(features, payoffs, rows, grid, behavioral_draws, *, seed):
    """Fixture diagnostic for the bootstrap interval on behavioral minus RSA curvature."""
    if len(rows) != len(features) or len(behavioral_draws) < 2:
        raise ValueError('Aligned independent fixture bootstrap draws required')
    point = rsa_power_curve(features, payoffs, grid)
    rng = np.random.default_rng(seed)
    changes = []
    for alpha in behavioral_draws:
        idx = resample_indices(rows, rng, True)
        try:
            estimate = rsa_power_curve(np.asarray(features)[idx], np.asarray(payoffs)[idx], grid)['peak']
        except Blocked:
            estimate = None
        if estimate is not None:
            changes.append(float(alpha)-estimate)
    interval = np.quantile(changes, [.025, .975]).tolist() if len(changes) == len(behavioral_draws) else None
    return {**point, 'difference_ci95': interval, 'interpretation': 'correlational',
            'curvature_distinguished': bool(interval and (interval[0] > 0 or interval[1] < 0))}
