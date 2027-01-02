"""Cluster-bootstrap p values and the registered Holm adjustment for secondary comparisons."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import resample_indices
from econ_interp.shared.guards import Blocked


FAMILY = ('chance_of_winning', 'utility_curve', 'ev_plus_chance', 'transfer')


def bootstrap_p(values, rows, *, repetitions, seed, stratify=True):
    """Two-sided p value for a zero mean. None when clusters cannot be resampled."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise Blocked('Secondary comparisons need finite paired values')
    if len({row['cluster_id'] for row in rows}) < 2:
        return None
    rng = np.random.default_rng(seed)
    means = np.array([values[resample_indices(rows, rng, stratify)].mean() for _ in range(repetitions)])
    tail = min((means <= 0).sum(), (means >= 0).sum())
    return float(min(1., 2*(tail+1)/(repetitions+1)))


def holm(p_values, *, alpha):
    """Adjust the complete registered family. An unavailable comparison counts as p = 1."""
    if set(p_values) != set(FAMILY):
        raise Blocked('Holm adjustment requires the four registered secondary comparisons')
    filled = {name: 1. if value is None else value for name, value in p_values.items()}
    if any(not 0 <= value <= 1 for value in filled.values()):
        raise Blocked('Invalid secondary p value')
    ordered = sorted(FAMILY, key=lambda name: (filled[name], FAMILY.index(name)))
    result, running = {}, 0.
    for rank, name in enumerate(ordered):
        running = max(running, min(1., (len(FAMILY)-rank)*filled[name]))
        result[name] = {'p': p_values[name], 'p_holm': running, 'reject': running <= alpha,
                        'available': p_values[name] is not None}
    return result
