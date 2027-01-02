"""D33 orientation and cluster-pooled input-swap recovery."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_mechanistic.stage1.screen import pooled_ratio


def effects(rows, *, unoriented_fixture=False):
    directions = []
    for row in rows:
        key = 'max_payoff_change' if row.get('cell') == 2 else 'predicted_change'
        if key not in row and not unoriented_fixture:
            raise Blocked(f'D33 requires a frozen {key} for every pair')
        delta = row.get(key, 1.)
        if not np.isfinite(delta):
            raise Blocked('Nonfinite D33 prediction')
        directions.append(np.sign(delta))
    base = np.asarray([r['baseline_gap'] for r in rows])
    return (directions * (np.asarray([r['patched_gap'] for r in rows]) - base),
            directions * (np.asarray([r['input_swap_gap'] for r in rows]) - base))


def recovery(rows, *, repetitions, seed, unoriented_fixture=False):
    patch, reference = effects(rows, unoriented_fixture=unoriented_fixture)
    return pooled_ratio(rows, patch, reference, repetitions=repetitions, seed=seed)


def swap_oriented(rows):
    return [dict(row, predicted_change=-1. if row['input_swap_gap'] < row['baseline_gap'] else 1.)
            for row in rows]


def ev_cell3_equivalence(rows, thresholds, *, repetitions, seed):
    """K15 decides on patch minus EV prediction. The older test against zero stays beside it."""
    def judge(values):
        result = {'decision': 'UNRESOLVED', 'mean': None, 'ci': None, 'bound': thresholds['bound'],
                  'confidence_level': thresholds['tost_ci_level'], 'n': len(rows)}
        if len({row['cluster_id'] for row in rows}) >= 2:
            stats = interval(values, rows, repetitions=repetitions, seed=seed,
                             level=thresholds['tost_ci_level'], stratify=True)
            result.update(mean=stats['mean'], ci=stats['ci'])
            low, high = stats['ci']
            bound = thresholds['bound']
            result['decision'] = ('PASS' if -bound < low <= high < bound else
                                  'FAIL' if low >= bound or high <= -bound else 'UNRESOLVED')
        return result

    if any(not np.isfinite(row.get('predicted_change', np.nan)) for row in rows):
        raise Blocked('K15 requires the frozen EV prediction for every Cell 3 pair')
    oriented = swap_oriented(rows)
    patch, _ = effects(oriented)
    predicted = np.asarray([row['predicted_change']*side['predicted_change']
                            for row, side in zip(rows, oriented, strict=True)])
    return {**judge(patch-predicted), 'test': 'patch_minus_ev_prediction',
            'predicted_mean': float(predicted.mean()) if len(rows) else None,
            'zero_centered': judge(patch)}
