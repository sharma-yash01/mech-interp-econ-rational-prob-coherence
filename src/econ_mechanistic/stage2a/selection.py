"""Validation-only finalist comparison. Ties remain unresolved."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked


def select_target(rows, predictions, story_consistent, *, gates, seed):
    """Predictions: target -> three seed vectors of baseline-adjusted IA.

    The caller supplies each target's already selected validation configuration.
    No test input or favorable seed may enter this comparison.
    """
    if not rows or any(r['split'] != 'validation' for r in rows):
        raise Blocked('Finalist selection requires validation rows only')
    if set(predictions) != set(story_consistent) or len(predictions) < 2:
        raise ValueError('All declared rivals and their story sets required')
    matrices, masks, eligible = {}, {}, []
    for target, values in predictions.items():
        matrix = np.asarray(values, dtype=float)
        mask = np.asarray(story_consistent[target], dtype=bool)
        if matrix.shape != (3, len(rows)) or mask.shape != (len(rows),) or not np.isfinite(matrix).all():
            raise ValueError('Three complete finite finalist seed vectors required')
        matrices[target], masks[target] = matrix, mask
        if mask.mean() >= gates['das']['story_consistent_min_share']:
            eligible.append(target)
    common = np.logical_and.reduce(list(masks.values()))
    selected_rows = [r for r, keep in zip(rows, common) if keep]
    if len({r['cluster_id'] for r in selected_rows}) < 2:
        return {'decision': 'UNRESOLVED', 'reason': 'Insufficient common story-consistent clusters'}
    comparisons, winners = {}, []
    for target in eligible:
        comparisons[target] = {}
        for other in matrices:
            if target == other:
                continue
            diff = (matrices[target].mean(axis=0)-matrices[other].mean(axis=0))[common]
            comparisons[target][other] = interval(diff, selected_rows,
                repetitions=gates['bootstrap']['gate_B'], level=gates['das']['finalist_paired_ci_level'],
                seed=seed, stratify=True)
        if all(v['ci'][0] > 0 for v in comparisons[target].values()):
            winners.append(target)
    return {'decision': 'PASS' if len(winners) == 1 else 'UNRESOLVED',
            'winner': winners[0] if len(winners) == 1 else None,
            'comparisons': comparisons, 'intersection_count': int(common.sum()),
            'validation_count': len(rows), 'story_shares': {k: float(v.mean()) for k, v in masks.items()},
            'story_counts': {k: int(v.sum()) for k, v in masks.items()}}
