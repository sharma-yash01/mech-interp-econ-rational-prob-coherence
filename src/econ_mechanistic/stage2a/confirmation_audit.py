"""Frozen-rank projection audits on the preregistered dissociation subset."""
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from econ_interp.shared.analysis.bootstrap import resample_indices


CUES = ('max_payoff', 'min_payoff', 'probability_of_minimum', 'chance_of_winning')


def rank_identity(rows, gates, *, repetitions, seed):
    if not rows:
        return {'decision': 'UNRESOLVED', 'reason': 'no_eligible_projections'}
    shapes = {np.asarray(r['projection']).shape for r in rows}
    if len(shapes) != 1:
        return {'decision': 'UNRESOLVED', 'reason': 'unequal_projection_shapes'}
    shape = shapes.pop()
    if not shape:
        return _rank_identity(rows, gates, repetitions=repetitions, seed=seed)
    positions = [_rank_identity([{**r, 'projection': r['projection'][i]} for r in rows], gates,
                                repetitions=repetitions, seed=seed) for i in range(shape[0])]
    decisions = {item['decision'] for item in positions}
    return {'decision': 'FAIL' if 'FAIL' in decisions else 'PASS' if decisions == {'PASS'} else 'UNRESOLVED',
            'positions': positions}


def _rank_identity(rows, gates, *, repetitions, seed):
    if len({row['cluster_id'] for row in rows}) < 2:
        return {'decision': 'UNRESOLVED', 'reason': 'too_few_clusters'}
    features = {key: np.asarray([r[key] for r in rows]) for key in ('projection', 'utility', 'ev', *CUES)}

    def rho(left, right):
        if len(left) < 2 or np.ptp(left) == 0 or np.ptp(right) == 0:
            return np.nan
        return spearmanr(left, right).statistic

    def scores(indices):
        x = features['projection'][indices]
        return np.asarray([rho(x, features[key][indices]) for key in ('utility', 'ev', *CUES)])

    observed = scores(np.arange(len(rows)))
    rng = np.random.default_rng(seed)
    draws = np.asarray([scores(resample_indices(rows, rng, stratify=True)) for _ in range(repetitions)])
    strata = defaultdict(list)
    for i, row in enumerate(rows):
        strata[row['max_payoff']].append(i)
    within = [rho(features['projection'][indices], features['utility'][indices])
              for indices in strata.values() if len({rows[i]['cluster_id'] for i in indices}) >= 2]
    if not within or not np.isfinite(observed).all() or not np.isfinite(draws).all() or not np.isfinite(within).all():
        return {'decision': 'UNRESOLVED', 'reason': 'undefined_rank_correlation'}
    differences = np.quantile(draws[:, :1]-draws[:, 1:], [.025, .975], axis=0).T
    minimum = gates['within_maxpayoff_strata_spearman_min']
    decision = ('PASS' if (differences[:, 0] > 0).all() and min(within) >= minimum else
                'FAIL' if (differences[:, 1] < 0).any() else 'UNRESOLVED')
    return {'decision': decision, 'utility_spearman': float(observed[0]), 'within_maxpayoff': list(map(float, within)),
            'paired_ci95': dict(zip(('ev', *CUES), differences.tolist(), strict=True))}


def content_audit(rows, gates, *, repetitions, seed):
    """Cross-fit reduced and full cue models; bootstrap paired held-out errors."""
    clusters = np.asarray([r['cluster_id'] for r in rows])
    if len(set(clusters)) < 5:
        return {'decision': 'UNRESOLVED', 'reason': 'too_few_clusters'}
    utility = np.asarray([r['utility'] for r in rows]).reshape(-1, 1)
    if len({np.asarray(r['projection']).shape for r in rows}) != 1:
        return {'decision': 'UNRESOLVED', 'reason': 'unequal_projection_shapes'}
    projection = np.asarray([r['projection'] for r in rows])
    targets = np.asarray([[r[key] for key in CUES] for r in rows])
    reduced, expanded = np.empty_like(targets, dtype=float), np.empty_like(targets, dtype=float)
    for train, heldout in GroupKFold(n_splits=5).split(utility, groups=clusters):
        if len(np.unique(utility[train])) < 5:
            return {'decision': 'UNRESOLVED', 'reason': 'too_few_distinct_utility_values'}
        # Natural cubic spline basis with linear tails outside the boundary knots.
        knots = np.linspace(utility[train].min(), utility[train].max(), 5)

        def natural(values):
            x = values.ravel()
            penultimate, boundary = knots[-2:]

            def divided(knot):
                return (np.maximum(x-knot, 0)**3-np.maximum(x-boundary, 0)**3)/(boundary-knot)

            return np.column_stack([x, *(divided(k)-divided(penultimate) for k in knots[:-2])])

        train_u, heldout_u = natural(utility[train]), natural(utility[heldout])
        train_full = np.column_stack([train_u, projection[train]])
        heldout_full = np.column_stack([heldout_u, projection[heldout]])
        reduced[heldout] = (targets[heldout]-LinearRegression().fit(train_u, targets[train]).predict(heldout_u))**2
        expanded[heldout] = (targets[heldout]-LinearRegression().fit(train_full, targets[train]).predict(heldout_full))**2

    def partial(indices):
        base = reduced[indices].sum(axis=0)
        return np.divide((reduced[indices]-expanded[indices]).sum(axis=0), base,
                         out=np.full(len(CUES), np.nan), where=base > 0)

    estimates = partial(np.arange(len(rows)))
    rng = np.random.default_rng(seed)
    draws = [partial(resample_indices(rows, rng, stratify=True)) for _ in range(repetitions)]
    if not np.isfinite(estimates).all() or not np.isfinite(draws).all():
        return {'decision': 'UNRESOLVED', 'reason': 'undefined_partial_r2'}
    intervals = np.quantile(draws, [.025, .975], axis=0).T
    passed = (estimates <= gates['pass_partial_r2_max']).all() and (intervals[:, 1] <= gates['pass_upper_ci_max']).all()
    return {'decision': 'PASS' if passed else 'FAIL' if (estimates >= gates['cue_min']).any() else 'UNRESOLVED',
            'cues': {cue: {'partial_r2': float(value), 'ci95': bounds.tolist()}
                     for cue, value, bounds in zip(CUES, estimates, intervals, strict=True)}}
