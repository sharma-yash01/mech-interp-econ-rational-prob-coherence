"""Cluster-paired summaries for the frozen Step 9 and Step 10 contrasts."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import interval, resample_indices
from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.causal_reporting import summarize
from econ_mechanistic.stage2a.scoring import effects


def ci(rows, values, *, settings, level=.95, stratify=True):
    if len({row['cluster_id'] for row in rows}) < 2:
        return None
    repetitions, seed = settings
    return interval(values, rows, repetitions=repetitions, seed=seed, level=level,
                    stratify=stratify)['ci']


def joint(rows, statistic, *, settings, stratify=True):
    if len({row['cluster_id'] for row in rows}) < 2:
        return None
    repetitions, seed = settings
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(repetitions):
        estimate = statistic(resample_indices(rows, rng, stratify))
        if estimate is None or not np.isfinite(estimate):
            return None
        results.append(estimate)
    return np.quantile(results, [.025, .975]).tolist()


def mean_effect(rows):
    return float(np.mean(effects(rows)[0]))


def causal(rows, controls, gates, settings, degradation):
    if len({row['cluster_id'] for row in rows}) < 2:
        return {'decision': 'UNRESOLVED', 'reason': 'insufficient_clusters'}
    ids = [row['pair_id'] for row in rows]
    if any([row['pair_id'] for row in group] != ids for group in controls.values()):
        raise Blocked('Causal controls do not match the observed pair inventory')
    repetitions, seed = settings
    return summarize(rows, permuted_statistics=[mean_effect(group) for name, group in controls.items()
                                                if name.startswith('permuted:')],
                     random_statistics=[mean_effect(group) for name, group in controls.items()
                                        if name.startswith('random:')],
                     degradation=degradation, repetitions=repetitions, seed=seed, stratify=True,
                     permuted_percentile=gates['das']['permuted_percentile'])


def cell_result(cell, rows, report, thresholds, settings):
    result = {'decision': 'UNRESOLVED'}
    if 'choice_logit_gap_change' not in report:
        return result
    delta = report['choice_logit_gap_change']
    lower, upper = report['cluster_bootstrap_95_ci']
    patch, reference = effects(rows)
    if cell == 1:
        def slope(indices):
            # A zero swap should imply zero patch effect. Fit the oriented slope through the origin.
            x, y = reference[indices], patch[indices]
            denominator = float(x @ x)
            return float(x @ y / denominator) if denominator > 0 else None

        bounds = joint(rows, slope, settings=settings)
        result.update(slope=slope(np.arange(len(rows))), slope_ci=bounds)
        if bounds is not None:
            passed = (delta >= thresholds['min_change'] and report['above_permuted_DAS_p95']
                      and bounds[0] <= thresholds['slope_ci_must_contain'] <= bounds[1]
                      and not bounds[0] <= thresholds['slope_ci_must_exclude'] <= bounds[1])
            result['decision'] = 'PASS' if passed else 'FAIL'
    elif cell == 2:
        bounds = ci(rows, patch, settings=settings, level=thresholds['tost_ci_level'])
        result['ci90'] = bounds
        if bounds is not None:
            bound = thresholds['bound']
            result['decision'] = 'PASS' if -bound < bounds[0] <= bounds[1] < bound else 'FAIL'
    elif any(row['predicted_change'] != 0 for row in rows):
        passed = delta >= thresholds['min_change'] and lower > 0
        if cell == 4:
            passed = passed and report['above_permuted_DAS_p95']
            result['contradicts_family'] = delta <= -thresholds['contradiction_min'] and upper < 0
        result['decision'] = 'PASS' if passed else 'FAIL'
    return result


def cell_ratio(first, second, gates, settings):
    rows = [*first, *second]
    values = effects(rows)[0]
    membership = np.array([row['cell'] for row in rows])
    ratios = gates['cells']['ratio']

    def ratio(indices):
        x, y = [values[indices[membership[indices] == cell]] for cell in (1, 2)]
        return float(abs(y.mean()/x.mean())) if len(x) and len(y) and x.mean() != 0 else None

    estimate = ratio(np.arange(len(rows)))
    first_ci = ci(first, effects(first)[0], settings=settings)
    eligible = (first_ci is not None and first_ci[0]*first_ci[1] > 0
                and abs(mean_effect(first)) >= ratios['delta1_min'])
    bounds = joint(rows, ratio, settings=settings) if eligible else None
    classification = 'unresolved'
    if bounds is not None:
        if bounds[1] <= ratios['value_like_max']:
            classification = 'value_like'
        elif bounds[0] >= ratios['cue_like_min']:
            classification = 'cue_like'
        elif ratios['value_like_max'] < bounds[0] <= bounds[1] < ratios['cue_like_min']:
            classification = 'mixed'
    return {'estimate': estimate, 'ci95': bounds, 'classification': classification}


def paired_fraction(rows, numerator, denominator, settings):
    numerator, denominator = np.asarray(numerator), np.asarray(denominator)

    def ratio(indices):
        base = float(np.mean(denominator[indices]))
        return float(np.mean(numerator[indices])/base) if base > 0 else None

    return {'estimate': ratio(np.arange(len(rows))), 'ci95': joint(rows, ratio, settings=settings)}


def cross_frame(rows, gates, settings):
    limits = gates['cross_frame']
    across, input_across = effects(rows)
    within, input_within = effects([{**row, 'patched_gap': row['within_gap'],
                                    'input_swap_gap': row['within_swap_gap']} for row in rows])

    def ratio(indices):
        a, b, c, d = [float(array[indices].sum()) for array in (across, input_across, within, input_within)]
        return a*d/(b*c) if b > 0 and c > 0 and d > 0 else None

    estimate = ratio(np.arange(len(rows)))
    bounds = joint(rows, ratio, settings=settings)
    decision, branch = 'UNRESOLVED', 'undefined_recovery'
    if estimate is not None and bounds is not None:
        if estimate >= limits['unit_free_ratio_min'] and bounds[0] > limits['unit_free_ci_lower_gt']:
            decision, branch = 'PASS', 'unit_free'
        elif estimate <= limits['frame_bound_max']:
            decision, branch = 'FAIL', 'frame_bound'
        else:
            decision, branch = 'BETWEEN', 'unresolved_frame'
    return {'estimate': estimate, 'ci95': bounds, 'decision': decision, 'branch': branch}


def removed_share(rows):
    def explained(column):
        gap = np.asarray([row[column] for row in rows])
        position = np.asarray([row['position_gap'] for row in rows])
        fitted = np.asarray([row['fitted_gap'] for row in rows])
        return float(np.sum((gap-position)**2-(gap-fitted)**2))

    clean = explained('baseline_gap')
    ablated = explained('patched_gap')
    return {'clean_explained': clean, 'ablated_explained': ablated,
            'removed_share': 1-ablated/clean if clean > 0 else None}


def necessity(rows, controls, gates, settings):
    observed = removed_share(rows)
    values = [removed_share(group)['removed_share'] for name, group in controls.items()
              if name.startswith('random:')]
    share = observed['removed_share']
    bounds = joint(rows, lambda ids: removed_share([rows[i] for i in ids])['removed_share'],
                   settings=settings) if share is not None else None
    upper = max(values) if values and None not in values else None
    limits = gates['necessity']
    decision = 'UNRESOLVED'
    if bounds is not None and upper is not None:
        decision = ('PASS' if share >= limits['winner_removed_min']
                    and upper <= limits['random_removed_max'] else 'FAIL')
    return {**observed, 'max_random_removed_share': upper, 'random_removed_shares': values,
            'ci95': bounds, 'decision': decision}


def bridge(rows, settings):
    def counts(indices):
        return [sum(row['disagrees'] == disagree and row['violation'] == violation for row in
                    (rows[i] for i in indices)) for disagree, violation in
                ((True, True), (True, False), (False, True), (False, False))]

    def odds(indices):
        a, b, c, d = counts(indices)
        return a*d/(b*c) if min(a, b, c, d) else None

    indices = np.arange(len(rows))
    a, b, c, d = counts(indices)
    return {'interpretation': 'correlational', 'odds_ratio': odds(indices),
            'ci95': joint(rows, odds, settings=settings, stratify=False), 'violations': a+c,
            'counts': [a, b, c, d], 'disagree_violation_rate': a/(a+b) if a+b else None,
            'agree_violation_rate': c/(c+d) if c+d else None}
