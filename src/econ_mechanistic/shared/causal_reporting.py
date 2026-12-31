"""Mandatory causal reporting payload; missing controls never imply a PASS."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_mechanistic.stage2a.scoring import effects, recovery


def summarize(rows, *, permuted_statistics, random_statistics, degradation, repetitions, seed, stratify, permuted_percentile=95):
    if not rows or not permuted_statistics or not random_statistics:
        raise Blocked('Causal report requires paired observations and both control families')
    if degradation.get('decision') not in {'PASS', 'FAIL', 'BETWEEN', 'UNRESOLVED'}:
        raise Blocked('Missing degradation evidence')
    if len({r['model_revision'] for r in rows}) != 1:
        raise Blocked('Cannot pool causal models')
    fixture = all(r.get('split') in {None, 'fixture'} for r in rows)
    effect, inputs = effects(rows, unoriented_fixture=fixture)
    ratio = recovery(rows, repetitions=repetitions, seed=seed, unoriented_fixture=fixture)
    result = interval(effect, rows, repetitions=repetitions, level=.95, seed=seed, stratify=stratify)
    reference = float(np.mean(inputs))
    if not np.isfinite(reference) or not np.isfinite(permuted_statistics).all() or not np.isfinite(random_statistics).all():
        raise ValueError('Nonfinite control or input-swap statistic')
    p95 = float(np.percentile(permuted_statistics, permuted_percentile))
    return {'choice_logit_gap_change': result['mean'], 'cluster_bootstrap_95_ci': result['ci'],
            'clusters': result['clusters'], 'permuted_DAS_p95': p95,
            'above_permuted_DAS_p95': result['mean'] > p95,
            'matched_random_statistics': list(map(float, random_statistics)), 'degradation': degradation,
            'input_swap_effect': reference, 'input_swap_fraction': ratio['estimate'],
            'input_swap_fraction_ci95': ratio['ci95'],
            'ratio_status': 'DEFINED' if ratio['estimate'] is not None else 'UNRESOLVED_REFERENCE',
            'scientific_pass': False}
