"""Mandatory causal reporting payload; missing controls never imply a PASS."""
import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked


def summarize(rows, *, permuted_statistics, random_statistics, degradation, repetitions, seed, stratify):
    if not rows or not permuted_statistics or not random_statistics:
        raise Blocked('Causal report requires paired observations and both control families')
    if degradation.get('decision') not in {'PASS', 'FAIL', 'BETWEEN', 'UNRESOLVED'}:
        raise Blocked('Missing degradation evidence')
    if len({r['model_revision'] for r in rows}) != 1:
        raise Blocked('Cannot pool causal models')
    effect = [r['patched_gap']-r['baseline_gap'] for r in rows]
    inputs = [r['input_swap_gap']-r['baseline_gap'] for r in rows]
    result = interval(effect, rows, repetitions=repetitions, level=.95, seed=seed, stratify=stratify)
    reference = float(np.mean(inputs))
    if not np.isfinite(reference) or not np.isfinite(permuted_statistics).all() or not np.isfinite(random_statistics).all():
        raise ValueError('Nonfinite control or input-swap statistic')
    return {'choice_logit_gap_change': result['mean'], 'cluster_bootstrap_95_ci': result['ci'],
            'clusters': result['clusters'], 'permuted_DAS_p95': float(np.quantile(permuted_statistics, .95)),
            'matched_random_statistics': list(map(float, random_statistics)), 'degradation': degradation,
            'input_swap_effect': reference, 'input_swap_fraction': result['mean']/reference if reference else None,
            'ratio_status': 'DEFINED' if reference else 'UNRESOLVED_ZERO_REFERENCE',
            'scientific_pass': False}
