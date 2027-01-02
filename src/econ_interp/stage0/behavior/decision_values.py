"""Secondary behavioral value calculations and development-only fitting."""

from fractions import Fraction

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from econ_interp.shared.guards import Blocked
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.stimuli.pairs import predicted_gap


def components(menu, *, certainty):
    a, b = (Lottery.from_dict(menu[role]) for role in ('a', 'b'))
    payoffs = [value for option in (a, b) for _, value in option.outcomes]
    span = max(payoffs)-min(payoffs)

    def expected(lottery):
        return sum(p*value for p, value in lottery.outcomes)

    def chance(lottery):
        return sum(p for p, value in lottery.outcomes if value == max(v for _, v in lottery.outcomes))

    ev = (expected(a)-expected(b))/span if span else Fraction(0)
    columns = [ev, chance(a)-chance(b), menu['a_first_sign'], menu['a_label_sign']]
    if certainty:
        columns.append(int(len(a.outcomes) == 1)-int(len(b.outcomes) == 1))
    return np.asarray(columns, dtype=float)


def fit_secondary(rows, *, bounds, certainty):
    """Fit to soft labels from scored development choices with explicit bounds."""
    if not rows or any(row['split'] not in {'pilot', 'train', 'fixture'} for row in rows):
        raise Blocked('EV + chance fitting accepts pilot and training scores or isolated fixtures')
    splits = {row['split'] for row in rows}
    if splits not in ({'pilot', 'train'}, {'fixture'}):
        raise Blocked('EV + chance needs both fitting splits and excludes mixed fixture/study inputs')
    x = np.stack([components(row, certainty=certainty) for row in rows])
    y = np.asarray([row['observed_p_a'] for row in rows])
    limits = np.asarray(bounds, dtype=float)
    if (limits.shape != (x.shape[1], 2) or not np.isfinite(limits).all()
            or np.any(limits[:, 0] >= limits[:, 1]) or np.any(limits[:2, 0] < 0)
            or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any()):
        raise Blocked('Invalid declared EV + chance fit bounds or choice probabilities')
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return {'status': 'UNRESOLVED', 'reason': 'collinear behavioral features'}

    def loss(params):
        logits = x@params
        return float(np.mean(np.logaddexp(0, logits)-y*logits)), x.T@(expit(logits)-y)/len(y)

    fit = minimize(loss, limits.mean(axis=1), jac=True, bounds=bounds, method='L-BFGS-B')
    if not fit.success:
        return {'status': 'UNRESOLVED', 'reason': str(fit.message)}
    return {'status': 'FIT', 'family': 'ev_plus_chance', 'fit_splits': sorted(splits), 'certainty': certainty,
            'bounds': limits.tolist(), 'coefficients': fit.x.tolist(), 'log_loss': float(fit.fun)}


def logit(menu, fit):
    if fit.get('family') != 'ev_plus_chance' or fit.get('status') != 'FIT':
        raise Blocked('EV + chance requires an identified behavioral fit')
    return float(components(menu, certainty=fit['certainty'])@fit['coefficients'])


def cell3_check(rows, ev_fit, gates, *, seed):
    """Audit the K9 null on development Cell 3 pairs, leaving the gate intact."""
    from econ_interp.shared.analysis.bootstrap import interval

    if not rows or any(row['cell'] != 3 or row['recipient']['split'] not in {'train', 'validation', 'fixture'}
                       for row in rows):
        raise Blocked('K15 accepts only explicitly selected development Cell 3 pairs')
    if ev_fit['spec']['family'] != 'ev' or ev_fit['spec']['noise']['kind'] != 'contextual':
        raise Blocked('K15 needs the range-scaled EV fit')
    limits = gates['cells']['cell2']
    margin = limits['bound']
    if any(not np.isfinite(row.get('input_swap_change', np.nan)) for row in rows):
        raise Blocked('K15 requires development input-swap changes to orient predictions as in K9')
    shifts = [(1 if row['input_swap_change'] >= 0 else -1) *
              (predicted_gap({**row['recipient'], 'a': row['donor_a']}, ev_fit, gates)
               - predicted_gap(row['recipient'], ev_fit, gates)) for row in rows]
    try:
        report = interval(shifts, rows, repetitions=gates['bootstrap']['gate_B'],
                          level=limits['tost_ci_level'], seed=seed, stratify=True)
    except ValueError:
        return {'assessment': 'UNRESOLVED', 'pair_count': len(rows), 'margin': margin}
    low, high = report['ci']
    verdict = ('EQUIVALENT_TO_ZERO' if -margin < low and high < margin else
               'OUTSIDE' if low >= margin or high <= -margin else 'UNRESOLVED')
    return {**report, 'assessment': verdict, 'margin': margin, 'pair_count': len(rows)}
