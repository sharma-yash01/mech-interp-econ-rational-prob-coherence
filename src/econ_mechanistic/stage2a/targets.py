"""Frozen behavioral choice mappings for Step 7 interchange."""

from collections import defaultdict
import math

import numpy as np

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.stimuli.pairs import predicted_gap


def rivals(branch):
    if branch == 'ev':
        return ('ev', 'max_payoff')
    if branch == 'utility':
        return ('ev', 'max_payoff', 'utility')
    raise Blocked(f'Unsupported Step 7 branch: {branch}')


def predict(recipient, donor_a, fitted, gates):
    """Change only A. Economic option roles and presentation stay with the recipient."""
    counterfactual = {**recipient, 'a': donor_a}
    if fitted.get('family') == 'ev_plus_chance':
        from scipy.special import expit
        from econ_interp.stage0.behavior.decision_values import logit

        base, swapped = (logit(menu, fitted) for menu in (recipient, counterfactual))
        return {'base_p_a': float(expit(base)), 'p_a': float(expit(swapped)), 'predicted_change': swapped-base}
    base = predicted_gap(recipient, fitted, gates)
    return {
        'base_p_a': probability(recipient, fitted['spec'], fitted['params'], gates),
        'p_a': probability(counterfactual, fitted['spec'], fitted['params'], gates),
        'predicted_change': predicted_gap(counterfactual, fitted, gates) - base,
    }


def attach(encoded, formal, fits, gates):
    return {**encoded, 'target_menu': formal['recipient'],
            'targets': {target: predict(formal['recipient'], formal['donor_a'], fitted, gates)
                        for target, fitted in fits.items()}}


def problem_permutation(pairs, seed):
    """A seeded cycle maps all variants of one donor problem to one other problem."""
    problems = sorted({p['donor_problem_id'] for p in pairs})
    if len(problems) < 2:
        raise Blocked('Permuted DAS needs at least two training donor problems')
    cycle = np.random.default_rng(seed).permutation(problems).tolist()
    return dict(zip(cycle, cycle[1:] + cycle[:1]))


def permuted_labels(pairs, target, seed, fits, gates):
    if target == 'own_choice':
        return own_choice_permutation(pairs, seed)
    mapping = problem_permutation(pairs, seed)
    if fits is not None:
        donors = {}
        for pair in pairs:
            problem, lottery = pair['donor_problem_id'], pair['donor_a']
            if donors.setdefault(problem, lottery) != lottery:
                raise Blocked('DAS donor problem must have a unique option A across presentations')
        if fits[target].get('family') == 'ev_plus_chance':
            values = [predict(p['target_menu'], donors[mapping[p['donor_problem_id']]], fits[target], gates)['p_a']
                      for p in pairs]
        else:
            values = [probability({**p['target_menu'], 'a': donors[mapping[p['donor_problem_id']]]},
                                  fits[target]['spec'], fits[target]['params'], gates) for p in pairs]
    else:
        by_problem = defaultdict(set)
        for pair in pairs:
            by_problem[pair['donor_problem_id']].add(pair['targets'][target]['p_a'])
        if any(len(values) != 1 for values in by_problem.values()):
            raise Blocked('Fixture permutation needs one target value per donor problem')
        values = [next(iter(by_problem[mapping[p['donor_problem_id']]])) for p in pairs]
    return values, mapping


def own_choice_permutation(pairs, seed):
    """Rotate labels across problem blocks within each presentation.

    The shift is at least the largest block, so a pair never receives a label from its own
    problem, and each presentation keeps exactly its own set of labels.
    """
    strata = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        menu = pair['target_menu']
        key = tuple(menu[name] for name in ('template', 'frame', 'a_first_sign', 'a_label_sign', 'b_type'))
        strata[key][pair['recipient']['problem_id']].append(pair)
    rng = np.random.default_rng(seed)
    source = {}
    for _, blocks in sorted(strata.items()):
        order = rng.permutation(sorted(blocks)).tolist()
        rows = [row for problem in order for row in sorted(blocks[problem], key=lambda item: item['id'])]
        shift = max(map(len, blocks.values()))
        if len(rows) < 2*shift:
            raise Blocked('Own-choice control needs exchangeable problem blocks within each presentation')
        source.update({row['id']: rows[(i+shift) % len(rows)] for i, row in enumerate(rows)})
    values = [source[pair['id']]['targets']['own_choice']['p_a'] for pair in pairs]
    return values, {'method': 'within_presentation_problem_block_shift',
                    'assignment_sha256': digest({key: row['id'] for key, row in source.items()})}


def same_choice_mapping(rows, first, second):
    """Reuse the instrument only if its actual base and training labels coincide."""
    return bool(rows) and all(
        math.isclose(p['targets'][first][field], p['targets'][second][field], rel_tol=0, abs_tol=1e-12)
        for p in rows for field in ('base_p_a', 'p_a')
    )
