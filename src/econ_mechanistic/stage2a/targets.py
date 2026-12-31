"""Frozen behavioral choice mappings for Step 7 interchange."""

from collections import defaultdict
import math

import numpy as np

from econ_interp.shared.guards import Blocked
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
    base = predicted_gap(recipient, fitted, gates)
    counterfactual = {**recipient, 'a': donor_a}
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
    mapping = problem_permutation(pairs, seed)
    if fits is not None:
        donors = {}
        for pair in pairs:
            problem, lottery = pair['donor_problem_id'], pair['donor_a']
            if donors.setdefault(problem, lottery) != lottery:
                raise Blocked('DAS donor problem must have a unique option A across presentations')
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


def same_choice_mapping(rows, first, second):
    """Reuse the instrument only if its actual base and training labels coincide."""
    return bool(rows) and all(
        math.isclose(p['targets'][first][field], p['targets'][second][field], rel_tol=0, abs_tol=1e-12)
        for p in rows for field in ('base_p_a', 'p_a')
    )
