"""Apply a direction learned on payoff-only pairs to chance-only pairs, and the reverse.

Both directions train on the model's own choices. Nothing is refitted on the destination pool.
"""

from collections import defaultdict

import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_interp.stage0.stimuli.transfer_pairs import CELLS, POOLS
from econ_mechanistic.stage2a.multiplicity import bootstrap_p
from econ_mechanistic.stage2a.step7 import _rotation, immutable_json, measurements


VALIDATION = 'transfer-validation'
DESTINATION = {'payoff': 'chance', 'chance': 'payoff'}


def pool_name(pool):
    return f'transfer-{pool}'


def direction_report(rows, observed, shuffled, random, rule, *, repetitions, seed):
    """Score one direction on its destination pool.

    `rows` hold input-swap and whole-site logit changes. Every change is oriented by the sign of
    the measured input swap, so no value formula enters this test.
    """
    sign = np.sign([row['input_swap_change'] for row in rows])
    whole = float(np.mean(sign*[row['full_state_change'] for row in rows])) if rows else 0.
    report = {'n': len(rows), 'decision': 'UNRESOLVED', 'p': None, 'whole_site_effect': whole}
    if len({row['cluster_id'] for row in rows}) < 2 or not shuffled or not random:
        return {**report, 'reason': 'missing_clusters_or_controls'}
    values = sign*np.asarray(observed)
    stats = interval(values, rows, repetitions=repetitions, seed=seed, level=rule['confidence_level'], stratify=True)
    controls = {name: [float(np.mean(sign*np.asarray(changes))) for changes in family]
                for name, family in (('shuffled', shuffled), ('random', random))}
    limits = {name: float(np.percentile(family, rule['controls']['percentile'])) for name, family in controls.items()}
    strata = defaultdict(list)
    for row, value in zip(rows, values, strict=True):
        strata[f"order={row['a_first_sign']},label={row['a_label_sign']}"].append(float(value))
    swap = float(np.mean(sign*[row['input_swap_change'] for row in rows]))
    report.update(
        choice_logit_gap_change=stats['mean'], ci95=stats['ci'], shuffled_effects=controls['shuffled'],
        random_effects=controls['random'], control_p95=limits, input_swap_effect=swap,
        input_swap_fraction=stats['mean']/swap if swap > 0 else None,
        p=bootstrap_p(values, rows, repetitions=repetitions, seed=seed),
        strata={key: {'n': len(items), 'mean': float(np.mean(items))} for key, items in sorted(strata.items())})
    if whole <= 0:
        return {**report, 'reason': 'whole_site_effect_not_positive'}
    fraction = stats['mean']/whole
    checks = {'interval_above_zero': stats['ci'][0] > 0, 'above_shuffled': stats['mean'] > limits['shuffled'],
              'above_random': stats['mean'] > limits['random'],
              'whole_site_fraction': fraction >= rule['whole_site_fraction_min']}
    return {**report, 'whole_site_fraction': fraction, 'checks': checks,
            'decision': 'PASS' if all(checks.values()) else 'FAIL'}


def conclude(directions, *, approved):
    """Both directions must pass. The result stays unresolved until the user approves the rule."""
    decisions = [directions[pool]['decision'] for pool in POOLS]
    outcome = ('UNRESOLVED' if 'UNRESOLVED' in decisions else 'PASS' if set(decisions) == {'PASS'} else 'FAIL')
    p = [directions[pool]['p'] for pool in POOLS]
    return {'decision': outcome if approved else 'UNRESOLVED', 'outcome_under_drafted_rule': outcome,
            'rule_approved': approved, 'p': None if None in p else max(p), 'directions': directions}


def shared_direction(directions):
    """On a validation PASS, trace the direction with the larger cross-pool fraction. Payoff wins a tie."""
    return max(POOLS, key=lambda pool: (directions[pool]['whole_site_fraction'], pool == 'payoff'))


def run(runner, site, pools, seed, shuffled_seeds, random_seeds, rule, *, approved):
    if (len(shuffled_seeds), len(random_seeds)) != (rule['controls']['shuffled_fits'],
                                                    rule['controls']['random_subspaces']):
        raise Blocked('The transfer test needs its registered shuffled and random controls')

    def job(pool, fit_seed, kind):
        return {'target': 'own_choice', 'rank': 1, 'site': vars(site), 'seed': fit_seed, 'kind': kind,
                'analysis': 'secondary', 'pool': pool_name(pool)}

    jobs = [job(pool, seed, 'transfer') for pool in POOLS]
    jobs += [job(pool, value, 'permuted') for pool in POOLS for value in shuffled_seeds]
    immutable_json(runner.output/'step07-transfer-plan.json', {
        'run_sha256': runner.identity, 'fits': len(jobs), 'jobs': jobs, 'random_seeds': list(random_seeds),
        'rule': rule, 'rule_approved': approved})
    validation = pools[VALIDATION]
    base = measurements(runner.kernel, validation)
    whole = {site: runner.whole(site, validation)}
    fitted = runner.queue.run('transfer', jobs, runner, pools, validation, base, whole)
    device = next(runner.kernel.model.parameters()).device
    random = [runner.evaluate(site, _rotation(device, runner.width, 1, value), 'own_choice', validation, base, whole[site])
              for value in random_seeds]
    by_pool = {pool: [i for i, row in enumerate(validation) if row['cell'] == CELLS[pool]] for pool in POOLS}
    count = len(shuffled_seeds)
    directions, fits = {}, {}
    for index, pool in enumerate(POOLS):
        receipt, scores = fitted[index]
        start = len(POOLS)+index*count
        nulls = fitted[start:start+count]

        def changes(rows, ids):
            return [rows[i]['choice_logit_gap_change'] for i in ids]

        def assess(destination):
            ids = by_pool[destination]
            rows = [{**validation[i]['target_menu'], **scores[i]} for i in ids]
            return direction_report(rows, changes(scores, ids), [changes(items, ids) for _, items in nulls],
                                    [changes(items, ids) for items in random], rule,
                                    repetitions=runner.gates['bootstrap']['gate_B'], seed=runner.batch_seed)

        directions[pool] = {**assess(DESTINATION[pool]), 'destination': DESTINATION[pool], 'own_pool': assess(pool)}
        fits[pool] = receipt
    result = conclude(directions, approved=approved)
    if result['decision'] == 'PASS':
        fits['shared'] = fits[shared_direction(directions)]
    return {**result, 'site': vars(site), 'fits': fits, 'random_seeds': list(random_seeds),
            'permuted': {pool: [receipt for receipt, _ in fitted[len(POOLS)+i*count:len(POOLS)+(i+1)*count]]
                         for i, pool in enumerate(POOLS)}}
