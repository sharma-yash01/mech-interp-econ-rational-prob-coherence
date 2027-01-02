"""Run each registered rank-one secondary target against its own controls."""

import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json
from econ_mechanistic.stage2a.multiplicity import bootstrap_p, holm
from econ_mechanistic.stage2a.step7 import _rotation, _scores, immutable_json


TARGETS = ('chance_of_winning', 'utility_curve', 'ev_plus_chance')


def saved_scores(runner, receipt):
    path = runner.output/receipt['scores']
    if file_hash(path) != receipt['scores_sha256']:
        raise Blocked('Secondary comparison reference scores changed')
    return read_json(path)


def comparator(result, site):
    """The main winner, or the first EV rank-one grid fit at this site when there is none."""
    winner = result.get('replay', {}).get('winner')
    if winner:
        return 'primary_winner', winner
    found = [fit for fit in result['grid'] if fit['job']['kind'] == 'grid' and fit['job']['target'] == 'ev'
             and fit['job']['rank'] == 1 and fit['job']['site'] == vars(site)]
    if len(found) != 1:
        raise Blocked('The EV reference needs one rank-one grid fit at the candidate site')
    return 'ev_reference', found[0]


def run(runner, sites, pools, validation, seeds, shuffled, random, *, result, plan_only=False):
    if (len(sites), len(seeds), len(shuffled), len(random)) != (7, 3, 10, 50):
        raise Blocked('Secondary value fits require their complete rank-one grid and controls')

    def job(target, site, kind, seed):
        return {'target': target, 'rank': 1, 'site': vars(site), 'kind': kind,
                'seed': seed, 'analysis': 'secondary'}

    grid = {target: [job(target, site, 'grid', seeds[0]) for site in sites] for target in TARGETS}
    immutable_json(runner.output/'step07-secondary-value-plan.json', {
        'run_sha256': runner.identity, 'train_fits': 57, 'grid': grid,
        'per_target_finalists': list(seeds[1:]), 'per_target_shuffled': list(shuffled),
        'per_target_random': list(random),
    })
    if plan_only:
        return None

    from econ_mechanistic.stage2a.step7 import measurements

    base = measurements(runner.kernel, validation)
    whole = {site: runner.whole(site, validation) for site in sites}
    common = [idx for idx, row in enumerate(validation) if row['primary']]
    if not common:
        raise Blocked('No primary-condition validation observations for secondary comparisons')
    rows = [validation[idx] for idx in common]
    estimable = len({row['cluster_id'] for row in rows}) >= 2
    repetitions, seed = runner.gates['bootstrap']['gate_B'], runner.batch_seed
    percentile = runner.gates['das']['permuted_percentile']
    device = next(runner.kernel.model.parameters()).device
    results, errors = {}, {}

    def misses(scores):
        return np.asarray([scores[idx]['logit_prediction_error'] for idx in common])

    def paired(values):
        return interval(values, rows, repetitions=repetitions, level=.95, seed=seed, stratify=True)['ci']

    def accuracy(scores):
        return _scores([scores[idx] for idx in common])['raw_ia']

    for target, jobs in grid.items():
        def fits(stage, workload):
            return runner.queue.run(f'secondary-{target}-{stage}', workload, runner, pools, validation, base, whole)

        def error(scores):
            return float(misses(scores).mean())

        sweeps = fits('grid', jobs)
        best = min(range(len(sites)), key=lambda i: (error(sweeps[i][1]), int(sites[i].module.rsplit('.', 1)[-1])))
        site = sites[best]
        finalists = [sweeps[best], *fits('finalist', [job(target, site, 'finalist', value) for value in seeds[1:]])]
        fit, scores = sorted(finalists, key=lambda item: (error(item[1]), item[0]['job']['seed']))[1]
        nulls = fits('permuted', [job(target, site, 'permuted', value) for value in shuffled])
        matched = [runner.evaluate(site, _rotation(device, runner.width, 1, value), target, validation, base, whole[site])
                   for value in random]
        role, reference = comparator(result, site)
        baseline = saved_scores(runner, reference)
        if any(baseline[idx]['id'] != scores[idx]['id'] for idx in common):
            raise Blocked('Secondary and reference validation score rows do not align')
        errors[target] = misses(scores)
        advantage = misses(baseline)-errors[target]
        observed = accuracy(scores)
        shuffled_scores, random_scores = [accuracy(items) for _, items in nulls], [accuracy(items) for items in matched]
        results[target] = {
            'fit': fit, 'prediction_error': error(scores), 'raw_ia': observed,
            'beats_shuffled': bool(observed > np.percentile(shuffled_scores, percentile)),
            'beats_random': bool(observed > np.percentile(random_scores, percentile)),
            'comparator': {'role': role, 'fit': reference, 'prediction_error': float(misses(baseline).mean())},
            'paired_advantage_mean': float(advantage.mean()),
            'paired_advantage_ci95': paired(advantage) if estimable else None,
            'paired_advantage_p': bootstrap_p(advantage, rows, repetitions=repetitions, seed=seed),
            'grid': [receipt for receipt, _ in sweeps],
            'permuted': [receipt for receipt, _ in nulls], 'permuted_ia': shuffled_scores,
            'random': [{'seed': value, 'raw_ia': score} for value, score in zip(random, random_scores, strict=True)],
        }
    for target, item in results.items():
        item['paired_ties'] = {}
        for other in TARGETS:
            if other != target:
                low, high = paired(errors[target]-errors[other]) if estimable else (0., 0.)
                item['paired_ties'][other] = bool(low <= 0 <= high)
    return {'split': 'validation', 'targets': results, 'transfer': {'decision': 'UNRESOLVED', 'reason': 'not_run', 'p': None}}


def adjust(evidence, rule):
    """Holm over the four registered comparisons. Controls and the main test stay outside it."""
    p = {target: evidence['targets'].get(target, {}).get('paired_advantage_p') for target in TARGETS}
    table = holm({**p, 'transfer': evidence['transfer'].get('p')}, alpha=rule['familywise_alpha'])
    return {**evidence, 'multiplicity': {'method': rule['method'], 'familywise_alpha': rule['familywise_alpha'],
                                         'scope': rule['scope'], 'comparisons': table}}
