"""Rank-one own-choice ceiling on the frozen Step 7 development pools."""

from scipy.special import expit

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json
from econ_mechanistic.stage2a.step7 import _scores, immutable_json, measurements


def attach_targets(runner, pools, validation):
    rows = {row['id']: row for group in (*pools.values(), validation) for row in group}
    path = runner.output/'own-choice-development-labels.json'
    if path.is_file():
        saved = read_json(path)
        if saved['run_sha256'] != runner.identity or set(saved['labels']) != rows.keys():
            raise Blocked('Own-choice labels differ from the development inventory')
        labels = saved['labels']
    else:
        gaps = measurements(runner.kernel, list(rows.values()))
        labels = {name: {'base_p_a': float(expit(base)), 'p_a': float(expit(donor)),
                         'predicted_change': donor-base}
                  for name, (base, donor) in zip(rows, gaps, strict=True)}
        immutable_json(path, {'run_sha256': runner.identity, 'labels': labels})

    def attach(group):
        return [{**row, 'targets': {**row['targets'], 'own_choice': labels[row['id']]}} for row in group]

    pools = {site: attach(rows) for site, rows in pools.items()}
    from econ_mechanistic.stage2a.targets import own_choice_permutation

    training = {id(rows): rows for name, rows in pools.items() if name != 'transfer-validation'}
    for group in training.values():
        own_choice_permutation(group, 0)
    return pools, attach(validation)


def run(runner, sites, pools, validation, seeds, shuffled_seeds, *, primary_site=None, plan_only=False):
    if (len(sites), len(seeds), len(shuffled_seeds)) != (7, 3, 10):
        raise Blocked('R7 requires seven sites, three train seeds, and ten own-choice shuffles')

    def job(site, seed, kind):
        return {'target': 'own_choice', 'rank': 1, 'site': vars(site), 'seed': seed,
                'kind': kind, 'analysis': 'secondary'}

    grid = [job(site, seeds[0], 'grid') for site in sites]
    immutable_json(runner.output/'step07-own-choice-plan.json', {
        'run_sha256': runner.identity, 'fits': 19, 'grid': grid,
        'at_selected_site': {'selection': 'primary_site_else_own_choice_validation', 'extra_seeds': list(seeds[1:]),
                             'shuffled_seeds': list(shuffled_seeds)},
        'role': 'ceiling',
    })
    if plan_only:
        return
    baselines = measurements(runner.kernel, validation)
    whole = {site: runner.whole(site, validation) for site in sites}

    def run_stage(name, jobs):
        return runner.queue.run(f'own-choice-{name}', jobs, runner, pools, validation, baselines, whole)

    def primary_score(rows):
        return _scores([row for row in rows if row['primary']])['adjusted_ia']

    if primary_site is not None:
        best, = [idx for idx, site in enumerate(sites) if vars(site) == primary_site]
        site = sites[best]
        finalists = run_stage('selected-site', [grid[best], *(job(site, seed, 'finalist') for seed in seeds[1:])])
        grid_results = run_stage('remaining-grid', grid[:best]+grid[best+1:])
        grid_results.insert(best, finalists[0])
    else:
        grid_results = run_stage('grid', grid)
        best = min(range(len(sites)), key=lambda idx: (-primary_score(grid_results[idx][1]),
                                                      int(sites[idx].module.rsplit('.', 1)[-1]), sites[idx].role))
        site = sites[best]
        finalists = [grid_results[best], *run_stage('finalists', [job(site, seed, 'finalist') for seed in seeds[1:]])]
    controls = run_stage('shuffled', [job(site, seed, 'permuted') for seed in shuffled_seeds])
    median = sorted(finalists, key=lambda item: (primary_score(item[1]), item[0]['job']['seed']))[1]
    report = {
        'analysis': 'secondary', 'role': 'ceiling', 'run_sha256': runner.identity, 'split': 'validation',
        'fit': median[0], 'metrics': _scores(median[1]),
        'grid': [item[0] for item in grid_results], 'finalists': [item[0] for item in finalists],
        'permuted': [item[0] for item in controls], 'shuffled_validation': [_scores(item[1]) for item in controls],
    }
    immutable_json(runner.output/'step07-own-choice.json', report)
    return report
