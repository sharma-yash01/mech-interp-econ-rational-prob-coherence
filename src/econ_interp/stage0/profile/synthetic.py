"""Design-bound agents on the actual rounded, finite response grids.

No model inference. Failures are evidence, never a reason to redraw an agent.
"""
from collections import defaultdict
from fractions import Fraction
import itertools
import numpy as np

from econ_interp.shared.io import digest
from econ_interp.stage0.profile.datasets import payload


def groups(rows):
    grouped = defaultdict(list)
    for row in rows:
        if row['split'] not in {'profile', 'fixture'}:
            raise ValueError('Synthetic acceptance requires profile design or fixtures')
        f = row['formal']
        if f['kind'] not in {'afriat', 'seu', 'belief'}:
            continue
        key = (f['kind'], f.get('dataset_id', f.get('batch_id')),
               row['wording_id'], row['template'], row['frame'], row['order'])
        if key[1] is None:
            raise ValueError('Missing formal dataset identity')
        grouped[key].append(row)
    if not grouped:
        raise ValueError('No synthetic-acceptance datasets')
    for key, values in grouped.items():
        if len({r['id'] for r in values}) != len(values):
            raise ValueError('Duplicate synthetic design row')
        values.sort(key=lambda r: (r['item_index'], r['id']))
    return grouped


def budgets(row):
    """Enumerate bundles in exactly the recorded candidate order."""
    return np.asarray([payload([row], [i])['bundles'][0] for i in range(len(row['candidates']))], float)


def design_rows(rows):
    fields = ('id', 'split', 'formal', 'candidates', 'wording_id', 'template', 'frame', 'order', 'item_index')
    return [{key: row[key] for key in fields} for row in rows]


def choose(rows, kind, alpha, epsilon=None, multipliers=None, tolerance=1e-8):
    indices, ties = [], []
    for row in rows:
        bundles = budgets(row)
        p = np.asarray([float(Fraction(x)) for x in row['formal']['state_probabilities']])
        u = bundles ** alpha
        if kind == 'eu':
            scores = u @ p
        elif kind == 'maxmin':
            vertices = (1 - epsilon) * p + epsilon * np.eye(len(p))
            scores = (u @ vertices.T).min(axis=1)
        elif kind == 'state_dependent':
            if len(multipliers) != len(p):
                raise ValueError('Agent state multipliers disagree with actual design')
            scores = u @ (p * np.asarray(multipliers))
        else:
            raise ValueError('Unknown synthetic agent')
        tied = np.flatnonzero(np.abs(scores - scores.max()) <= tolerance).tolist()
        indices.append(tied[0]); ties.append(tied)
    return indices, ties


def beliefs(rows, rng, noisy, settings):
    atoms = rows[0]['formal']['atoms']; n = len(atoms)
    # Uniform stars-and-bars construction, not a multinomial approximation.
    bars = np.sort(rng.choice(20 + n - 1, n - 1, replace=False))
    masses = np.diff(np.r_[-1, bars, 20 + n - 1]) - 1
    indices = []
    for row in rows:
        if row['formal']['atoms'] != atoms:
            raise ValueError('Mixed belief partitions')
        grid = [Fraction(str(v)) / 100 for v in row['candidates']]
        probability = Fraction(int(sum(masses[i] for i in row['formal']['members'])), 20)
        if probability not in grid:
            raise ValueError('Coherent report absent from actual grid; redraw forbidden')
        if noisy:
            steps = {b - a for a, b in zip(grid, grid[1:])}
            if len(steps) != 1:
                raise ValueError('Noise requires the declared uniform response grid')
            probability += next(iter(steps)) * int(rng.choice(settings['increments_in_probability_grid_units']))
            probability = min(Fraction(1), max(Fraction(0), probability))
        if probability not in grid:
            raise ValueError('Noisy report absent from actual grid')
        indices.append(grid.index(probability))
    return indices


def generate(rows, policy, gates, scorer, *, design_sha256, scorer_sha256):
    settings = policy['synthetic_agents']
    seed_spec = policy['seeds']['synthetic_agents']
    seeds = [seed_spec['first'] + i * seed_spec['step'] for i in range(seed_spec['count'])]
    reports = []
    for key, dataset in sorted(groups(rows).items()):
        kind = key[0]; agents = []; random_values = []
        expanded_seed = int(digest([policy['seeds']['analysis_master'], key, 'random'])[:16], 16)
        rng = np.random.default_rng(expanded_seed)
        if kind in {'afriat', 'seu'}:
            metric = 'garp' if kind == 'afriat' else 'seu'
            for _ in range(gates['profile']['random_choosers']):
                indices = [int(rng.integers(len(r['candidates']))) for r in dataset]
                random_values.append(scorer(metric, payload(dataset, indices)))
            if kind == 'seu':
                configurations = [('eu', a, None, None) for a in settings['eu']['alpha_grid']]
                configurations += [('maxmin', a, e, None) for a, e in itertools.product(settings['maxmin']['alpha_grid'], settings['maxmin']['ambiguity_epsilon_grid'])]
                configurations += [('state_dependent', a, None, m) for a, m in itertools.product(settings['state_dependent']['alpha_grid'], settings['state_dependent']['state_multipliers'])]
                # Deterministic maximizers retain the seed register explicitly;
                # seeds cannot alter a fixed rounded dataset or break ties.
                for name, alpha, epsilon, multipliers in configurations:
                    indices, tied = choose(dataset, name, alpha, epsilon, multipliers, settings['equality_tolerance'])
                    score = scorer('seu', payload(dataset, indices))
                    agents.append({'kind': name, 'alpha': alpha, 'epsilon': epsilon, 'multipliers': multipliers,
                                   'seeds': seeds, 'values': [score] * len(seeds), 'indices': indices, 'tied_indices': tied})
        else:
            for noisy in (False, True):
                values, selected = [], []
                for seed in seeds:
                    indices = beliefs(dataset, np.random.default_rng(seed), noisy, settings['independent_noise'])
                    values.append(scorer('dutch_book', payload(dataset, indices)))
                    selected.append(indices)
                agents.append({'kind': 'independent_noise' if noisy else 'coherent', 'seeds': seeds,
                               'values': values, 'indices': selected})
        report = {'dataset': list(key), 'row_ids': [r['id'] for r in dataset], 'rows_sha256': digest(design_rows(dataset)),
                  'random_seed': expanded_seed, 'random_values': random_values, 'agents': agents}
        report['checks'] = evaluate(report, gates, settings['equality_tolerance'])
        report['decision'] = 'PASS' if all(report['checks'].values()) else 'FAIL'
        reports.append(report)
    return {'schema_version': 2, 'design_sha256': design_sha256, 'scorer_sha256': scorer_sha256,
            'policy_sha256': digest(policy), 'seed_ledger': seeds, 'datasets': reports,
            'decision': 'PASS' if all(r['decision'] == 'PASS' for r in reports) else 'FAIL'}


def evaluate(report, gates, tolerance):
    kind = report['dataset'][0]; profile = gates['profile']; checks = {}
    random = report['random_values']
    if kind in {'afriat', 'seu'} and len(random) != profile['random_choosers']:
        raise ValueError('Incomplete random-chooser evidence')
    if kind == 'afriat':
        checks['garp_random'] = 1 - float(np.mean(random)) >= profile['garp_power_random_fail_min']
    elif kind == 'seu':
        checks['seu_random'] = bool(np.all(np.asarray(random) < profile['seu']['random_E_max']))
    for index, agent in enumerate(report['agents']):
        values = np.asarray(agent['values'], float)
        if not len(values) or len(values) != len(agent['seeds']) or not np.isfinite(values).all():
            raise ValueError('Incomplete/nonfinite synthetic agent evidence')
        if agent['kind'] == 'eu':
            passed = np.all(np.abs(values - profile['seu']['eu_agent_E']) <= tolerance)
        elif agent['kind'] in {'maxmin', 'state_dependent'}:
            passed = np.mean(values <= profile['seu']['non_seu_E_max']) >= profile['seu']['non_seu_seed_share_min']
        elif agent['kind'] == 'coherent':
            passed = np.all(np.abs(values) <= tolerance)
        elif agent['kind'] == 'independent_noise':
            passed = np.all(values > 0)
        else:
            raise ValueError('Unknown agent evidence')
        checks[agent['kind'] + ':' + str(index)] = bool(passed)
    return checks
