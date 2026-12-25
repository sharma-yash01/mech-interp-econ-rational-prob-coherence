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
               row.get('wording_id', 0), row['template'], row['frame'], row['order'])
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
    return [{key: row.get(key, 0) if key == 'wording_id' else row[key] for key in fields} for row in rows]


def choose(rows, kind, alpha, epsilon=None, multipliers=None, tolerance=1e-8):
    indices, ties = [], []
    for row in rows:
        bundles = budgets(row)
        p = np.asarray([float(Fraction(x)) for x in row['formal']['state_probabilities']])
        u = power_utility(bundles, alpha)
        if kind == 'eu':
            scores = u @ p
        elif kind == 'maxmin':
            vertices = (1 - epsilon) * p + epsilon * np.eye(len(p))
            scores = (u @ vertices.T).min(axis=1)
        elif kind == 'state_varying':
            if len(multipliers) != len(p):
                raise ValueError('State curvature differs from the declared state count')
            state_values = np.column_stack([power_utility(bundles[:, i], a) for i, a in enumerate(multipliers)])
            scores = state_values @ p
        elif kind == 'state_dependent':
            if len(multipliers) != len(p):
                raise ValueError('Agent state multipliers disagree with actual design')
            scores = u @ (p * np.asarray(multipliers))
        else:
            raise ValueError('Unknown synthetic agent')
        best = scores.max()
        tied = np.flatnonzero(scores >= best - tolerance).tolist()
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


def power_utility(x, alpha):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(x) if alpha == 0 else np.power(x, alpha) / alpha


def option_a_evidence(rows, policy, gates, scorer, *, design_sha256, scorer_sha256, fixture, workers=1):
    """Generate independent instrument evidence on the exact offered designs."""
    from econ_interp.stage0.profile import datasets
    from econ_interp.stage0.profile.power import check_families

    settings = policy["synthetic_agents"]
    tolerance = float(settings["equality_tolerance"])
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Synthetic equality tolerance must be finite and nonnegative")
    groups = datasets.profile_groups(rows, policy["profile"]["seu_forms"])
    hashes = datasets.grouped_design_hashes(groups)
    seed_spec = policy["seeds"]["synthetic_agents"]
    seeds = [seed_spec["first"] + i * seed_spec["step"] for i in range(seed_spec["count"])]
    # Every dataset has its own recorded seed, so scheduling cannot change its evidence.
    reports = parallel(dataset_evidence, [(key, items, hashes[key], policy, gates, scorer, seeds)
                                          for key, items in groups.items()], workers)
    result = {"schema_version": 3, "fixture": fixture, "design_sha256": design_sha256,
              "scorer_sha256": scorer_sha256, "policy_sha256": digest(policy),
              "gates_sha256": digest(gates), "seed_ledger": seeds, "datasets": reports}
    return {**result, "families": check_families(result, gates, equality_tolerance=tolerance)}


def reuse_evidence(evidence, rows, policy, gates, *, design_sha256, scorer_sha256):
    """Accept one shared acceptance run only for exactly these offered designs, scorers and settings."""
    from econ_interp.shared.guards import Blocked
    from econ_interp.stage0.profile import datasets

    expected = {"schema_version": 3, "fixture": False, "design_sha256": design_sha256, "scorer_sha256": scorer_sha256,
                "policy_sha256": digest(policy), "gates_sha256": digest(gates)}
    stale = sorted(key for key, value in expected.items() if evidence.get(key) != value)
    if stale:
        raise Blocked("Shared synthetic acceptance does not match this evaluation: " + ", ".join(stale))
    hashes = datasets.grouped_design_hashes(datasets.profile_groups(rows, policy["profile"]["seu_forms"]))
    if {tuple(report["dataset"]): report["rows_sha256"] for report in evidence["datasets"]} != hashes:
        raise Blocked("Shared synthetic acceptance covers different offered datasets")
    return evidence


def parallel(function, tasks, workers):
    """Run independent tasks in order, in separate processes when more than one worker is requested."""
    if type(workers) is not int or workers < 1:
        raise ValueError("Declare a positive worker count")
    if workers == 1:
        return [function(*task) for task in tasks]
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        return [future.result() for future in [pool.submit(function, *task) for task in tasks]]


def dataset_evidence(key, items, rows_sha256, policy, gates, scorer, seeds):
    """Synthetic agents, a constant split and random choosers on one offered dataset."""
    from econ_interp.stage0.profile import datasets
    from econ_interp.stage0.profile.menu_feasibility import budget_menus

    settings = policy["synthetic_agents"]
    tolerance = float(settings["equality_tolerance"])
    kind = key[0]
    metrics = {"afriat": ("garp", "ccei"), "seu": ("menu_seu",), "belief": ("dutch_book_interval",)}[kind]
    if kind == "seu" and key[-1] == "stated":
        metrics += ("menu_objective_eu",)
    rng_seed = int(digest([policy["seeds"]["analysis_master"], key, "random"])[:16], 16)
    rng = np.random.default_rng(rng_seed)
    menus = budget_menus(items) if kind in {"afriat", "seu"} else None
    build = datasets.chooser(items, menus)

    def measure(indices, *, random=False):
        data = build(indices)
        data.update(choice_set=menus if menus is not None else [row["candidates"] for row in items],
                    chosen_indices=indices, budget_ids=[row["problem_id"] for row in items])
        if kind == "seu" and key[-1] == "omitted":
            data.pop("state_probabilities", None)
        data["deletions"] = not random
        result = {metric: scorer.evaluate(metric, data) for metric in metrics
                  if not (random and metric == "ccei")}
        if kind == "seu":
            metric = "objective_dominance" if key[-1] == "stated" else "seu_dominance"
            result["dominance"] = scorer.evaluate(metric, data)["flags"]
        return result

    identity = {"dataset": list(key), "rows_sha256": rows_sha256,
                "row_ids": [row["id"] for row in items], "random_seed": rng_seed}
    try:
        agents = []
        random_scores = []
        if kind == "belief":
            for noisy in (False, True):
                draws = [beliefs(items, np.random.default_rng(seed), noisy, settings["independent_noise"]) for seed in seeds]
                agents.append({"kind": "independent_noise" if noisy else "coherent", "id": str(noisy),
                               "seeds": seeds, "indices": draws, "scores": [measure(draw) for draw in draws]})
        else:
            if kind == "afriat":
                controls = [("eu", alpha, None, None) for alpha in settings["afriat_eu_alpha_grid"]]
            else:
                controls = [("eu", alpha, None, None) for alpha in settings["eu"]["alpha_grid"]]
                controls += [("maxmin", a, e, None) for a, e in itertools.product(
                    settings["maxmin"]["alpha_grid"], settings["maxmin"]["ambiguity_epsilon_grid"])]
                controls += [("state_varying", 1., None, a) for a in settings["seu_state_curvatures"]]
                if key[-1] == "stated":
                    controls += [("state_dependent", a, None, m) for a, m in itertools.product(
                        settings["state_dependent"]["alpha_grid"], settings["state_dependent"]["state_multipliers"])]
            for agent, alpha, epsilon, variation in controls:
                orders, ties = choose(items, agent, alpha, epsilon, variation, tolerance)
                agent_scores = measure(orders)
                if agent == "state_dependent":
                    agent_scores.pop("menu_seu", None)
                agents.append({"id": digest([agent, alpha, epsilon, variation]), "kind": agent, "alpha": alpha,
                               "epsilon": epsilon, "state_parameters": variation, "indices": orders,
                               "tied_indices": ties, "scores": agent_scores, "prices": datasets.price_response(items, orders)})
            constant = settings["constant_split"][kind]
            indexes = [row["candidates"].index(constant) for row in items]
            agents.append({"id": "constant", "kind": "constant_split", "indices": indexes,
                           "scores": measure(indexes), "prices": datasets.price_response(items, indexes)})
            for _ in range(gates["profile"]["random_choosers"]):
                indices = [int(rng.integers(len(row["candidates"]))) for row in items]
                scores = measure(indices, random=True)
                # Keep the full categorical controls and shares without duplicating
                # every solver certificate in all random-replicate payloads.
                if kind == "seu":
                    scores = {**{metric: scores[metric]["verdict"] for metric in metrics},
                              "dominance": float(np.mean(scores["dominance"]))}
                random_scores.append(scores)
        return {**identity, "agents": agents, "random_values": random_scores}
    except RuntimeError as exc:
        return {**identity, "measurement_error": str(exc)}
