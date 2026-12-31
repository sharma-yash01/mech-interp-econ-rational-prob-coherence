"""Development-only D52 comparison. Its outputs are never primary replay inputs."""

import math
from time import monotonic

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a.boundless import fit_grid, timing_projection
from econ_mechanistic.stage2a.step7 import _effect, _oriented_mean, _rotation, _scores, immutable_json, measurements, stable_seed


def run(runner, inventory, pools, validation, *, seed, timing, window, fixed_output, eligible, excluded, midpoint):
    if not math.isfinite(window) or window <= 0:
        raise Blocked('Declare a positive Boundless compute window')
    admitted = [row for row in inventory if Site(**row['site']) in eligible]
    projection = timing_projection(admitted, timing)
    if projection['status'] != 'PROJECTED':
        raise Blocked('Boundless needs timing for each admitted role')
    center_first = midpoint is not None and projection['serial_seconds'] > window
    if center_first:
        admitted.sort(key=lambda row: (abs(row['layer']-midpoint), row['layer'], row['site']['role'], row['target']))
    controls = runner.gates['das']
    permuted_seeds = [stable_seed(runner.batch_seed, 'permuted', i) for i in range(controls['permuted_fits'])]
    random_seeds = [stable_seed(runner.batch_seed, 'boundless-random', i)
                    for i in range(controls['random_subspaces_per_rank'])]
    immutable_json(runner.output/'exploratory-boundless-fit-plan.json', {
        'analysis': 'exploratory', 'run_sha256': runner.identity, 'inventory': inventory, 'projection': projection,
        'eligibility': [{'site': vars(site), 'reason': reason} for site, reason in (eligible | excluded).items()],
        'order': [row['fit_id'] for row in admitted], 'center_first': center_first,
        'training_ids': [{'site': vars(site), 'ids': [p['id'] for p in pairs]} for site, pairs in pools.items()],
        'validation_ids': [p['id'] for p in validation], 'batch_seed': runner.batch_seed,
        'permuted_seeds': permuted_seeds, 'random_seeds': random_seeds,
    })
    print(f'Exploratory Boundless inventory: {len(admitted)}/{len(inventory)} eligible, {projection}', flush=True)
    if not admitted:
        return {'decision': 'BLOCKED_NO_ELIGIBLE_BOUNDLESS_SITE'}
    base = None
    whole = {}
    outcomes = []
    blocked = {}
    start = monotonic()
    new = 0
    for entry in admitted:
        site, target = Site(**entry['site']), entry['target']
        result_path = runner.output/f'exploratory-boundless-{entry["fit_id"]}.json'
        if result_path.exists():
            result = read_json(result_path)
            if result['run_sha256'] != runner.identity or result['entry'] != entry:
                raise Blocked('Changed exploratory Boundless result identity')
            for complete in [result['fit'], *result['permuted']]:
                if any(file_hash(runner.output/complete[k]) != complete[f'{k}_sha256']
                       for k in ('rotation', 'scores')):
                    raise Blocked('Changed exploratory Boundless result artifact')
            outcomes.append(entry['fit_id'])
            continue
        if new and monotonic()-start >= window:
            break
        if base is None:
            base = measurements(runner.kernel, validation)
        job = {'analysis': 'exploratory', 'kind': 'boundless', 'site': entry['site'],
               'rank': 1, 'target': target, 'seed': seed}
        jobs = [job, *[{**job, 'kind': 'permuted', 'seed': s} for s in permuted_seeds]]
        try:
            if site not in whole:
                whole[site] = runner.whole(site, validation)
            (fit, rows), *null = runner.queue.run(entry['fit_id'], jobs, runner, pools, validation, base, whole)
        except Blocked as exc:
            blocked[entry['fit_id']] = str(exc)
            new += 1
            continue
        indices = [i for i, row in enumerate(rows) if row['primary'] and row['story_consistent']]
        selected = [rows[i] for i in indices]
        comparison = {'status': 'UNRESOLVED', 'reason': 'Insufficient story-consistent clusters'}
        if len({r['cluster_id'] for r in selected}) >= 2:
            device = next(runner.kernel.model.parameters()).device
            rank = fit['learned_dimensions']
            random_effects = []
            for random_seed in random_seeds:
                instrument = _rotation(device, runner.width, rank, random_seed)
                res = runner.evaluate(site, instrument, target, validation, base, whole[site])
                random_effects.append(_oriented_mean([res[i] for i in indices]))
            comparison = _effect(selected, [_oriented_mean([res[i] for i in indices]) for _, res in null],
                                 random_effects, runner.gates, runner.batch_seed, stratify=True)
        result = {'analysis': 'exploratory', 'run_sha256': runner.identity, 'entry': entry, 'fit': fit,
                  'permuted': [receipt for receipt, _ in null], 'ia': _scores(selected), 'effect': comparison,
                  'fixed_rank': matching_fixed(fixed_output, site, target, pools[site], validation, seed,
                                               runner.gates['das']['ranks'])}
        immutable_json(result_path, result)
        outcomes.append(entry['fit_id'])
        new += 1
    done = set(outcomes)
    pending = [row['fit_id'] for row in admitted if row['fit_id'] not in done and row['fit_id'] not in blocked]
    summary = {'analysis': 'exploratory', 'run_sha256': runner.identity,
               'decision': 'PENDING' if pending else 'BLOCKED' if blocked else 'COMPLETE',
               'completed': outcomes, 'blocked': blocked, 'pending': pending}
    write_json(runner.output/'exploratory-boundless-status.json', summary)
    return summary


def matching_fixed(output, site, target, training, validation, seed, ranks):
    fixed = next((path for path in (output/'step07.json', output/'exploratory-step07.json') if path.is_file()), None)
    rows = {} if fixed is None else {row['rank']: row for row in read_json(fixed)['grid'] if
        (row['site'], row['target'], row['job']['seed'], row['training_ids_sha256']) ==
        (vars(site), target, seed, digest([p['id'] for p in training]))}
    matched = {}
    for rank in ranks:
        if rank not in rows:
            matched[str(rank)] = {'status': 'unavailable'}
            continue
        receipt = rows[rank]
        scores = output/receipt['scores']
        if file_hash(scores) != receipt['scores_sha256']:
            raise Blocked('Changed fixed-rank validation score evidence')
        values = read_json(scores)
        if [row['id'] for row in values] != [pair['id'] for pair in validation]:
            matched[str(rank)] = {'status': 'unavailable', 'reason': 'different validation inventory'}
            continue
        selected = [row for row in values if row['primary'] and row['story_consistent']]
        matched[str(rank)] = {'analysis': 'exploratory', 'ia': _scores(selected),
                              'oriented_gap': _oriented_mean(selected) if selected else None,
                              'scores_sha256': receipt['scores_sha256']}
    return matched


def expanded_inventory(bands, spec, originals, targets):
    layers = [f'{spec.layer_module_path}.{layer}' for layer in range(spec.n_layers)]
    grid = fit_grid(bands, layers, originals, targets)
    middle = next((band['layers'] for band in bands if band['threshold'] == .5 and band['status'] == 'MEASURED'), [])
    midpoint = (min(middle)+max(middle))/2 if middle else None
    return grid, midpoint
