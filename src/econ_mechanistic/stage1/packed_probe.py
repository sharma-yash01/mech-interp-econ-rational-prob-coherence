"""One-pass feature replay for the routed development probes."""
from collections import defaultdict
from contextlib import nullcontext

import numpy as np
from safetensors import safe_open

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_mechanistic.shared.interventions import positions
from econ_mechanistic.stage1.packed_archive import read_features, verify_index
from econ_mechanistic.stage1.packed_capture import restore


def plan_feature_reads(train, validation, sites):
    def key(row, site, layer=None):
        boundary = f"layer.{site['layer'] if layer is None else layer}.output"
        return boundary, row['id'], tuple(positions(row, site['role']))

    plan = []
    for site in sites:
        groups = (train, validation)
        features = [[key(row, site) for row in group] for group in groups]
        baseline = [[key(row, site, 0) for row in group] for group in groups]
        geometry, records = [], []
        for row in validation:
            for payoff in row.get('geometry_payoffs', []):
                tokens = payoff['positions']
                if not tokens or not set(tokens) <= set(row['sites']['a']['numbers']):
                    raise Blocked('Number geometry requires declared option-A payoff tokens')
                geometry.append((f"layer.{site['layer']}.output", row['id'], tuple(tokens)))
                records.append({**row, 'amount': payoff['amount']})
        if len({r['cluster_id'] for r in records}) < 2:
            raise Blocked('Number geometry has insufficient validation clusters')
        plan.append({'site': site, 'features': features, 'baseline': baseline,
                     'geometry': geometry, 'geometry_rows': records})
    return plan


def features(output, capture, train, validation, sites, remote, *, replay_dir=None):
    plan = plan_feature_reads(train, validation, sites)
    requests = feature_requests(plan)
    transfers = {'objects': 0, 'bytes': 0}

    def downloaded(size):
        transfers['objects'] += 1
        transfers['bytes'] += size

    refs = {ref['key'].rsplit('/', 1)[-1]: ref for ref in capture['objects']}
    values = {}
    if 'batches' in capture:
        from econ_mechanistic.stage1.archive_batches import restore as restore_batch

        keys = {digest(key): key for group in requests.values() for key in group}
        for batch in capture['batches']:
            retained = batch['features']
            if not retained:
                continue
            name = retained['file']
            local = output/name
            if local.exists():
                scope = nullcontext(output)
            else:
                downloaded(batch['ref']['size_bytes'])
                scope = restore_batch(output, batch, remote, selected={name})
            with scope as folder:
                path = folder/name
                if file_hash(path) != retained['sha256']:
                    raise Blocked('Retained probe features failed checksum verification')
                with safe_open(path, framework='np') as pack:
                    if sorted(pack.keys()) != retained['keys']:
                        raise Blocked('Restored probe feature membership changed')
                    for key in pack.keys():
                        if key not in keys:
                            raise Blocked('Probe design or retained feature inventory changed')
                        values[keys.pop(key)] = pack.get_tensor(key)
        if keys:
            raise Blocked('Batched capture omitted required retained probe features')
        requests.clear()
    for name, ref in refs.items():
        if not name.endswith('.index.json'):
            continue
        path = output/name
        if file_hash(path) != ref['sha256']:
            raise Blocked('Packed index changed after verified capture')
        index = read_json(path)
        verify_index(index, expected_run=capture['run_sha256'])
        keys = [key for row in index['prompts'] for key in requests.pop(row['id'], ())]
        if not keys:
            continue
        ref = refs[index['payload']['file']]
        if any(ref[k] != index['payload'][k] for k in ('sha256', 'size_bytes')):
            raise Blocked('Packed payload receipt differs from its index')
        with restore(output, ref, index, remote, verified=downloaded, replay_dir=replay_dir) as pack:
            values.update(read_features(pack, index, keys, payload_verified=True))
    if requests:
        raise Blocked('Packed capture omitted required development rows')

    def matrix(keys):
        return np.stack([values[key] for key in keys])

    result = [{'site': item['site'], 'features': tuple(map(matrix, item['features'])),
               'baseline': tuple(map(matrix, item['baseline'])), 'geometry': matrix(item['geometry']),
               'geometry_rows': item['geometry_rows']} for item in plan]
    return result, transfers


def feature_requests(plan):
    requests = defaultdict(set)
    for item in plan:
        for key in (item['geometry'] + sum(item['features'], []) + sum(item['baseline'], [])):
            requests[key[1]].add(key)
    return requests


def analyze(replayed, train, validation, bundle, gates, settings, *, seed, publish_span,
            baseline_fits=None, checkpoint=None):
    """Apply the existing Step 6 ridge, profile and number-geometry evaluators."""
    from econ_mechanistic.stage1 import archive_probe
    from econ_mechanistic.stage1.probe_profiles import grid_profile, rsa_alpha_difference
    from econ_mechanistic.stage1.probes import fit_probe

    results = []
    train_groups, validation_groups = ([r['cluster_id'] for r in group] for group in (train, validation))
    for item in replayed:
        site, features, layer0 = item['site'], item['features'], item['baseline']
        view = None
        if baseline_fits is not None:
            role = site['role']
            view = digest([role, [[positions(row, role) for row in group] for group in (train, validation)]])
        report = archive_probe.analyze(train, validation, features, layer0, settings, seed=seed,
                                       baseline_fits=baseline_fits, baseline_view=view)
        if bundle.get('own_choice_by_listing_order'):
            by_order = {}
            for option in ('a', 'b'):
                masks = [np.array([row['listing_order'][0] == option for row in group], dtype=bool)
                         for group in (train, validation)]
                groups = [[{**row, 'targets': {'own_choice': row['job1_gap']}}
                           for row, keep in zip(group, mask, strict=True) if keep]
                          for group, mask in zip((train, validation), masks, strict=True)]
                if any(not rows or any(row['job1_gap'] is None or not np.isfinite(row['job1_gap']) for row in rows)
                       for rows in groups):
                    raise Blocked('Own-choice probe needs saved development A-minus-B logit gaps in both orders')
                by_order[f'{option}_first'] = archive_probe.analyze(
                    *groups, tuple(matrix[mask] for matrix, mask in zip(features, masks, strict=True)),
                    tuple(matrix[mask] for matrix, mask in zip(layer0, masks, strict=True)),
                    settings, seed=seed, baseline_fits=baseline_fits, baseline_view=view)
            report['own_choice_by_listing_order'] = by_order
        span = publish_span(site, features) if site['role'] == 'a_span' else None
        profiles = {}
        for kind in sorted(bundle['profiles']):
            grid = settings[kind+'_grid']
            y = np.array([r['profile_values'][kind] for r in train], float).T
            vy = np.array([r['profile_values'][kind] for r in validation], float).T
            if y.shape != (len(grid), len(train)) or vy.shape != (len(grid), len(validation)):
                raise Blocked('Probe profile values differ from the frozen parameter grid')
            estimated = [fit_probe(features[0], left, train_groups, features[1], right, validation_groups, settings)[1]
                         ['validation_predictions'] for left, right in zip(y, vy)]
            threshold = ('curvature_peak_minus_ev_r2_min' if kind == 'curvature' else 'weighting_peak_minus_gamma1_r2_min')
            mask = [r['dissociation' if kind == 'curvature' else 'longshot'] for r in validation]
            profiles[kind] = grid_profile(grid, vy, estimated, validation, mask,
                                          behavioral_ci=bundle['design']['behavioral_intervals'][kind],
                                          min_gain=gates['probes'][threshold], repetitions=gates['bootstrap']['descriptive_B'],
                                          seed=seed)
        geometry = item['geometry_rows']
        numbers = rsa_alpha_difference(item['geometry'], [r['amount'] for r in geometry], geometry,
                                       settings['curvature_grid'], bundle['geometry_draws'], seed=seed)
        result = {'site': site, **report, 'profiles': profiles, 'number_geometry': numbers,
                  'target_aliases': {'chance_of_winning': {'target': 'probability_of_minimum',
                                                         'offset_from_signed_target': 1}},
                  'span_archive': span}
        if checkpoint is not None:
            checkpoint(result)
        results.append(result)
    return results


def export_span(output, site, groups, values, ledger, policy):
    """Publish split-specific pooled span matrices through the same model-scoped spool."""
    import torch

    from econ_interp.shared.io import canonical
    from econ_interp.shared.reports.review import _publish
    from econ_mechanistic.stage1.packed_archive import layout, write_tensors
    from econ_mechanistic.stage1.packed_capture import enqueue, reserve

    directory = output/'span-sites'/f"layer-{site['layer']}"
    directory.mkdir(parents=True, exist_ok=True)
    policy = policy.model_copy(update={'prefix': f"{policy.prefix}/span-sites/layer-{site['layer']}"})
    chunks = {}
    for group, matrix in zip(groups, values):
        split = group[0]['split']
        if (split not in {'train', 'validation'} or any(row['split'] != split for row in group)
                or matrix.ndim != 2 or len(matrix) != len(group) or not np.isfinite(matrix).all()):
            raise Blocked('Invalid split-specific pooled span features')
        per_object = min(len(group), (policy.max_object_bytes-4096)//(4*matrix.shape[1]))
        if per_object < 1:
            raise Blocked('Pooled span feature row exceeds the single PUT limit')
        chunks[split] = []
        for start in range(0, len(group), per_object):
            stop = start+per_object
            tensor = torch.from_numpy(np.ascontiguousarray(matrix[start:stop], dtype=np.float32))
            specs = {'residual': ('F32', tuple(tensor.shape))}
            key = f'exploratory-{split}-{start}.safetensors'
            path = directory/key
            # A sealed per-object reference enables an idempotent retry after eviction.
            metadata = directory/(key+'.json')
            if metadata.exists():
                ref = read_json(metadata)
                upload = enqueue(ledger, policy, path, evict=True, payload=ref)
            else:
                with reserve(output, ledger, policy, layout(specs)[2]):
                    ref, _, _ = write_tensors(path, specs, {'residual': tensor})
                    _publish(metadata, canonical(ref)+b'\n')
                    upload = enqueue(ledger, policy, path, evict=True, payload=ref)
            chunks[split].append({'ids': [row['id'] for row in group[start:stop]], **ref, 'object': upload})
    index = directory/'exploratory-span-features.json'
    _publish(index, canonical({'kind': 'pooled_span_features', 'analysis': 'exploratory', 'chunks': chunks})+b'\n')
    object_ref = enqueue(ledger, policy, index)
    ledger.wait(scope=directory)
    return object_ref
