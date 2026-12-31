"""Localization and routing summaries shared by isolated fixtures and study runs."""
from collections import Counter, defaultdict

import numpy as np

from econ_interp.shared.analysis.bootstrap import groups
from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.interventions import Site, positions
from econ_mechanistic.stage1.routing import knockout


BAND_RULE = 'last downward span crossing through first upward answer crossing (strict, inclusive layers)'


def pooled_ratio(rows, numerator, denominator, *, repetitions, seed):
    """Cluster bootstrap the entire ratio, preserving repeated prompt occurrences."""
    first = np.asarray(numerator, dtype=float)
    second = np.asarray(denominator, dtype=float)
    if first.shape != (len(rows),) or second.shape != (len(rows),) or not np.isfinite([first, second]).all():
        raise ValueError('Pooled effects must be finite and aligned')
    n_clusters = len({row['cluster_id'] for row in rows})
    summary = {'n': len(rows), 'clusters': n_clusters, 'estimate': None, 'ci95': None,
               'undefined_bootstrap_draws': 0, 'repetitions': repetitions, 'seed': seed,
               'numerator_mean': float(first.mean()) if len(rows) else None,
               'denominator_mean': float(second.mean()) if len(rows) else None}
    if n_clusters < 2 or not second.sum():
        return summary
    if repetitions < 2:
        raise ValueError('Cluster intervals require at least two resamples')
    strata = defaultdict(list)
    for _, indices in sorted(groups(rows).items()):
        kinds = {rows[i]['b_type'] for i in indices}
        if len(kinds) != 1:
            raise ValueError('A connected cluster crosses B-type strata; resolve design before resampling')
        strata[next(iter(kinds))].append((first[indices].sum(), second[indices].sum()))
    summary['estimate'] = float(first.sum()/second.sum())
    rng = np.random.default_rng(seed)
    totals = np.zeros((repetitions, 2))
    for _, amounts in sorted(strata.items()):
        per_cluster = np.asarray(amounts)
        count = len(amounts)
        for start in range(0, repetitions, 128):
            end = min(start+128, repetitions)
            selected = rng.integers(0, count, size=(end-start, count))
            totals[start:end] += per_cluster[selected].sum(axis=1)
    summary['undefined_bootstrap_draws'] = int(np.count_nonzero(totals[:, 1] == 0.))
    if not summary['undefined_bootstrap_draws']:
        summary['ci95'] = np.quantile(totals[:, 0]/totals[:, 1], [.025, .975]).tolist()
    return summary


def localization_table(rows, *, repetitions, seed):
    by_site = defaultdict(list)
    for row in rows:
        by_site[row['layer'], row['role'], row['a_first_sign'], row['screen']].append(row)
    result = []
    for (layer, role, order, screen), bucket in sorted(by_site.items()):
        signs = np.sign([row['predicted_change'] for row in bucket])
        baseline = np.asarray([r['baseline_gap'] for r in bucket])
        patch = np.asarray([r['patched_gap'] for r in bucket])-baseline
        swap = np.asarray([r['input_swap_gap'] for r in bucket])-baseline
        estimate = pooled_ratio(bucket, signs*patch, signs*swap, repetitions=repetitions, seed=seed)
        result.append({'layer': layer, 'role': role, 'order': order, 'screen': screen, **estimate})
    return result


def compare(metric, threshold, basis, *, minimum):
    if metric['ci95'] is None:
        return 'UNRESOLVED'
    if basis == 'point_estimate_with_cluster_ci':
        return 'PASS' if (metric['estimate'] >= threshold if minimum else metric['estimate'] <= threshold) else 'FAIL'
    if basis != 'cluster_ci':
        raise ValueError('Unknown registered threshold comparison')
    low, high = metric['ci95']
    above_limit = low >= threshold if minimum else high <= threshold
    below_limit = high < threshold if minimum else low > threshold
    if above_limit:
        return 'PASS'
    if below_limit:
        return 'FAIL'
    return 'UNRESOLVED'


def logit_effects(rows, *, repetitions, seed):
    """Paired descriptive effects on the A-minus-B logit gap."""
    patches = np.asarray([r['patched_gap']-r['baseline_gap'] for r in rows])
    swaps = np.asarray([r['input_swap_gap']-r['baseline_gap'] for r in rows])
    values = np.column_stack((patches, swaps, patches-swaps))
    rng = np.random.default_rng(seed)
    cluster_count = len({r['cluster_id'] for r in rows})
    ci = [None]*values.shape[1]
    if cluster_count >= 2:
        strata = defaultdict(list)
        for indices in groups(rows).values():
            kinds = {rows[i]['b_type'] for i in indices}
            if len(kinds) != 1:
                raise ValueError('A connected cluster crosses B-type strata')
            strata[next(iter(kinds))].append([len(indices), *values[indices].sum(axis=0)])
        draws = np.zeros((repetitions, 4))
        for _, cells in sorted(strata.items()):
            array = np.asarray(cells)
            for start in range(0, repetitions, 128):
                stop = min(start+128, repetitions)
                indices = rng.integers(len(array), size=(stop-start, len(array)))
                draws[start:stop] += array[indices].sum(axis=1)
        ci = np.quantile(draws[:, 1:]/draws[:, :1], [.025, .975], axis=0).T.tolist()
    result = {name: {'mean': float(values[:, j].mean()), 'ci95': ci[j]}
              for j, name in enumerate(('patch', 'input_swap', 'patch_minus_input_swap'))}
    difference = result['patch_minus_input_swap']['ci95']
    return {'n': len(rows), 'clusters': cluster_count, 'units': 'logits', **result,
            'patch_differs_from_input_swap': difference is not None and (difference[0] > 0 or difference[1] < 0)}


def _effect_table(rows, *, repetitions, seed, analysis):
    by_site = defaultdict(list)
    for row in rows:
        by_site[row['cell'], row['layer'], row['role'], row['a_first_sign']].append(row)
    return [{'cell': cell, 'layer': layer, 'role': role, 'order': order, 'analysis': analysis,
             **logit_effects(bucket, repetitions=repetitions, seed=seed),
             'minimum_valid_label_mass': min(r['valid_mass'] for r in bucket)}
            for (cell, layer, role, order), bucket in sorted(by_site.items())]


def signed_record(pair, *, layer, role, module, baseline, swapped, patched, valid_mass):
    raw_patch, raw_swap = patched-baseline, swapped-baseline
    direction = float(np.sign(pair['predicted_change']))
    if not np.isfinite([baseline, swapped, patched, valid_mass, direction, pair['predicted_change']]).all():
        raise Blocked('Nonfinite localization measurement')
    return {**{k: pair[k] for k in ('cluster_id', 'b_type', 'cell', 'a_first_sign', 'predicted_change')},
            'pair_id': pair['id'], 'layer': layer, 'role': role, 'module': module,
            'baseline_gap': baseline, 'input_swap_gap': swapped, 'patched_gap': patched, 'valid_mass': valid_mass,
            'orientation': direction, 'patch_effect': raw_patch, 'input_swap_effect': raw_swap,
            'signed_patch_effect': direction*raw_patch, 'signed_input_swap_effect': direction*raw_swap}


def handoff_bands(rows, control_rows, *, layers, thresholds, repetitions, seed):
    roles = ('a_span', 'answer_position')
    by_site = defaultdict(dict)
    for row in rows:
        if row['cell'] == 1 and row['a_first_sign'] == 1 and row['role'] in roles:
            key = row['layer'], row['role']
            if row['pair_id'] in by_site[key]:
                raise Blocked('Duplicate pair measurement in the O28 handoff curves')
            by_site[key][row['pair_id']] = row
    ids = sorted(by_site[0, 'a_span'])
    curve = []
    for layer, module in enumerate(layers):
        entry = {'layer': layer, 'module': module}
        for role in roles:
            bucket = by_site[layer, role]
            if not set(ids) <= bucket.keys() or (role == 'a_span' and set(ids) != bucket.keys()):
                raise Blocked('O28 curves do not use the same equal-length pairs at every layer')
            matched = [bucket[key] for key in ids]
            entry[role] = pooled_ratio(matched, [r['signed_patch_effect'] for r in matched],
                                       [r['signed_input_swap_effect'] for r in matched],
                                       repetitions=repetitions, seed=seed)
        curve.append(entry)
    result = {'analysis': 'exploratory', 'cell': 1, 'listing_order': 'first_listed',
              'boundary_rule': BAND_RULE,
              'equal_length_pairs': len(ids), 'curve': curve, 'control_errors': control_rows, 'bands': []}
    for threshold in thresholds:
        crossings = {}
        for role in roles:
            values = [row[role]['estimate'] for row in curve]
            crossings[role] = {
                'below': [i for i, (a, b) in enumerate(zip(values, values[1:]), 1)
                          if a is not None and b is not None and a >= threshold > b],
                'above': [i for i, (a, b) in enumerate(zip(values, values[1:]), 1)
                          if a is not None and b is not None and a <= threshold < b],
                'undefined_layers': [i for i, value in enumerate(values) if value is None],
                'undefined_interval_layers': [i for i, row in enumerate(curve) if row[role]['ci95'] is None],
            }
        start = next(iter(reversed(crossings['a_span']['below'])), None)
        end = next(iter(crossings['answer_position']['above']), None)
        missing = start is None or end is None
        overlap = not missing and start > end
        covered = [] if missing or overlap else list(range(start, end+1))
        incomplete = any(details['undefined_layers'] for details in crossings.values())
        result['bands'].append({
            'threshold': threshold, 'status': 'UNRESOLVED' if missing or overlap or incomplete else 'MEASURED',
            'missing_crossing': missing, 'overlapping_crossings': overlap, 'crossings': crossings,
            'span_endpoint': curve[start] if start is not None else None,
            'answer_endpoint': curve[end] if end is not None else None,
            'layers': covered})
    return result


def localize(kernel, pairs, *, layers, primary, repetitions, seed, npe_min,
             basis='point_estimate_with_cluster_ci', ranking_cells=(1, 3), screen_cells=(1, 3),
             exploratory_roles=(), zero_layers=(), zero_atol=None, handoff_thresholds=()):
    order = {'first_listed': 1, 'second_listed': -1}[primary['position']]
    chosen = [p for p in pairs if p['cell'] in screen_cells and p['template'] == primary['template']
              and p['frame'] == primary['frame']]
    if not chosen or any(not np.isfinite(p['predicted_change']) for p in chosen):
        raise Blocked('Missing finite Cell 1 and Cell 3 train contrasts')
    for pair in chosen:
        kernel.check([pair['recipient'], pair['donor']])
        if any(pair[side]['split'] != ('fixture' if kernel.fixture else 'train') for side in ('recipient', 'donor')):
            raise Blocked('Localization requires train pairs')
    cutoffs = {listed: float(np.quantile(changes, .75)) for listed in {-1, 1}
               if (changes := [abs(p['predicted_change']) for p in chosen
                               if p['cell'] in ranking_cells and p['a_first_sign'] == listed])}
    measurements, supplementary, exploratory, signed, control_rows = [], [], [], [], []
    drops, zero_max, bad_prefixes = Counter(), defaultdict(float), Counter()
    baselines = {}
    for pair in chosen:
        recipient, donor = pair['recipient'], pair['donor']
        span_match = len(positions(recipient, 'a_span')) == len(positions(donor, 'a_span'))
        if not span_match:
            drops[pair['cell']] += 1
        for row in (recipient, donor):
            if row['id'] not in baselines:
                baselines[row['id']] = float(kernel.baseline(row)['gap'])
        ranks_sites = pair['cell'] in ranking_cells
        inspect_extra = ranks_sites and pair['a_first_sign'] == 1
        roles = tuple(role for role in ('a_final', 'a_span', 'answer_position', *(exploratory_roles if inspect_extra else ()))
                      if role != 'a_span' or span_match)
        sources = kernel.capture_sites(donor, [Site(module, role) for module in layers for role in roles])
        for layer, module in enumerate(layers):
            zero_control = inspect_extra and layer in zero_layers
            if zero_control:
                left = positions(recipient, 'before_a')[0]+1
                right = positions(donor, 'before_a')[0]+1
                key = pair['cell'], layer
                if recipient['input_ids'][:left] != donor['input_ids'][:right]:
                    if not handoff_thresholds:
                        raise Blocked('The pre-option zero-effect control requires identical token prefixes')
                    bad_prefixes[key] += 1
                    control_rows.append({'pair_id': pair['id'], 'cluster_id': pair['cluster_id'], 'cell': pair['cell'],
                                         'layer': layer, 'module': module, 'error': None,
                                         'reason': 'token_prefix_mismatch'})
                else:
                    patch = kernel.patch(recipient, donor, Site(module, 'before_a'))
                    error = float(patch['gap'])-baselines[recipient['id']]
                    if not np.isfinite(error):
                        raise Blocked('Nonfinite pre-option control')
                    zero_max[key] = max(zero_max[key], abs(error))
                    if handoff_thresholds:
                        control_rows.append({'pair_id': pair['id'], 'cluster_id': pair['cluster_id'], 'cell': pair['cell'],
                                             'layer': layer, 'module': module, 'error': error})
            for role in roles:
                patch = kernel.patch(recipient, donor, Site(module, role), source=sources[Site(module, role)])
                record = signed_record(pair, layer=layer, role=role, module=module,
                                       baseline=baselines[recipient['id']], swapped=baselines[donor['id']],
                                       patched=float(patch['gap']), valid_mass=float(patch['valid_mass']))
                if handoff_thresholds:
                    signed.append(record)
                if role in exploratory_roles:
                    exploratory.append(record)
                elif ranks_sites:
                    measurements.append({**record, 'screen': 'all'})
                    if abs(pair['predicted_change']) >= cutoffs[pair['a_first_sign']]:
                        measurements.append({**record, 'screen': 'larger'})
                else:
                    supplementary.append(record)
    sites = localization_table(measurements, repetitions=repetitions, seed=seed)
    complementary = _effect_table(supplementary, repetitions=repetitions, seed=seed, analysis='secondary')
    for item in sites:
        item['module'] = layers[item['layer']]
        item['cells_with_patch_swap_difference'] = [r['cell'] for r in complementary
            if (r['layer'], r['role'], r['order']) == (item['layer'], item['role'], item['order'])
            and r['patch_differs_from_input_swap']]
    fallback_order = [('all', 'a_final'), ('larger', 'a_final'), ('all', 'answer_position')]
    attempts, candidates = [], []
    for screen, role in fallback_order:
        tested = [s for s in sites if (s['screen'], s['role'], s['order']) == (screen, role, order)]
        judgments = [compare(site, npe_min, basis, minimum=True) for site in tested]
        candidates = [s for s, verdict in zip(tested, judgments) if verdict == 'PASS']
        attempts.append({'screen': screen, 'role': role, 'sites': len(tested),
                         'resolved': sum(verdict != 'UNRESOLVED' for verdict in judgments)})
        if candidates:
            break
    exhausted = not candidates and all(a['sites'] and a['resolved'] == a['sites'] for a in attempts)
    result = {'model_revision': kernel.revision, 'measurements': measurements, 'sites': sites,
            'condition': primary, 'span_drops_by_cell': {str(cell): drops[cell] for cell in screen_cells},
            'supplementary_cells': complementary, 'candidates': candidates,
            'fallbacks': attempts, 'order': order,
            'decision': 'PASS' if candidates else 'FAIL' if exhausted else 'UNRESOLVED',
            'branch_taken': 'candidates' if candidates else (
                'behavioral_only_fallbacks_exhausted' if exhausted else 'localization_unresolved')}
    if exploratory_roles or zero_layers:
        controls = []
        for cell, layer in sorted(zero_max.keys() | bad_prefixes.keys()):
            error = zero_max.get((cell, layer))
            invalid = bad_prefixes[cell, layer]
            controls.append({'cell': cell, 'layer': layer, 'analysis': 'exploratory', 'max_abs_logit_effect': error,
                             'atol': zero_atol, 'prefix_mismatches': invalid,
                             'pass': error is not None and error <= zero_atol and not invalid})
        result['exploratory_sites'] = {'sites': _effect_table(exploratory, repetitions=repetitions, seed=seed,
                                                             analysis='exploratory'), 'zero_effect_controls': controls}
        if zero_layers and (not controls or not all(r['pass'] for r in controls)):
            result.update(decision='UNRESOLVED', branch_taken='pre_option_zero_control_failed', candidates=[])
    if handoff_thresholds:
        result['exploratory_sites']['measurements'] = signed
        result['exploratory_sites']['pre_option_control_measurements'] = control_rows
        result['exploratory_sites']['handoff'] = handoff_bands(
            signed, controls, layers=layers, thresholds=handoff_thresholds, repetitions=repetitions, seed=seed)
    return result


def fixed_chance_effects(kernel, pairs, localization, *, layers, repetitions, seed):
    """Measure the D69 supplementary contrast separately from site selection."""
    from econ_interp.stage0.stimuli.fixed_chance import DIRECTIONS, NAME

    by_site = defaultdict(list)
    span_drops = Counter()
    split = 'fixture' if kernel.fixture else 'train'
    for pair in pairs:
        recipient, donor = pair['recipient'], pair['donor']
        if (pair['cell'] != NAME or pair['analysis'] != 'exploratory' or pair['direction'] not in DIRECTIONS
                or recipient['split'] != split or donor['split'] != split):
            raise Blocked('D69 localization requires exploratory train contrasts')
        kernel.check([recipient, donor])
        baseline, swapped = (float(kernel.baseline(row)['gap']) for row in (recipient, donor))
        span_match = len(positions(recipient, 'a_span')) == len(positions(donor, 'a_span'))
        if not span_match:
            span_drops[pair['direction']] += 1
        roles = ('a_final', *(('a_span',) if span_match else ()), 'answer_position')
        sources = kernel.capture_sites(donor, [Site(module, role) for module in layers for role in roles])
        for layer, module in enumerate(layers):
            for role in roles:
                patched = kernel.patch(recipient, donor, Site(module, role), source=sources[Site(module, role)])
                record = signed_record(pair, layer=layer, role=role, module=module, baseline=baseline,
                                       swapped=swapped, patched=float(patched['gap']), valid_mass=float(patched['valid_mass']))
                by_site[pair['direction'], layer, role].append({**record, 'direction': pair['direction']})
    cell_three = {(r['layer'], r['role']): r for r in localization['supplementary_cells']
                  if r['cell'] == 3 and r['order'] == localization['order']}
    by_reference = defaultdict(list)
    for row in localization['measurements']:
        if row['cell'] == 3 and row['screen'] == 'all' and row['a_first_sign'] == localization['order']:
            by_reference[row['layer'], row['role']].append(row)
    cell_three.update({key: logit_effects(rows, repetitions=repetitions, seed=seed) for key, rows in by_reference.items()})
    return {'analysis': 'exploratory', 'contrast': NAME, 'span_drops_by_direction': dict(span_drops),
            'measurements': [row for _, rows in sorted(by_site.items()) for row in rows],
            'sites': [{'direction': direction, 'layer': layer, 'role': role, 'analysis': 'exploratory',
                       'minimum_valid_label_mass': min(row['valid_mass'] for row in rows),
                       'fixed_chance': logit_effects(rows, repetitions=repetitions, seed=seed),
                       'fixed_ev_cell3': cell_three.get((layer, role))}
                      for (direction, layer, role), rows in sorted(by_site.items())]}


def deepest_span_block(sites, *, order, count, minimum):
    eligible = {s['layer']: s for s in sites if s['role'] == 'a_span' and s['order'] == order
                and s['screen'] == 'all' and compare(s, minimum, 'cluster_ci', minimum=True) == 'PASS'}
    for last in sorted(eligible, reverse=True):
        layers = range(last-count+1, last+1)
        if all(layer in eligible for layer in layers):
            return [eligible[layer] for layer in layers]
    return []


def route(kernel, pairs, localization, *, layers, attention_path, repetitions, seed, cost_max, npe_min, count,
          basis='point_estimate_with_cluster_ci', report_cells=(), exploratory=False, exact_span_block=False):
    accepted, tables = [], []
    cache = {}
    def measure(selected, site, modules):
        rows = []
        for pair in selected:
            for side in ('recipient', 'donor'):
                row = pair[side]
                key = (site['layer'], row['id'])
                if key not in cache:
                    baseline = float(kernel.baseline(row)['gap'])
                    columns = (row['sites']['a']['numbers'], [row['sites']['a']['final']])
                    effects = [float(knockout(kernel, row, modules, col)['gap']) if modules else baseline
                               for col in columns]
                    cache[key] = (baseline, effects)
                baseline, effects = cache[key]
                rows.append({'pair_id': pair['id'], 'prompt_id': row['id'], 'cluster_id': pair['cluster_id'],
                             'b_type': pair['b_type'], 'baseline': baseline, 'numbers': effects[0], 'final': effects[1]})
        baseline = np.asarray([row['baseline'] for row in rows])
        costs = {key: pooled_ratio(rows, np.sign(baseline)*(baseline-[row[key] for row in rows]),
                                   abs(baseline), repetitions=repetitions, seed=seed) for key in ('numbers', 'final')}
        return rows, costs

    for site in localization['candidates']:
        layer = site['layer']
        modules = [module+'.'+attention_path for module in layers[layer+1:]]
        pair_ids = {row['pair_id'] for row in localization['measurements']
                    if (row['layer'], row['role'], row['screen'], row['a_first_sign']) ==
                    (layer, site['role'], site['screen'], site['order'])}
        rows, costs = measure([pair for pair in pairs if pair['id'] in pair_ids], site, modules)
        tables.append({'candidate': site, 'layers': modules, 'rows': rows, **costs})
        if exploratory:
            continue
        judgment = compare(costs['numbers'], cost_max, basis, minimum=False)
        if judgment == 'UNRESOLVED' or site['role'] == 'answer_position':
            # An answer-position scalar does not establish two distinct option slots.
            continue
        if exact_span_block or judgment == 'PASS':
            accepted.append(site)
            continue
        accepted.extend(s for s in localization['sites'] if s['role'] == 'a_span' and s['layer'] == layer
                        and s['order'] == site['order'] and s['screen'] == site['screen']
                        and compare(s, npe_min, basis, minimum=True) == 'PASS')
    if exploratory:
        return {'analysis': 'exploratory', 'knockouts': tables}
    if exact_span_block:
        selected = sorted(accepted, key=lambda s: s['layer']) if len(accepted) == count else []
    else:
        selected = sorted(accepted, key=lambda s: (-s['estimate'], s['layer'], s['role'] != 'a_final'))[:count]
    by_cell = []
    if report_cells:
        condition = localization['condition']
        for site in selected:
            modules = [module+'.'+attention_path for module in layers[site['layer']+1:]]
            for cell in report_cells:
                items = [pair for pair in pairs if pair['cell'] == cell and pair['a_first_sign'] == site['order']
                         and (pair['template'], pair['frame']) == (condition['template'], condition['frame'])]
                _, costs = measure(items, site, modules)
                by_cell.append({'cell': cell, 'site': site, **costs})
    return {'decision': 'PASS' if selected else 'UNRESOLVED', 'sites': selected, 'knockouts': tables,
            'knockout_costs_by_cell': by_cell}


def cross_label_diagnostic(kernel, pairs, localization, sites, *, repetitions, seed):
    """Compare the same replacement under the two donor label assignments."""
    indexed = {p['id']: p for p in pairs}
    result = []
    for site in sites:
        rows = []
        skipped = 0
        for row in localization['measurements']:
            if any(row[key] != item for key, item in (('layer', site['layer']), ('role', site['role']),
                                                     ('screen', site['screen']), ('a_first_sign', site['order']))):
                continue
            pair = indexed[row['pair_id']]
            recipient, donor = pair['recipient'], pair['counter_label_donor']
            role = site['role']
            if len(positions(recipient, role)) != len(positions(donor, role)):
                skipped += 1
                continue
            swapped = kernel.patch(recipient, donor, Site(site['module'], role))
            rows.append({**row, 'cross_label_gap': float(swapped['gap'])})
        signs = np.sign([r['predicted_change'] for r in rows])
        effect = signs*np.asarray([r['cross_label_gap']-r['patched_gap'] for r in rows])
        summary = pooled_ratio(rows, effect, np.ones(len(rows)), repetitions=repetitions, seed=seed)
        result.append({'site': site, 'unequal_span_omissions': skipped, 'oriented_cross_minus_within': summary,
                       'interpretation': 'diagnostic'})
    return result


def route_handoff(kernel, pairs, extra, localized, **routing):
    """Report routing throughout O28's bands under O29's separate scope."""
    handoff = extra['handoff']
    membership = defaultdict(list)
    for band in handoff['bands']:
        if band['status'] == 'MEASURED':
            for layer in band['layers']:
                membership[layer].append(band['threshold'])
    matched = {row['pair_id'] for row in extra['measurements']
               if row['cell'] == 1 and row['a_first_sign'] == 1 and row['role'] == 'a_span'}
    if membership and not matched <= {pair['id'] for pair in pairs}:
        raise Blocked('O28 routing is missing bound equal-length pairs')
    span_check = localized['scientific_checks']['D40'].get('1', {})
    controls = handoff['control_errors']
    max_control = max((item['max_abs_logit_effect'] for item in controls
                       if item['max_abs_logit_effect'] is not None), default=None)
    candidates, blocked = [], []
    for measure in handoff['curve']:
        layer = measure['layer']
        if layer not in membership:
            continue
        for role in ('answer_position', 'a_span'):
            site = {'analysis': 'exploratory', 'role': role, 'layer': layer, 'module': measure['module'],
                    'bands': membership[layer], 'order': 1, 'screen': 'equal_length_cell_1', **measure[role],
                    'interpretation': 'decision_signal' if role == 'answer_position' else 'option_a_span',
                    'max_pre_option_control_error': max_control}
            if role == 'a_span' and span_check.get('decision') != 'PASS':
                blocked.append({'site': site, 'missing_prerequisite': 'D40 Cell 1 span eligibility'})
                continue
            site['effect_resolution'] = ('UNRESOLVED' if site['ci95'] is None or max_control is None
                                         or abs(site['numerator_mean']) <= max_control else 'ESTIMATED')
            candidates.append(site)
    rows = [{**row, 'screen': 'equal_length_cell_1'} for row in extra['measurements']
            if row['cell'] == 1 and row['a_first_sign'] == 1 and row['pair_id'] in matched]
    source = {'candidates': candidates, 'measurements': rows, 'sites': []}
    cross_label = cross_label_diagnostic(kernel, pairs, source,
                                        [s for s in candidates if s['role'] == 'answer_position'],
                                        repetitions=routing['repetitions'], seed=routing['seed'])
    measured = route(kernel, pairs, source, exploratory=True, **routing)
    for table in measured['knockouts']:
        table['reference_cost_max'] = routing['cost_max']
        table['numbers_verdict'] = compare(table['numbers'], routing['cost_max'], routing['basis'], minimum=False)
        table['final_verdict'] = compare(table['final'], routing['cost_max'], routing['basis'], minimum=False)
    return {**measured, 'bands': handoff['bands'], 'blocked': blocked, 'cross_label_diagnostic': cross_label,
            'sites': candidates}
