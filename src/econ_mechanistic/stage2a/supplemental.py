"""Frozen non-test cue diagnostics, decoys, and correlational profile bridges."""
from collections import defaultdict
from itertools import product
from random import Random

import numpy as np
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet
from econ_interp.shared.lotteries import Lottery, fosd
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.templates import render
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.profile import choice_indices
from econ_interp.stage0.stimuli.job3_inputs import CUES, cues, stopping_stage
from econ_interp.stage0.stimuli.profile_items import construct
from econ_mechanistic.shared.interventions import positions
from econ_mechanistic.stage2a import followup_scores as scores
from econ_mechanistic.stage2a.followup import patch_row
from econ_mechanistic.stage2a.readouts import decode, listing_role, project
from econ_mechanistic.stage2a.replay import control_bundle


def cue_tests(rows, *, encode, live, site, winner, gates, settings, load_instrument, degradation):
    groups = defaultdict(list)
    for row in rows:
        if row['recipient']['split'] not in {'pilot', 'train', 'validation'}:
            raise Blocked('Cue diagnostics refuse protected prompts')
        a, b, donor = [Lottery.from_dict(item) for item in (row['recipient']['a'], row['recipient']['b'], row['donor_a'])]
        stage, after = stopping_stage(a, b, gates), stopping_stage(donor, b, gates)
        changed = [key for key, x, y in zip(CUES, cues(a), cues(donor), strict=True) if x != y]
        if (changed != [stage] or (stage, after, stage != after) !=
                (row['cue'], row['donor_stopping_stage'], row['cue_switching'])):
            raise Blocked('Heuristic stopping stage changed from the frozen design')
        condition = (row['recipient']['template'], row['recipient']['frame'], row['recipient']['a_first_sign'])
        groups[stage, row['cue_switching'], row['recipient']['split'], condition].append(encode(row))

    reports = []
    from econ_mechanistic.stage2a.scoring import effects
    for (cue, switching, split, condition), pairs in sorted(groups.items()):
        def measure(target):
            fit, permuted, random = control_bundle(winner, gates, target)
            fitted_target = fit['job']['target']
            module = load_instrument(fit)
            observed = [patch_row(live, pair, site, module, fitted_target) for pair in pairs]
            controls = {}
            for i, ref in enumerate(permuted):
                null = load_instrument(ref)
                controls[f'permuted:{i}'] = [patch_row(live, pair, site, null, fitted_target) for pair in pairs]
            rank = fit['job']['rank']
            for item in random:
                random_module = load_instrument((rank, item['seed']))
                controls[f'random:{rank}:{item["seed"]}'] = [
                    patch_row(live, pair, site, random_module, fitted_target) for pair in pairs]
            check = degradation(fit, observed)
            return observed, scores.causal(observed, controls, gates, settings, check)

        patched, cue_effect = measure(cue)
        compared, value_effect = measure('winner')
        # Use the same value-predicted direction for both interventions in this comparison.
        aligned = [{**row, 'predicted_change': other['predicted_change']}
                   for row, other in zip(patched, compared, strict=True)]
        ratio = scores.paired_fraction(compared, effects(aligned)[0], effects(compared)[0], settings)
        estimate = ratio['estimate']
        decision = 'UNRESOLVED'
        if (estimate is not None and ratio['ci95'] is not None
                and all(r.get('degradation', {}).get('decision') == 'PASS' for r in (cue_effect, value_effect))):
            decision = 'PASS' if estimate <= gates['cue_tests']['cue_only_max_share_of_value_effect'] else 'FAIL'
        reports.append({'cue': cue, 'cue_switching': switching, 'split': split, 'condition': list(condition),
                        'analysis': 'secondary', 'cue_effect': cue_effect, 'winner_effect': value_effect,
                        'cue_to_value_share': ratio, 'decision': decision})
    return reports


def profile_rows(root, name, files, spec):
    receipt = safe_path(root, name)
    if files.get(name) != file_hash(receipt):
        raise Blocked('Profile score receipt is outside the freeze')
    record = read_json(receipt)
    metadata = record.get('model', {})
    if (record.get('status'), metadata.get('name'), metadata.get('revision'), metadata.get('tokenizer_revision')) != (
            'PASS', spec.name, spec.revision, spec.tokenizer_revision):
        raise Blocked('Profile score receipt uses the wrong checkpoint or tokenizer')
    families = {'dominance', 'independence_ratio', 'independence_consequence', 'transitivity', 'decoy'}
    for member, sha in record['results_sha256'].items():
        path = safe_path(root, receipt.parent.relative_to(root)/member)
        if file_hash(path) != sha:
            raise Blocked('Frozen profile scores changed')
        for item in read_parquet(path):
            prompt = item['prompt']
            if prompt['family'] not in families:
                continue
            if item['split'] != 'profile' or prompt['split'] != 'profile':
                raise Blocked('Supplemental analyses accept profile prompts only')
            if item.get('assistant_prefill') not in (None, 'Answer:'):
                raise Blocked('Unknown profile response protocol')
            yield item


def _project_role(live, row, site, rotation, fitted, role, listing_order):
    order = 1 if [name for name in listing_order if name in {'a', 'b'}].index(role) == 0 else -1
    mapped = {**row, 'sites': {**row['sites'], 'a': row['sites'][role]}}
    return decode(fitted[listing_role(order)], project(live, mapped, site, rotation))


def profile_analysis(saved, live, site, rotation, fitted, spec, gates, seed, *, held_out_ids=()):
    settings = gates['bootstrap']['gate_B'], seed
    primary = gates['primary_analysis']
    grouped = defaultdict(list)
    for item in saved:
        prompt = item['prompt']
        if (prompt['template'], prompt['frame']) != (primary['template'], primary['frame']):
            continue
        problem = prompt['problem_id']
        if problem in held_out_ids:
            raise Blocked('Profile prompt collides with the protected economic split')
        expected_order = 'forward' if primary['position'] == 'first_listed' else 'reverse'
        if prompt['family'] != 'decoy' and prompt['order'] != expected_order:
            continue
        grouped[prompt['family'], problem].append(item)
    if not grouped:
        raise Blocked('Frozen profile scores do not cover the primary presentation')
    by_family = defaultdict(list)
    for (family, problem), items in sorted(grouped.items()):
        rows = []
        for item in items:
            prompt = item['prompt']
            encoding = item['encoding']
            row = {**encoding, 'split': 'profile', 'problem_id': problem, 'model_revision': spec.revision}
            if set(prompt['label_roles']) == {'a', 'b'}:
                row['label_ids'] = [encoding['label_ids'][prompt['label_roles'].index(r)] for r in ('a', 'b')]
            elif family == 'decoy' and set(prompt['label_roles']) == {'a', 'b', 'c'}:
                # Projection capture uses binary apparatus authorization. Retain every
                # label for the probability analysis in the saved readout.
                row['label_ids'] = encoding['label_ids'][:2]
            else:
                raise Blocked('Unexpected profile label roles')
            realized = {**prompt, 'readout': item['readout'], 'encoded': row}
            if family == 'decoy':
                realized['decoded_a'] = _project_role(live, row, site, rotation, fitted, 'a', prompt['listing_order'])
            else:
                a, b = [_project_role(live, row, site, rotation, fitted, role, prompt['listing_order'])
                        for role in ('a', 'b')]
                a_choice = choice_indices.probabilities(realized)['a']
                realized['disagrees'] = (a-b)*(a_choice-.5) < 0
            rows.append(realized)
        rows.sort(key=lambda row: row['item_index'])
        if family == 'decoy':
            for presentation in sorted({item['order'] for item in rows}):
                menu = [item for item in rows if item['order'] == presentation]
                regularity = choice_indices.regularity(menu)
                control, *extras = menu
                for item, shifts in zip(extras, regularity['probability_increases'], strict=True):
                    order = item['listing_order']
                    encoded = item['encoded']
                    before = order.index('c') < order.index('a')
                    visible = max(positions(encoded, site.role)) >= min(encoded['sites']['c']['span'])
                    by_family[family].append({'cluster_id': problem, 'decoy_before': before, 'site_can_see_decoy': visible,
                                             'probability_change': shifts['a'],
                                             'decoded_change': item['decoded_a']-control['decoded_a'] if before else None})
            continue
        if family == 'dominance':
            if len(rows) != 1:
                raise Blocked('Dominance requires one menu per primary profile problem')
            violation = choice_indices.dominance(rows[0])['modal_violation']
        elif family.startswith('independence'):
            violation = not choice_indices.independence(rows)['consistent_weak_ranking']
        else:
            violation = not choice_indices.weak_transitivity(rows)['weak_stochastic_transitivity']
        by_family[family].append({'cluster_id': problem, 'disagrees': any(row['disagrees'] for row in rows),
                                  'violation': violation})
    expected = {'dominance', 'independence_ratio', 'independence_consequence', 'transitivity', 'decoy'}
    if not expected <= by_family.keys():
        raise Blocked('Frozen profile does not supply all bridges and decoy menus')
    counts = gates['stimuli']
    if (len(by_family['dominance']) != counts['dominance_pairs']
            or len(by_family['transitivity']) != counts['transitivity_triples']
            or len(by_family['independence_ratio']) + len(by_family['independence_consequence']) != counts['independence_quadruples']
            or len({row['cluster_id'] for row in by_family['decoy']}) != counts['decoy_triples']):
        raise Blocked('Frozen profile coverage differs from the prescribed bridge and decoy counts')
    bridges = {family: scores.bridge(by_family[family], settings) for family in sorted(expected-{'decoy'})}
    decoys = []
    for before in (True, False):
        data = [row for row in by_family['decoy'] if row['decoy_before'] == before]
        shifts = [row['probability_change'] for row in data]
        bounds = scores.ci(data, shifts, settings=settings, stratify=False)
        values = [row['decoded_change'] for row in data] if before else []
        decoys.append({'analysis': 'exploratory', 'decoy_before': before, 'mean_probability_change': float(np.mean(shifts)) if shifts else None,
                       'ci95': bounds, 'regularity_violation': bounds is not None and bounds[0] > 0,
                       'site_can_see_decoy': any(row['site_can_see_decoy'] for row in data),
                       'mean_decoded_change': float(np.mean(values)) if values else None,
                       'decoded_change_ci95': scores.ci(data, values, settings=settings, stratify=False) if values else None})
    return bridges, decoys


def dominance_search(live, tokenizer, spec, templates, gates, seed, excluded):
    """Search formal gain-domain dominance pairs, then measure selected fresh paraphrases."""
    limits = gates['bridge']
    primary = gates['primary_analysis']
    basis = templates[primary['template']]
    alternates = sorted(key for key in templates if key != basis.id)
    if not alternates:
        raise Blocked('Exploratory dominance search requires a frozen paraphrase template')
    paraphrase = templates[alternates[0]]
    candidates = list(product(range(1, 20), range(20, 81, 5), range(0, 16, 2), range(1, 11)))
    rng = Random(seed)
    rng.shuffle(candidates)
    measured, visited = [], set(excluded)

    def behavior(item, template, identifier, order):
        prompt = render(item, template, primary['frame'], order)
        row = tokenize(tokenizer, prompt, spec, assistant_prefill=None)
        row.update(split='exploratory-dominance', problem_id=identifier, model_revision=spec.revision)
        roles = prompt['label_roles']
        row['label_ids'] = [row['label_ids'][roles.index(role)] for role in ('a', 'b')]
        result = live.baseline(row)
        return float(result['gap'])

    for probability, high, low, delta in candidates:
        if low+delta >= high:
            continue
        params = dict(a_p=f'{probability}/20', b_p=f'{probability}/20', a_hi=high, b_hi=high, a_lo=low+delta, b_lo=low)
        (item,), _ = construct('dominance', params)
        fingerprint = digest(sorted(digest(option) for option in item['options']))
        if fingerprint in visited:
            continue
        visited.add(fingerprint)
        identifier = digest(['exploratory-dominance', fingerprint])
        a, b = (Lottery.from_dict(option) for option in item['options'])
        direction = -1 if fosd(a, b) else 1
        order = 'forward' if len(measured) % 2 == 0 else 'reverse'
        margin = direction*behavior(item, basis, identifier, order)
        measured.append((margin, identifier, item, direction, order))
        if len(measured) == limits['search_pool']:
            break
    if len(measured) < limits['keep']:
        raise Blocked('Exploratory dominance grid lacks the declared retest supply')
    selected = sorted(measured, key=lambda row: (-row[0], row[1]))[:limits['keep']]
    retest = [{'id': identifier, 'search_margin': margin,
               'paraphrase_margin': direction*behavior(item, paraphrase, identifier, order)}
              for margin, identifier, item, direction, order in selected]
    return {'analysis': 'exploratory', 'searched': len(measured), 'paraphrase': paraphrase.id, 'retest': retest,
            'retest_violations': sum(row['paraphrase_margin'] > 0 for row in retest)}
