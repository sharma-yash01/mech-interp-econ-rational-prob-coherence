"""Serial fixed-rank orchestration shared by the two admissions and fixture drivers."""

from collections import Counter
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, sync_directory, write_json
from econ_mechanistic.shared.interventions import Site, positions
from econ_mechanistic.stage2a.das import patched, train
from econ_mechanistic.stage2a.selection import select_target
from econ_mechanistic.stage2a.targets import permuted_labels, rivals, same_choice_mapping


def immutable_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise Blocked(f'Sealed Step 7 artifact changed: {path}')
    else:
        write_json(path, value)


def save_tensors(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    for stale in path.parent.glob(f'.partial-{path.name}-*'):
        stale.unlink()
    with NamedTemporaryFile(dir=path.parent, prefix=f'.partial-{path.name}-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def aligned(pair, site):
    sides = [positions(pair[k], site.role) for k in ('recipient', 'donor')]
    return bool(sides[0]) and len(sides[0]) == len(sides[1])


def site_pool(pairs, site):
    kept = [p for p in pairs if aligned(p, site)]
    counts = {'total': len(pairs), 'kept': len(kept),
              'kept_share': len(kept)/len(pairs) if pairs else 0.,
              'templates': dict(Counter(p['template'] for p in kept)),
              'label_balance': dict(Counter(str(p.get('target_menu', {}).get('a_label_sign')) for p in kept))}
    if not kept or (site.role != 'a_span' and len(kept) != len(pairs)):
        raise Blocked(f'Invalid training inventory at {site}')
    return kept, counts


def stable_seed(seed, *parts):
    return int(digest([seed, *parts])[:16], 16) % (2**63)


def _rotation(device, width, rank, seed):
    if rank == width:
        return lambda base, source: source
    generator = torch.Generator().manual_seed(seed)
    basis = torch.linalg.qr(torch.randn(width, rank, generator=generator)).Q.to(device)
    return lambda base, source: base + ((source-base) @ basis) @ basis.T


def measurements(kernel, pairs):
    return [(float(kernel.baseline(p['recipient'])['gap']), float(kernel.baseline(p['donor'])['gap']))
            for p in pairs]


def _score_rows(kernel, site, instrument, target, rows, baselines, whole, **execution):
    size = execution.get('microbatch_size', 1)
    for start in range(0, len(rows), size):
        stop = start+size
        batch = rows[start:stop]
        results = patched(kernel, site, batch, instrument=instrument, **execution)
        yield from _score_batch(target, batch, baselines[start:stop], whole[start:stop], results)


def _score_batch(target, rows, baselines, whole, results):
    for pair, (base, swapped), full, result in zip(rows, baselines, whole, results, strict=True):
        prediction = pair['targets'][target]
        patched, mass = float(result['gap']), float(result['valid_mass'])
        if not all(map(math.isfinite, (base, swapped, full, patched, mass))):
            raise Blocked('Nonfinite Step 7 validation readout')
        label = prediction['p_a'] > .5
        story = pair.get('story_consistent', {}).get(target, (base > 0) == (prediction['base_p_a'] > .5))
        yield {'id': pair['id'], 'cluster_id': pair['cluster_id'], 'b_type': pair['b_type'],
               'cell': pair['cell'], 'template': pair['template'], 'primary': pair['primary'],
               'story_consistent': story, 'raw_ia': int((patched > 0) == label),
               'no_patch_ia': int((base > 0) == label),
               'adjusted_ia': int((patched > 0) == label) - int((base > 0) == label),
               'predicted_change': prediction['predicted_change'], 'choice_logit_gap_change': patched-base,
               'logit_prediction_error': abs(patched-base-prediction['predicted_change']),
               'input_swap_change': swapped-base, 'full_state_change': full-base, 'valid_label_mass': mass}


def _scores(rows):
    return {key: float(np.mean([r[key] for r in rows])) if rows else None
            for key in ('raw_ia', 'no_patch_ia', 'adjusted_ia', 'logit_prediction_error')}


def _breakdown(rows):
    story = [r for r in rows if r['story_consistent']]
    return {'story_count': len(story), 'validation_count': len(rows),
            'by_cell_and_template': [
                {'cell': cell, 'template': template, 'n': len(items), **_scores(items)}
                for cell, template in sorted({(r['cell'], r['template']) for r in rows}, key=str)
                for items in [[r for r in story if (r['cell'], r['template']) == (cell, template)]]
            ]}


def _effect(rows, permuted, random, gates, seed, *, stratify):
    if not rows or not permuted or not random:
        raise Blocked('Validation effect requires paired rows and both DAS control families')
    direction = np.sign([r['predicted_change'] for r in rows])
    effect = direction * [r['choice_logit_gap_change'] for r in rows]
    interval_result = interval(effect, rows, repetitions=gates['bootstrap']['gate_B'],
                               level=.95, seed=seed, stratify=stratify)
    text = float(np.mean(direction * [r['input_swap_change'] for r in rows]))
    full = float(np.mean(direction * [r['full_state_change'] for r in rows]))
    mean = interval_result['mean']
    pct = gates['das']['permuted_percentile']
    valid_mass = min(float(np.mean([r['valid_label_mass'] for r in rows if r['template'] == template]))
                     for template in {r['template'] for r in rows})
    return {'choice_logit_gap_change': mean, 'cluster_bootstrap_95_ci': interval_result['ci'],
            'effect_orientation': 'target_predicted_change',
            'permuted_logit_effect_p95': float(np.percentile(permuted, pct)),
            'above_permuted_logit_effect_p95': mean > float(np.percentile(permuted, pct)),
            'matched_random_logit_effects': random, 'input_swap_effect': text, 'whole_state_effect': full,
            'input_swap_fraction': mean/text if text else None,
            'whole_state_fraction': mean/full if full else None,
            'exceeds_whole_state': abs(mean) > abs(full),
            'degradation': {'validation_valid_label_mass_min_template_mean': valid_mass,
                            'valid_label_mass_decision': 'PASS' if valid_mass >= gates['degradation']['valid_label_mass_min'] else 'FAIL',
                            'perplexity': 'pending_step10', 'arc_easy': 'pending_step10'}}


def _oriented_mean(rows):
    return float(np.mean([np.sign(r['predicted_change']) * r['choice_logit_gap_change'] for r in rows]))


class SerialFits:
    """Fit artifacts and per-optimizer-batch frontier that Chat 2 can dispatch unchanged."""

    def __init__(self, kernel, width, output, identity, settings, batch_seed, fits, gates, *,
                 execution=None, provenance=None, tokenizer_revision=None, queue=None):
        self.kernel, self.width, self.output = kernel, width, output
        self.identity, self.settings, self.batch_seed = identity, settings, batch_seed
        self.fits, self.gates = fits, gates
        self.execution = execution or {'method': 'serial', 'microbatch_size': 1, 'pad_token_id': None}
        self.provenance, self.tokenizer_revision, self.queue = provenance, tokenizer_revision, queue
        self.caches = {}
        self.cache_root = (output.parent if output.name == 'exploratory-boundless' else output)/'donors'

    def options(self, site, pairs):
        options = {key: self.execution[key] for key in ('microbatch_size', 'pad_token_id')}
        if self.execution['method'] in {'cached', 'cached_batched'}:
            from econ_mechanistic.stage2a.donor_cache import DonorCache

            donors = [p['donor'] for p in pairs]
            key = (site, digest(sorted({digest(row) for row in donors})))
            if key not in self.caches:
                self.caches[key] = DonorCache(
                    self.cache_root, self.kernel, site, donors, width=self.width,
                    tokenizer_revision=self.tokenizer_revision, provenance=self.provenance)
            options['donor_sources'] = self.caches[key]
        return options

    def evaluate(self, site, instrument, target, validation, baselines, whole):
        options = self.options(site, validation)
        if self.execution.get('serial_scoring'):
            options['microbatch_size'] = 1
        return list(_score_rows(self.kernel, site, instrument, target, validation, baselines, whole,
                                **options))

    def whole(self, site, validation):
        options = self.options(site, validation)
        if self.execution.get('serial_scoring'):
            options['microbatch_size'] = 1
        size = options['microbatch_size']
        return [float(result['gap']) for i in range(0, len(validation), size)
                for result in patched(self.kernel, site, validation[i:i+size], **options)]

    def fit_key(self, job):
        return digest([self.identity, job])

    def complete_path(self, job):
        key = self.fit_key(job)
        stem = f"{job['analysis']}-fit-{key}"
        return self.output/'fits'/f'{stem}.json'

    def fit(self, job, site, pairs, validation, baselines, whole):
        from econ_interp.shared.storage import single_writer

        with single_writer(self.complete_path(job).with_suffix('.lock')):
            return self._fit(job, site, pairs, validation, baselines, whole)

    def _fit(self, job, site, pairs, validation, baselines, whole):
        key = self.fit_key(job)
        complete = self.complete_path(job)
        checkpoint = complete.with_suffix('.checkpoint.pt')
        weights = complete.with_suffix('.pt')
        labels, mapping = ([p['targets'][job['target']]['p_a'] for p in pairs], None)
        if job['kind'] == 'permuted':
            labels, mapping = permuted_labels(pairs, job['target'], job['seed'], self.fits, self.gates)
        training = [{**p, 'target_p_a': label} for p, label in zip(pairs, labels, strict=True)]
        if complete.exists():
            value = read_json(complete)
            if (value.get('job'), value.get('fit_id'), value.get('run_sha256'), value.get('rotation_sha256'),
                    value.get('permutation')) != (job, key, self.identity, file_hash(weights), mapping):
                raise Blocked('Completed Step 7 fit differs from its receipt')
            score_path = complete.with_suffix('.scores.json')
            if file_hash(score_path) != value['scores_sha256']:
                raise Blocked('Completed Step 7 validation scores changed')
            return value, read_json(score_path)
        resume = torch.load(checkpoint, map_location='cpu', weights_only=True) if checkpoint.exists() else None
        if resume and resume['step7_fit_id'] != key:
            raise Blocked('Step 7 fit checkpoint identity changed')
        instrument, history = train(
            self.kernel, site, training, width=self.width, rank=job['rank'], seed=job['seed'],
            batch_seed=self.batch_seed, settings=self.settings, resume=resume, accepted=self.provenance is not None,
            **self.options(site, pairs),
            checkpoint=lambda state: save_tensors(checkpoint, {**state, 'step7_fit_id': key}),
        )
        instrument.eval()
        scores = self.evaluate(site, instrument, job['target'], validation, baselines, whole)
        save_tensors(weights, instrument.state_dict())
        score_path = complete.with_suffix('.scores.json')
        immutable_json(score_path, scores)
        value = {'job': job, 'run_sha256': self.identity, 'fit_id': key, 'rotation': str(weights.relative_to(self.output)),
                 'rotation_sha256': file_hash(weights), 'scores': str(score_path.relative_to(self.output)),
                 'scores_sha256': file_hash(score_path), 'losses': history['losses'],
                 'batch_seed': self.batch_seed, 'batch_order_sha256': digest(history['batch_orders']),
                 'training_ids_sha256': digest([p['id'] for p in pairs]), 'permutation': mapping,
                 'execution': self.execution, **_breakdown(scores)}
        if 'boundless' in self.settings:
            value['learned_dimensions'] = instrument.learned_dimensions()
        immutable_json(complete, value)
        checkpoint.unlink(missing_ok=True)
        return value, scores


def run_grid(runner, branch, sites, exploratory_sites, pools, validation, seeds, ranks, *,
             control_seeds, random_seeds, support_targets=True, exploratory=False, grid_only=False,
             followup_controls=(), time_first_fit=False, report_exploratory_chance=True):
    """Run a predeclared grid and conditional control stages in one serial process."""
    kernel, gates, output = runner.kernel, runner.gates, runner.output
    target_names = rivals(branch)
    analysis = 'exploratory' if exploratory else 'fixture' if kernel.fixture else 'primary'
    train_split, validation_split = ('fixture', 'fixture') if kernel.fixture else ('train', 'validation')
    for rows, split in [(validation, validation_split), *((p, train_split) for p in pools.values())]:
        if (not rows or len({r['id'] for r in rows}) != len(rows)
                or any(r[side]['split'] != split for r in rows for side in ('recipient', 'donor'))):
            raise Blocked(f'Step 7 requires unique {split} input pairs')
    if (len(seeds) != 3 or len(set(seeds)) != 3 or not control_seeds or len(set(control_seeds)) != len(control_seeds)
            or any(not random_seeds.get(rank) or len(set(random_seeds[rank])) != len(random_seeds[rank]) for rank in ranks)):
        raise Blocked('Step 7 requires three distinct finalist seeds and both complete control families')

    def job(target, site, rank, seed, kind, scope=analysis):
        return {'target': target, 'site': vars(site), 'rank': rank, 'seed': seed, 'kind': kind, 'analysis': scope}

    grid = [job(target, site, rank, seeds[0], 'grid') for target in target_names for site in sites for rank in ranks]
    extra = [job(target, site, rank, seeds[0], 'diagnostic', 'exploratory')
             for site in exploratory_sites for target in (*target_names, 'chance_of_winning')
             for rank in ((1,) if target == 'chance_of_winning' else ranks)] if support_targets else []
    chance_grid = [job('chance_of_winning', site, 1, seeds[0], 'diagnostic', 'exploratory')
                   for site in sites] if support_targets and report_exploratory_chance else []
    manifest = {'run_sha256': runner.identity, 'grid': grid, 'exploratory_grid': [*extra, *chance_grid],
                'batch_seed': runner.batch_seed,
                'train_inventories': [{'site': vars(site), 'ordered_pair_ids': [p['id'] for p in pair_pool]}
                                      for site, pair_pool in pools.items()],
                'validation_inventory': [{'id': p['id'], 'primary': p['primary']} for p in validation],
                'conditional': {'finalist_seeds': list(seeds[1:]), 'permuted_seeds': list(control_seeds),
                                'random_subspace_seeds': {str(rank): list(random_seeds[rank]) for rank in ranks},
                                'cue_targets': ['min_payoff', 'probability_of_minimum'] if support_targets else [],
                                'additional_followup_controls': list(followup_controls)}}
    immutable_json(output/f'{analysis}-fit-plan.json', manifest)
    print(f'Step 7 fit inventory: {len(grid)} grid + {len(extra) + len(chance_grid)} diagnostic fits. '
          f'Conditional controls recorded in {output/f"{analysis}-fit-plan.json"}', flush=True)

    # Live serial forwards, carrying scalar readouts only.
    base = measurements(kernel, validation)
    whole = {}
    for site in dict.fromkeys((*sites, *exploratory_sites)):
        if any(not aligned(p, site) for p in validation):
            raise Blocked(f'Unequal validation span at {site}')
        whole[site] = runner.whole(site, validation)

    def evaluate(spec, site):
        return runner.fit(spec, site, pools[site], validation, base, whole[site])

    if time_first_fit:
        from time import perf_counter

        if not exploratory or not grid_only or grid or len(exploratory_sites) != 1 or not extra:
            raise Blocked('Timing requires the approved single-site exploratory diagnostic grid')
        spec, site = extra[0], exploratory_sites[0]
        complete = runner.complete_path(spec)
        path = output/'exploratory-first-fit-timing.json'
        if path.is_file():
            measured = read_json(path)
            evaluate(spec, site)
            if (measured['run_sha256'], measured['fit_sha256']) != (runner.identity, file_hash(complete)):
                raise Blocked('First-fit timing belongs to another fit')
            return measured
        if complete.is_file() or complete.with_suffix('.checkpoint.pt').is_file():
            raise Blocked('A full first-fit timing requires a fresh first fit')
        start = perf_counter()
        completed, _ = evaluate(spec, site)
        measured = {'analysis': 'exploratory', 'decision': 'TIMED', 'status': 'FIT_TIMED', 'run_sha256': runner.identity,
                    'fit_sha256': file_hash(complete), 'fit_id': completed['fit_id'], 'job': spec,
                    'train_pairs': len(pools[site]), 'validation_pairs': len(validation),
                    'elapsed_seconds': perf_counter()-start}
        immutable_json(path, measured)
        print(f'Step 7 first fit timing {path}', flush=True)
        return measured

    def evaluate_stage(stage, jobs):
        if runner.queue is None:
            return [evaluate(spec, Site(**spec['site'])) for spec in jobs]
        return runner.queue.run(stage, jobs, runner, pools, validation, base, whole)

    def diagnostic_stage(stage, jobs):
        try:
            return evaluate_stage(stage, jobs)
        except Blocked as exc:
            immutable_json(output/f'exploratory-step07-{stage}-blocked.json', {
                'analysis': 'exploratory', 'run_sha256': runner.identity, 'status': 'BLOCKED',
                'reason': str(exc), 'fits': jobs,
            })
            return None

    def report_chance(reusable=None):
        if not chance_grid:
            return
        outcomes = []
        pending = [spec for spec, site in zip(chance_grid, sites, strict=True)
                   if not (reusable and reusable['job']['site'] == vars(site)
                           and same_choice_mapping([*pools[site], *validation], 'chance_of_winning', 'probability_of_minimum'))]
        measured = diagnostic_stage('chance', pending)
        if measured is None:
            return
        chance_results = iter(measured)
        for spec, site in zip(chance_grid, sites, strict=True):
            if (reusable and reusable['job']['site'] == vars(site)
                    and same_choice_mapping([*pools[site], *validation], 'chance_of_winning', 'probability_of_minimum')):
                outcomes.append({'job': spec, 'reuse': reusable['rotation'],
                                 'rotation_sha256': reusable['rotation_sha256'],
                                 'by_cell_and_template': reusable['by_cell_and_template']})
            else:
                outcomes.append(next(chance_results)[0])
        immutable_json(output/'exploratory-step07-chance.json',
                       {'analysis': 'exploratory', 'run_sha256': runner.identity, 'fits': outcomes})

    grid_results, axes = [], {}
    primary = [i for i, p in enumerate(validation) if p['primary']]
    masks = {t: [p.get('story_consistent', {}).get(t, (base[i][0] > 0) == (p['targets'][t]['base_p_a'] > .5))
                 for i, p in enumerate(validation) if p['primary']] for t in target_names}
    common = [i for i, flags in zip(primary, zip(*masks.values())) if all(flags)]
    grid_measurements = evaluate_stage('grid', grid)
    measured = diagnostic_stage('diagnostics', extra)
    result = {'analysis': analysis, 'run_sha256': runner.identity, 'grid': grid_results}
    if not sites and measured is None:
        return {**result, 'decision': 'BLOCKED_DIAGNOSTIC_FITS',
                'selection': {'winner': None, 'reason': 'A required diagnostic fit was blocked'}}
    diagnostics = [receipt for receipt, _ in (measured or [])]
    if diagnostics:
        immutable_json(output/'exploratory-step07-diagnostics.json', {
            'analysis': 'exploratory', 'run_sha256': runner.identity, 'fits': diagnostics})
    for spec, (receipt, rows) in zip(grid, grid_measurements, strict=True):
        site = next(s for s in sites if vars(s) == spec['site'])
        metrics = _scores([rows[i] for i in common])
        grid_results.append({**receipt, 'target': spec['target'], 'site': spec['site'], 'rank': spec['rank'], **metrics})
        axes[spec['target'], site, spec['rank']] = (receipt, rows)
    if not sites or grid_only:
        report_chance()
        return {**result, 'decision': 'COMPLETE', 'selection': {'winner': None, 'reason': 'diagnostic grid only'}}
    primary_rows = [dict(validation[i], split='validation') for i in primary]
    if len({validation[i]['cluster_id'] for i in common}) < 2:
        report_chance()
        return {**result, 'decision': 'UNRESOLVED', 'selection': {
            'winner': None, 'reason': 'Insufficient common story-consistent clusters', 'intersection_count': len(common),
            'story_counts': {t: sum(masks[t]) for t in masks}, 'validation_count': len(primary)}}
    finalists, chosen, best_axes = {}, {}, {}
    for target in target_names:
        def ordering(item):
            site, rank = item
            rows = axes[target, site, rank][1]
            return (-_scores([rows[i] for i in common])['adjusted_ia'], rank,
                    int(site.module.rsplit('.', 1)[-1]), site.role)
        site, rank = min(((site, rank) for site in sites for rank in ranks), key=ordering)
        best_axes[target] = (site, rank)
    finalist_jobs = [job(target, site, rank, seed, 'finalist')
                     for target, (site, rank) in best_axes.items() for seed in seeds[1:]]
    finalist_scores = iter(evaluate_stage('finalists', finalist_jobs))
    for target, (site, rank) in best_axes.items():
        finalist = [axes[target, site, rank], *(next(finalist_scores) for _ in seeds[1:])]
        finalists[target] = [[rows[i]['adjusted_ia'] for i in primary] for _, rows in finalist]
        chosen[target] = (site, rank, finalist)
    selected = select_target(primary_rows, finalists, masks, gates=gates, seed=runner.batch_seed)
    result['selection'] = selected
    if support_targets and runner.fits and branch == 'utility' and 1 in ranks:
        from econ_mechanistic.stage2a.step7_diagnostics import utility_shape

        utility_site = chosen['utility'][0]
        utility_shape(runner, axes['utility', utility_site, 1][0], validation)
    target = selected.get('winner')
    if target is None:
        report_chance()
        return {**result, 'decision': 'UNRESOLVED'}
    site, rank, finalist = chosen[target]

    def median_fit(items):
        values = [(_scores([rows[i] for i in common])['raw_ia'], rec['job']['seed'], index)
                  for index, (rec, rows) in enumerate(items)]
        median = sorted(v[0] for v in values)[1]
        return items[min(v for v in values if v[0] == median)[2]]

    winner, rows = median_fit(finalist)
    if support_targets and runner.fits:
        from econ_mechanistic.stage2a.step7_diagnostics import label_swap

        label_swap(runner, winner, validation, rows)
    permuted = evaluate_stage('permuted', [job(target, site, rank, seed, 'permuted') for seed in control_seeds])
    observed = _scores([rows[i] for i in common])['raw_ia']
    null = [_scores([control[i] for i in common])['raw_ia'] for _, control in permuted]
    threshold = float(np.percentile(null, gates['das']['permuted_percentile']))
    device = next(kernel.model.parameters()).device
    random, rank_one_changes = {}, []
    for k in ranks:
        random[k] = []
        for seed in random_seeds[k]:
            measures = runner.evaluate(site, _rotation(device, runner.width, k, seed), target,
                                       validation, base, whole[site])
            subset = [measures[i] for i in common]
            random[k].append({'seed': seed, **_scores(subset), 'logit_effect': _oriented_mean(subset)})
            if k == 1 and support_targets:
                rank_one_changes.append([p['choice_logit_gap_change'] for p in measures])
    effect = _effect([rows[i] for i in common], [_oriented_mean([p[i] for i in common]) for _, p in permuted],
                     [p['logit_effect'] for p in random[rank]], gates, runner.batch_seed, stratify=True)
    selected.update(site=vars(site), rank=rank, seed=winner['job']['seed'], validation_ia=observed,
                    permuted=null, permuted_p95=threshold, matched_random=[p['raw_ia'] for p in random[rank]],
                    rotation_sha256=winner['rotation_sha256'], validation_effect=effect)
    if observed <= threshold:
        report_chance()
        return {**result, 'decision': 'UNRESOLVED', 'permuted_decision': 'FAIL',
                'random': {str(k): v for k, v in random.items()}}

    replay = {'winner': winner, 'ranks': {str(k): winner if k == rank else axes[target, site, k][0] for k in ranks},
              'permuted': [rec for rec, _ in permuted], 'random': {str(k): v for k, v in random.items()},
              'cues': {}}
    if support_targets and not exploratory:
        max_fit = winner if target == 'max_payoff' and rank == 1 else axes['max_payoff', site, 1][0]
        max_nulls = [rec for rec, _ in permuted] if target == 'max_payoff' and rank == 1 else []
        if not max_nulls and 'max_payoff' in followup_controls:
            max_nulls = [rec for rec, _ in (diagnostic_stage('max-payoff-controls', [
                job('max_payoff', site, 1, seed, 'permuted') for seed in control_seeds]) or ())]
        replay['cues']['max_payoff'] = {'fit': max_fit, 'permuted': max_nulls}
        for cue in ('min_payoff', 'probability_of_minimum'):
            measured = evaluate_stage(cue, [job(cue, site, 1, seeds[0], 'cue'),
                                            *(job(cue, site, 1, seed, 'permuted') for seed in control_seeds)])
            (fitted_cue, cue_rows), *cue_null = measured
            cue_indices = [i for i in primary if cue_rows[i]['story_consistent']]
            cue_story = [cue_rows[i] for i in cue_indices]
            cue_effect = {'status': 'UNRESOLVED', 'reason': 'Insufficient story-consistent clusters'}
            if len({r['cluster_id'] for r in cue_story}) >= 2:
                direction = np.sign([r['predicted_change'] for r in cue_story])
                null = [_oriented_mean([control[i] for i in cue_indices]) for _, control in cue_null]
                random_null = [float(np.mean(direction * [changes[i] for i in cue_indices]))
                               for changes in rank_one_changes]
                cue_effect = _effect(cue_story, null, random_null, gates, runner.batch_seed, stratify=True)
            replay['cues'][cue] = {
                'fit': fitted_cue, 'permuted': [receipt for receipt, _ in cue_null],
                'validation_effect': cue_effect,
            }
        minimum = replay['cues']['probability_of_minimum']
        if same_choice_mapping([*pools[site], *validation], 'chance_of_winning', 'probability_of_minimum'):
            replay['chance'] = {**minimum, 'mapping': 'equivalent_probability_of_minimum'}
        elif 'chance_of_winning' in followup_controls:
            measured = diagnostic_stage('chance-followup', [
                job('chance_of_winning', site, 1, seeds[0], 'diagnostic', 'exploratory'),
                *(job('chance_of_winning', site, 1, seed, 'permuted', 'exploratory') for seed in control_seeds)])
            if measured:
                fit, *nulls = measured
                replay['chance'] = {'fit': fit[0], 'permuted': [rec for rec, _ in nulls], 'mapping': 'chance_of_winning'}
    report_chance(replay['cues'].get('probability_of_minimum', {}).get('fit'))

    return {**result, 'decision': 'PASS', 'permuted_decision': 'PASS', 'replay': replay}
