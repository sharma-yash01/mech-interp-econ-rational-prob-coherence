"""Stage 2a orchestration and publication over the frozen confirmation ledger."""
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, git_revision, read_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.job3_inputs import CUES, degradation_bindings
from econ_mechanistic.stage2a import followup, supplemental
from econ_mechanistic.stage2a.degradation import Degradation, combine, judge, load_assets
from econ_mechanistic.stage2a.followup_plan import primary_condition
from econ_mechanistic.stage2a.readouts import load_records
from econ_mechanistic.stage2a.replay import control_bundle, load_rotation
from econ_mechanistic.stage2a.scoring import recovery
from econ_mechanistic.stage2a.secondary_confirmation import damage_units, with_damage
from econ_mechanistic.stage2a.secondary_plan import is_secondary
from econ_mechanistic.stage2a.step7 import _rotation, immutable_json


def methods(policy):
    expected = {
        'position_baseline': 'mean_train_logit_gap_by_option_a_listing_position',
        'value_readout': 'grouped_train_ridge_on_mean_rotated_role_coordinates',
        'ridge_selection': 'minimum_grouped_train_mse_using_probe_alpha_grid_and_inner_folds',
        'cell1_slope': 'through_origin_on_D33_oriented_gaps',
        'max_payoff_pairs': 'largest_maximum_only_change_per_direction_within_existing_gain_and_token_limits',
        'frame_agreement': 'mean_within_problem_over_frozen_presentations_then_mean_over_problems',
        'necessity_donors': 'seeded_other_problem_with_same_condition_and_site_token_count',
        'bridge_disagreement_for_linked_menus': 'any_member_disagrees',
        'bridge_undefined_odds_ratio': 'report_unresolved_without_pseudocounts',
    }
    if policy['analysis'].get('stage2a') != expected:
        raise Blocked('Stage 2a requires the frozen implementation method declarations')


def validate_procedure(root, procedure, winner, files, winner_sha, gates):
    from econ_mechanistic.shared.study_job3 import user_rule

    method = procedure['stage2a']
    required = {'heuristics', 'profile_scores', 'degradation', 'readouts'}
    if not required <= method.keys() <= required | {'whole_line_degradation_authority'} or not procedure.get('readiness'):
        raise Blocked('Stage 2a procedure needs frozen cue, profile, degradation and train readout bindings')
    for name in (method['heuristics'], method['profile_scores'], method['degradation']):
        if files.get(name) != file_hash(safe_path(root, name)):
            raise Blocked('Stage 2a input is outside the cohort freeze')
    design_sha = files[procedure['design']]
    heuristic = read_json(root/method['heuristics'])
    if (heuristic.get('model'), heuristic.get('design_sha256')) != (winner['model'], design_sha):
        raise Blocked('Cue menus do not bind the model and confirmation design')
    acceptance = heuristic.get('degradation_acceptance', {})
    if acceptance.get('manifest_sha256') != files[method['degradation']]:
        raise Blocked('Degradation inputs lack Chat 3 tokenizer acceptance')
    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    methods(policy)
    for name in degradation_bindings(root, method['degradation'], policy['analysis']['degradation']):
        if files.get(name) != file_hash(safe_path(root, name)):
            raise Blocked('Degradation dataset pin changed after the freeze')
    chosen = winner['replay']['winner']
    load_records(root, method['readouts'], winner['model'], winner_sha, chosen['rotation_sha256'])
    for cue in CUES:
        control_bundle(winner, gates, cue)
    if chosen['job']['site']['role'] == 'a_span':
        path, rule = user_rule(root, method.get('whole_line_degradation_authority'), 'job3_whole_line_degradation')
        if (rule.get('models', {}).get(winner['model']) != 'declared_ood_positions'
                or files.get(str(path.relative_to(root))) != file_hash(path)):
            raise Blocked('Whole-line degradation needs frozen placement authority')
    if chosen['job']['rank'] == 1 and chosen['job']['target'] == 'utility':
        ref = procedure.get('rank1_polarity', {})
        path = safe_path(root, ref.get('path', ''))
        record = read_json(path)
        if (file_hash(path) != ref.get('sha256') or record.get('split') != 'train'
                or record.get('rotation_sha256') != chosen['rotation_sha256'] or record.get('polarity') not in {-1, 1}):
            raise Blocked('Rank-1 utility polarity must be bound before compiling Stage 2a')


def reference(root, path):
    return {'path': str(path.relative_to(root)), 'sha256': file_hash(path)}


def evidence_for(root, ref):
    path = safe_path(root, ref['path'])
    if ref['sha256'] != file_hash(path):
        raise Blocked('Stage 2a evidence changed: '+ref['path'])
    return read_json(path)


def _gate(root, output, model, rehearsal, evidence, gate_id, *, step, decision, branch,
          statistic=None, ci95=None, threshold=None, permuted_p95=None):
    prefix = 'exploratory-' if rehearsal else ''
    gate_dir = output/'reports/gates' if rehearsal else root/'reports/gates'
    path = gate_dir/f'{prefix}{model}.{gate_id}.json'
    timestamp = read_json(path)['timestamp'] if path.exists() else datetime.now(timezone.utc).isoformat()
    report = GateReport(gate_id=gate_id, step=step, model=model, analysis='exploratory' if rehearsal else 'primary',
                        inputs_sha256=file_hash(evidence), statistic=statistic, ci95=ci95,
                        threshold=threshold or {}, permuted_p95=permuted_p95, decision=decision,
                        branch_taken=branch, timestamp=timestamp, git_commit=git_revision(root))
    immutable_json(path, report.model_dump(mode='json'))
    return reference(root, path)


def _with_degradation(decision, value):
    if value.get('decision') == 'FAIL':
        return 'FAIL'
    if decision == 'PASS' and value.get('decision') != 'PASS':
        return 'UNRESOLVED'
    return decision


def _aggregate(decisions):
    items = set(decisions)
    if 'FAIL' in items:
        return 'FAIL'
    if items == {'PASS'}:
        return 'PASS'
    return 'BETWEEN' if items == {'BETWEEN'} else 'UNRESOLVED'


def _reports(root, output, spec, manifest, evidence, steps9, steps10, cue_results, checks, gates):
    rehearsal = manifest['split'] == 'validation'

    def gate(name, step, decision, branch, **values):
        return name, _gate(root, output, spec.name, rehearsal, evidence, name, step=step,
                           decision=decision, branch=branch, **values)

    results = {}
    cell_group, = (item for item in steps9 if item['analysis'] == 'primary' and item['measurement'] == 'cells')
    for cell, report in cell_group['cells'].items():
        causal = report['causal']
        key = f'cell{cell}'
        label = 'family_contradicted' if report.get('contradicts_family') else 'cell_check'
        limits = gates['cells']['cell2'] if cell == '3' and manifest.get('ev_cell3') else gates['cells'][key]
        name, ref = gate(f'C5.{key}', 9, _with_degradation(report['decision'], causal.get('degradation', {})),
                         label, statistic=report['mean'] if report.get('zero_centered') else
                         causal.get('choice_logit_gap_change'),
                         ci95=None if report.get('zero_centered') else causal.get('cluster_bootstrap_95_ci'),
                         threshold=limits,
                         permuted_p95=causal.get('permuted_DAS_p95'))
        results[name] = ref
    ratio = cell_group['ratio']
    ratio_check = cell_group['cells']['1']['causal'].get('degradation', {})
    ratio_decision = _with_degradation('UNRESOLVED' if ratio['classification'] == 'unresolved' else 'PASS', ratio_check)
    name, ref = gate('C5.ratio', 9, ratio_decision,
                     ratio['classification'], statistic=ratio['estimate'], ci95=ratio['ci95'],
                     threshold=gates['cells']['ratio'])
    results[name] = ref
    frames = [item for item in steps9 if item['analysis'] == 'primary' and item['measurement'] == 'cross_frame']
    frame_decisions = []
    for item in frames:
        decision = _with_degradation(item['decision'], item.get('causal', {}).get('degradation', {}))
        frame_decisions.append(decision)
        name, ref = gate('C5.cross_frame.'+item['condition']['donor_frame'], 9, decision, item['branch'],
                         statistic=item.get('estimate'), ci95=item.get('ci95'), threshold=gates['cross_frame'])
        results[name] = ref
    name, ref = gate('C5.cross_frame', 9, _aggregate(frame_decisions),
                     'paired_frames' if frames else 'whole_line_alignment_unset', threshold=gates['cross_frame'])
    results[name] = ref
    primary_cues = [item for item in cue_results if not item['cue_switching'] and
                    primary_condition(dict(zip(('template', 'frame', 'a_first_sign'), item['condition'], strict=True)), gates)]
    name, ref = gate('C5.cue_specificity', 9, _aggregate(item['decision'] for item in primary_cues),
                     'separate_operating_cues', threshold=gates['cue_tests'])
    results[name] = ref
    decisions = [read_json(root/ref['path'])['decision'] for key, ref in results.items()
                 if key in {'C5.cell1', 'C5.cell2', 'C5.cell3', 'C5.cell4'}]
    name, ref = gate('C5', 9, _aggregate(decisions), 'primary_cells', threshold=gates['cells'])
    results[name] = ref
    necessity, = (item for item in steps10 if item['analysis'] == 'primary' and item['measurement'] == 'necessity')
    causal = necessity['causal']
    name, ref = gate('necessity', 10, _with_degradation(necessity['decision'], causal.get('degradation', {})),
                     'same_split_resampling', statistic=necessity['removed_share'], ci95=necessity['ci95'],
                     threshold=gates['necessity'], permuted_p95=causal.get('permuted_DAS_p95'))
    results[name] = ref
    primary_checks = [item['result']['decision'] for item in checks.values()
                      if item['unit']['analysis'] == 'primary']
    name, ref = gate('degradation', 10, _aggregate(primary_checks),
                     'intervention_specific', threshold=gates['degradation'])
    results[name] = ref
    return results


def _step8_results(output, manifest, runner, gates, seed, check, site, target, last_layer):
    prefix = 'exploratory-' if manifest['split'] == 'validation' else ''
    from econ_mechanistic.stage2a.step8 import Confirmation

    raw = read_json(output/f'{prefix}step08.evidence.json')
    if raw['manifest'] != manifest or not raw['results'][0].get('ranks_read'):
        raise Blocked('Stage 2a follow-ups require the matching primary Step 8 floor to pass')
    updated = deepcopy(raw['results'])
    decoder = Confirmation(runner, None, manifest['units'], load_pairs=None, instrument=None,
                           audit_projection=None, target=target, site=site, last_layer=last_layer,
                           gates=gates, seed=seed, degradation={'decision': 'UNRESOLVED', 'reason': 'pending_step10'},
                           ev_cell3=bool(manifest.get('ev_cell3')))
    skipped = {}
    for result in updated:
        units = [u for u in manifest['units'] if u['step'] == 8 and u['condition'] == result['condition']]
        floor, *tail = units
        records = runner.committed(floor)
        actual = recovery(records, repetitions=gates['bootstrap']['gate_B'], seed=seed)
        passed = actual['estimate'] is not None and actual['estimate'] >= gates['bottleneck']['full_site_floor']['pass_min']
        if passed != result['ranks_read'] or actual['estimate'] != result['floor']['estimate']:
            raise Blocked('Step 8 floor report differs from its committed unit')
        if not passed:
            skipped.update({digest(unit): 'full_site_floor_did_not_pass' for unit in tail})
            continue
        if check is None:
            continue
        measurements = {(unit['measurement'], unit['control']): runner.committed(unit) for unit in tail}
        expected = decoder._report(records, measurements)
        if any(result.get(key) != value for key, value in expected.items()):
            raise Blocked('Step 8 reports differ from the verified measurement receipts')
        floor_check = check(floor, records)
        verified = [floor_check]
        if result.get('floor_causal'):
            result['floor_causal']['degradation'] = floor_check
        for unit in tail:
            control = unit['control']
            measurement = unit['measurement']
            if not (control.startswith('rank:') or control == 'winner' and measurement.startswith('reverse_')):
                continue
            observed = measurements[measurement, control]
            current = check(unit, observed)
            verified.append(current)
            if measurement.startswith('reverse_') and result['reverse'][measurement].get('causal'):
                result['reverse'][measurement]['causal']['degradation'] = current
            if control.startswith('rank:'):
                result['rank_ia'][control.split(':')[1]]['degradation'] = current
                if unit['instrument_sha256'] == next(u['instrument_sha256'] for u in tail
                                                      if u['measurement'] == 'reverse_span' and u['control'] == 'winner'):
                    if result.get('causal'):
                        result['causal']['degradation'] = current
                    for cell in result['input_swap_reference'].values():
                        if cell.get('causal'):
                            cell['causal']['degradation'] = current
                    if result.get('ev_cell3_equivalence', {}).get('causal'):
                        result['ev_cell3_equivalence']['causal']['degradation'] = current
        result['degradation'] = {'decision': _aggregate(item['decision'] for item in verified)}
    return updated, skipped


def _supplements(root, output, prefix, procedure, spec, runtime, winner, templates, fits, gates,
                 assignments, clusters, frozen, sub, load_fit, check, payloads):
    from econ_mechanistic.shared.encoding import encode_pair
    from econ_mechanistic.shared.interventions import LiveInterventions, Site

    live, tokenizer = runtime()
    def allow(row):
        if row['split'] == 'test' or assignments.get(row['problem_id']) == 'test':
            raise Blocked('Supplemental Stage 2a analyses refuse the protected split')
        if row['split'] in {'train', 'validation', 'pilot'} and assignments.get(row['problem_id']) != row['split']:
            raise Blocked('Cue measurement disagrees with its assigned split')
        if row['split'] not in {'train', 'validation', 'pilot', 'profile', 'exploratory-dominance'}:
            raise Blocked('Unexpected split for supplemental Stage 2a analysis')

    live = LiveInterventions(live.model, spec.revision, authorize=allow)
    heuristic = read_json(safe_path(root, procedure['stage2a']['heuristics']))
    prompts = {}
    for directory in (sub['stimuli'], sub['swapped_stimuli']):
        source = read_json(safe_path(root, f'{directory}/design_manifest.json'))
        if frozen['files'].get(f'{directory}/design_manifest.json') != file_hash(root/directory/'design_manifest.json'):
            raise Blocked('Cue prompt manifest does not match the freeze')
        for name in source['prompt_files']:
            if file_hash(safe_path(root, f'{directory}/{name}')) != source['files'][name]:
                raise Blocked('Cue stimulus file hash changed')
            for prompt in read_json(root/directory/name):
                if assignments.get(prompt['problem_id']) in {'pilot', 'train', 'validation'}:
                    prompts[prompt['id']] = prompt

    from econ_mechanistic.stage2a.targets import attach

    def encode(row):
        recipient = row['recipient']
        formal = {**row, 'cell': 'cue_tests', 'donor_problem_id': recipient['problem_id']}
        encoded = encode_pair(formal, prompts, templates, tokenizer, spec, revision=spec.revision,
                              assignments=assignments, clusters=clusters, allowed_splits={'pilot', 'train', 'validation'})
        return attach(encoded, formal, fits, gates)

    chosen = winner['replay']['winner']
    site = Site(**chosen['job']['site'])
    rotation = load_fit(chosen)
    seed = sub['seed']
    settings = gates['bootstrap']['gate_B'], seed
    estimate = spec.d_model*spec.n_layers*4
    print(f'Stage 2a supplemental projection capture estimate per active example: {estimate} bytes', flush=True)
    immutable_json(output/f'{prefix}supplemental-capture-estimate.json', {'bytes_per_example': estimate})

    def cue_degradation(ref, rows):
        return check({'measurement': 'cue_tests', 'control': 'winner', 'analysis': 'secondary',
                      'instrument_sha256': ref['rotation_sha256'],
                      'condition': {'cue_target': ref['job']['target']}}, rows)

    cue_results = supplemental.cue_tests(heuristic['rows'], encode=encode, live=live, site=site, winner=winner,
                                         gates=gates, settings=settings, load_instrument=load_fit,
                                         degradation=cue_degradation)
    profile = list(supplemental.profile_rows(root, procedure['stage2a']['profile_scores'], frozen['files'], spec))
    held_out_ids = {problem for problem, split in assignments.items() if split == 'test'}
    bridges, decoys = supplemental.profile_analysis(profile, live, site, rotation, payloads, spec, gates,
                                                      seed, held_out_ids=held_out_ids)
    decoy_path = output/'exploratory-step09-decoys.json'
    immutable_json(decoy_path, {'analysis': 'exploratory', 'rows': decoys})
    search = None
    if bridges['dominance']['violations'] < gates['bridge']['min_violations_before_search']:
        formal = read_json(root/procedure['design'])
        excluded = {sha for index in formal['splits'].values() for record in index.values()
                    for sha in record['menu_sha256']}
        excluded.update(digest(sorted(digest(item) for item in row['prompt']['formal']['options']))
                        for row in profile if row['prompt']['family'] == 'dominance')
        result = supplemental.dominance_search(live, tokenizer, spec, templates, gates, seed, excluded)
        path = output/'exploratory-dominance-search.json'
        immutable_json(path, result)
        search = reference(root, path)
    return cue_results, bridges, reference(root, decoy_path), search


def run_followup(root, output, manifest, procedure, step, *, runner, kernel, load_pairs, instrument, apparatus,
                 templates, winner, spec, sub, site, fits, gates, assignments, clusters, behavioral_target,
                 secondary=None, shards=None):
    rehearsal = manifest['split'] == 'validation'
    prefix = 'exploratory-' if rehearsal else ''
    seed = sub['seed']
    settings = procedure['stage2a']
    chosen = winner['replay']['winner']
    payloads = load_records(root, settings['readouts'], spec.name, manifest['winner_sha256'], chosen['rotation_sha256'])
    executor = followup.Followup(runner, kernel, site, load_pairs, instrument, fits, payloads['position_baseline'],
                                 chosen['job']['target'], behavioral_target, gates, seed)
    step8_options = (site, chosen['job']['target'], spec.n_layers-1)
    _step8_results(output, manifest, runner, gates, seed, None, *step8_options)
    units9 = [unit for unit in manifest['units'] if unit['step'] == 9]
    path9 = output/f'{prefix}step09.evidence.json'
    if step == 9:
        if shards and shards.split(lambda: executor.behavior(units9), partial(executor.prepare, units9)):
            return {'worker': shards.shard[0]}
        measured, skipped, behavior = executor.execute(units9)
        immutable_json(path9, {'manifest': manifest, 'measured': sorted(measured), 'skipped': skipped,
                              'behavior': behavior})
        return {'evidence': reference(root, path9), 'measured': len(measured), 'skipped': len(skipped)}

    raw9 = read_json(path9)
    if raw9['manifest'] != manifest:
        raise Blocked('Step 10 requires the matching Step 9 evidence')
    measured9 = {digest(u): runner.committed(u) for u in units9 if u['measurement'] != 'cross_frame_behavior'
                 and digest(u) in raw9['measured']}
    behavior = {}
    for u in units9:
        if u['measurement'] == 'cross_frame_behavior':
            behavior[digest(u['condition'])] = followup.frame_agreement(
                runner.committed(u), gates['cross_frame']['behavioral_agreement_min'])
    expected_skips = {digest(u): 'behavioral_agreement_failed' for u in units9 if u['measurement'] == 'cross_frame'
                      and not behavior[digest(u['condition'])]['pass']}
    expected = {digest(u) for u in units9 if u['measurement'] != 'cross_frame_behavior'} - expected_skips.keys()
    if raw9['behavior'] != behavior or raw9['skipped'] != expected_skips or set(raw9['measured']) != expected:
        raise Blocked('Step 9 follow-up dispositions do not match committed evidence')

    units10 = [unit for unit in manifest['units'] if unit['step'] == 10]
    frozen = read_json(root/'prereg/frozen.json')
    damage = DamageCheck(root, output, manifest, procedure, spec, gates, seed, apparatus, instrument, site)
    checked = [u for u in manifest['units'] if not is_secondary(u) and (
        u['measurement'] == 'floor' or u['measurement'] == 'rank' and u['control'].startswith('rank:')
        or u['control'] == 'winner' and u['measurement'] not in {'rank_identity', 'content_audit'})]
    if secondary is not None:
        checked += damage_units(manifest['units'], secondary.entries)

    def prepare(**share):
        executor.prepare(units10, **share)
        damage.prepare(checked, **share)

    if shards and shards.split(damage.open, prepare):
        return {'worker': shards.shard[0]}
    measured10, _, _ = executor.execute(units10)
    checks, check = damage.checks, damage.check
    secondary_results = None
    if secondary is not None:
        secondary_results = _secondary_evidence(output, prefix, manifest, secondary)

    finalized8, skipped8 = _step8_results(output, manifest, runner, gates, seed, check, *step8_options)
    status = runner.completeness()
    skipped = {**skipped8, **expected_skips, **(secondary_results['skipped'] if secondary_results else {})}
    if status['ambiguous'] or set(status['unexecuted']) != set(skipped):
        raise Blocked('Stage 2a ledger includes unaccounted or ambiguous measurement units')
    steps9 = followup.summarize(units9, measured9, behavior, check, gates, seed,
                               ev_cell3=bool(manifest.get('ev_cell3')))
    steps10 = followup.summarize(units10, measured10, {}, check, gates, seed)

    def load_fit(ref):
        if isinstance(ref, tuple):
            return _rotation(sub['device'], spec.d_model, *ref)
        sha = ref['rotation_sha256']
        return load_rotation(root, spec, sub['device'], sha, ref)

    cue, bridge, decoys, search = _supplements(root, output, prefix, procedure, spec, apparatus, winner,
                                               templates, fits, gates, assignments, clusters, frozen, sub,
                                               load_fit, check, payloads)
    fixed_chance = [item for item in steps9 if item['measurement'] == 'fixed_chance']
    chance_path = output/'exploratory-step09-fixed-chance.json'
    if fixed_chance:
        immutable_json(chance_path, {'analysis': 'exploratory', 'rows': fixed_chance})
    path8 = output/f'{prefix}step08.finalized.json'
    immutable_json(path8, {'manifest': manifest, 'results': finalized8, 'causal_headline': winner['causal_headline'],
                          'raw': reference(root, output/f'{prefix}step08.evidence.json')})
    path10 = output/f'{prefix}step10.evidence.json'
    evidence = {'manifest': manifest, 'analysis': 'exploratory' if rehearsal else 'primary',
                'causal_headline': winner['causal_headline'],
                'step08': reference(root, path8), 'step09': reference(root, path9),
                'step09_results': [item for item in steps9 if item['analysis'] != 'exploratory'],
                'step10_results': steps10, 'cue_tests': cue, 'bridges': bridge, 'decoys': decoys,
                'fixed_chance': reference(root, chance_path) if fixed_chance else None, 'dominance_search': search,
                'degradation': {key: item for key, item in checks.items() if item['unit']['analysis'] != 'exploratory'},
                'ledger': {**status, 'skipped': skipped}}
    immutable_json(path10, evidence)
    from econ_mechanistic.shared.study_confirmation import _publish
    c4 = _publish(root, output, spec.name, manifest, finalized8, gates, rehearsal, winner['causal_headline'],
                  final_evidence=path8)
    reports = {read_json(root/name)['gate_id']: reference(root, root/name) for name in c4['reports']}
    reports.update(_reports(root, output, spec, manifest, path10, steps9, steps10, cue, checks, gates))
    if not rehearsal:
        for gate in ('C1.winner', 'C1.permuted'):
            path = root/f'reports/gates/{spec.name}.{gate}.json'
            report = GateReport.model_validate(read_json(path))
            if (report.model, report.gate_id, report.analysis, report.decision) != (spec.name, gate, 'primary', 'PASS'):
                raise Blocked('Stage 2a completion requires both frozen C1 reports')
            reports[gate] = reference(root, path)
    completion = output/f'{prefix}stage2a-completion.json'
    immutable_json(completion, {'schema_version': 1, 'status': 'COMPLETE', 'model': spec.name,
                                'analysis': 'exploratory' if rehearsal else 'primary',
                                'causal_headline': winner['causal_headline'],
                                'manifest': manifest, 'measured': status['complete'], 'skipped': skipped,
                                'omissions': manifest['omissions'], 'reports': reports,
                                'evidence': reference(root, path10)})
    final = {'evidence': reference(root, path10), 'completion': reference(root, completion)}
    if secondary_results is not None:
        final['secondary'] = _finish_secondary(root, output, prefix, manifest, secondary, secondary_results, damage, status)
    return final


class DamageCheck:
    """Run the pinned corpora once per instrument. Whole-line sites also get the equal-length span placement."""

    def __init__(self, root, output, manifest, procedure, spec, gates, seed, apparatus, instrument, site):
        self.root, self.output, self.manifest, self.procedure = root, output, manifest, procedure
        self.spec, self.gates, self.seed = spec, gates, seed
        self.apparatus, self.instrument, self.site = apparatus, instrument, site
        self.checks, self.bench = {}, None
        design = read_json(safe_path(root, procedure['design'])) if procedure.get('design') else {}
        self.span = design.get('damage_span_tokens')

    def open(self):
        if self.bench is None:
            frozen = read_json(self.root/'prereg/frozen.json')
            method = parse_data((self.root/'config/scientific-spec.yaml').read_bytes())['analysis']['degradation']
            settings = self.procedure.get('stage2a') or self.procedure['secondary']
            live, tokenizer = self.apparatus()
            assets = load_assets(self.root, settings['degradation'], method, tokenizer, self.spec, frozen['files'])
            prefix = 'exploratory-' if self.manifest['split'] == 'validation' else ''
            self.bench = Degradation(live.model, assets, method, self.gates['degradation'], self.seed,
                                     self.output/f'{prefix}degradation',
                                     {'model': self.spec.name, 'revision': self.spec.revision,
                                      'tokenizer': self.spec.tokenizer_revision,
                                      'procedure_sha256': self.manifest['procedure_sha256'],
                                      'split': self.manifest['split']})
        self.bench.corpus_check('clean', (), None)
        if self.span is not None:
            self.bench.corpus_check('clean', (), None, span=self.span)
        return self.bench

    def _site(self, unit):
        from econ_mechanistic.shared.interventions import Site

        return Site(**unit['site']) if 'site' in unit else self.site

    def _layers(self, unit):
        site = self._site(unit)
        if unit['measurement'] != 'reverse_span':
            return [site.module]
        layer_path, start = site.module.rsplit('.', 1)
        return [f'{layer_path}.{i}' for i in range(int(start), self.spec.n_layers)]

    def _corpus(self, unit, span):
        module = None if unit['measurement'] == 'floor' else self.instrument(unit)
        return self.open().corpus_check(unit['instrument_sha256'], self._layers(unit), module,
                                        **({'span': span} if span is not None else {}))

    def _spans(self, unit):
        return (None, self.span) if self._site(unit).role == 'a_span' and self.span is not None else (None,)

    def prepare(self, units, *, index=0, count=1):
        unique = {(unit['instrument_sha256'], *self._layers(unit), span): (unit, span)
                  for unit in units for span in self._spans(unit)}
        for unit, span in list(unique.values())[index::count]:
            self._corpus(unit, span)

    def check(self, unit, observed):
        kind, limits = unit['measurement'], self.gates['degradation']
        masses = [row['valid_label_mass'] for row in observed]
        if kind == 'cross_frame':
            masses.extend(row['within_valid_label_mass'] for row in observed)
        altered = self._corpus(unit, None)
        result = judge(self.bench.corpus_check('clean', (), None), altered, masses, limits)
        if self._site(unit).role == 'a_span':
            added = {'decision': 'UNRESOLVED', 'reason': 'missing_frozen_span_length'}
            if self.span is not None:
                try:
                    added = judge(self.bench.corpus_check('clean', (), None, span=self.span),
                                  self._corpus(unit, self.span), masses, limits)
                except Blocked as exc:
                    added = {'decision': 'UNRESOLVED', 'reason': str(exc)}
            result = combine(result, added)
        self.checks[digest([unit, [row['pair_id'] for row in observed] if kind == 'cue_tests' else None])] = {
            'unit': unit, 'result': result}
        return result


def _secondary_evidence(output, prefix, manifest, secondary):
    saved = read_json(output/f'{prefix}step08.secondary.json')
    if saved['manifest_sha256'] != digest(manifest) or saved['results'] != secondary.execute():
        raise Blocked('Secondary Step 8 report differs from its committed measurements')
    return saved['results']


def _finish_secondary(root, output, prefix, manifest, secondary, results, damage, ledger):
    """Attach the damage checks and close the secondary part. It writes no main gate report."""
    checks = []
    for unit in damage_units(manifest['units'], secondary.entries):
        if digest(unit) in results['skipped']:
            continue
        checks.append({'entry': unit['control'].split(':')[0], 'condition': unit['condition'],
                       'result': damage.check(unit, secondary.runner.committed(unit))})
    path = output/f'{prefix}secondary-completion.json'
    immutable_json(path, {
        'schema_version': 1, 'status': 'COMPLETE', 'model': manifest['model'],
        'analysis': 'exploratory' if prefix else 'secondary', 'main_winner': not manifest.get('secondary_only', False),
        'manifest_sha256': digest(manifest), 'secondary_selection_sha256': manifest['secondary_sha256'],
        'results': with_damage(results, checks), 'span_drops': manifest.get('span_drops', {}),
        'empty_pools': manifest['secondary_empty_pools'],
        'measured': len(ledger['complete']), 'limits': ['no_necessity_claim', 'cannot_change_or_rescue_the_main_result']})
    return reference(root, path)


def run_secondary_damage(root, output, manifest, procedure, *, secondary, instrument, apparatus, spec, sub, gates, shards):
    """Step 10 for a model without a main winner."""
    prefix = 'exploratory-' if manifest['split'] == 'validation' else ''
    damage = DamageCheck(root, output, manifest, procedure, spec, gates, sub['seed'], apparatus, instrument, None)
    units = damage_units(manifest['units'], secondary.entries)
    if shards.split(damage.open, partial(damage.prepare, units)):
        return {'worker': shards.shard[0]}
    results = _secondary_evidence(output, prefix, manifest, secondary)
    status = secondary.runner.completeness()
    if status['ambiguous'] or set(status['unexecuted']) != set(results['skipped']):
        raise Blocked('The secondary ledger includes unaccounted or ambiguous measurement units')
    return {'secondary': _finish_secondary(root, output, prefix, manifest, secondary, results, damage, status)}
