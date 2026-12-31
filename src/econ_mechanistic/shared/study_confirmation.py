"""Study admission, manifest compilation and execution for the frozen Step 8."""
from datetime import datetime, timezone
from pathlib import Path

import torch

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.config import StimuliConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, execution_scope, no_go
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, source_hash
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.models.adapters import load_model, load_tokenizer
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.shared.storage import single_writer
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared import study_job2
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.shared.interventions import LiveInterventions, Site
from econ_mechanistic.shared.measurements import MeasurementRunner, ValidationRehearsal, require_unit
from econ_mechanistic.shared.policy import validate_transition
from econ_interp.stage0.gate_scope import bound_gate
from econ_mechanistic.shared.study_job3 import _fits, _runtime
from econ_mechanistic.shared.study_job3_reports import validate_winner
from econ_mechanistic.stage2a.confirmation_audit import CUES
from econ_mechanistic.stage2a.confirmation_plan import compile_units, index_pairs
from econ_mechanistic.stage2a.replay import load_rotation, replay_refs
from econ_mechanistic.stage2a.step7 import _rotation, immutable_json
from econ_mechanistic.stage2a.step8 import Confirmation
from econ_mechanistic.stage2a.targets import attach


def descriptor(root, name, files):
    path = safe_path(root, name)
    if file_hash(path) != files.get(name):
        raise Blocked(f'Confirmation input is outside the cohort freeze: {name}')
    return read_json(path)


def compile_manifest(root, model, procedure_name, *, split='test'):
    """Compile from frozen design IDs and the already-selected Step 7 winner."""
    root = Path(root).resolve()
    procedure_path = safe_path(root, procedure_name)
    procedure = read_json(procedure_path)
    gates = parse_data((root/'config/gates.yaml').read_bytes())
    freeze = root/'prereg/frozen.json'
    frozen = read_json(freeze)
    winner_path, winner, _ = validate_winner(root, model)
    if (winner['analysis'], winner['model'], winner['freeze_sha256']) != ('primary', model, file_hash(freeze)):
        raise Blocked('Confirmation compilation requires the frozen primary-analysis Step 7 winner')
    files = frozen['files']
    ev_cell3 = None
    if winner['replay']['winner']['job']['target'] == 'ev':
        policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
        ev_cell3 = policy['analysis'].get('step7', {}).get('ev_cell3')
        if ev_cell3:
            from econ_mechanistic.shared.study_job3 import user_rule

            path, rule = user_rule(root, ev_cell3['authority'], 'K9_ev_cell3')
            if (files.get(ev_cell3['authority']) != file_hash(path) or ev_cell3['equivalence_ref'] != 'cells.cell2'
                    or (rule['primary'], rule['secondary'], rule['reuse_same_measurements']) != (
                        'ev_equivalence', 'original_input_swap_reference', True)):
                raise Blocked('K9 requires the frozen dual-analysis amendment')
        elif split == 'test':
            raise Blocked('K9 must settle EV-winner Cell 3 scoring before study Step 8')
    design_name = procedure['design']
    design = descriptor(root, design_name, files)
    if (procedure.get('ledger'), procedure.get('storage_policy')) != (design['ledger'], design['storage_policy']):
        raise Blocked('The ledger namespace must be set before freeze')
    if design['model'] != model or design['split_sha256'] != winner['split_sha256']:
        raise Blocked('Confirmation design model/split mismatch')
    assignments = descriptor(root, winner['split_manifest'], files)['assignments']
    if len([p for p, part in assignments.items() if part == 'test']) != gates['stimuli']['splits']['test']:
        raise Blocked('The confirmation split differs from the prescribed test problem count')
    index = design['splits'][split]
    if any(assignments.get(r['problem_id']) != split or files.get(r['path']) != r['file_sha256']
           for r in index.values()):
        raise Blocked('Protected design index contains an unbound pair payload')
    certainty, evidence = bound_gate(root, model, 'C2.certainty')
    if certainty.decision != 'PASS':
        raise Blocked('Confirmation requires frozen certainty scope')
    whole_line = winner['replay']['winner']['job']['site']['role'] == 'a_span'
    omissions = {'step09.cross_frame': 'not_run_whole_line_alignment_unset'} if whole_line else {}
    stage2a = 'stage2a' in procedure
    if stage2a:
        from econ_mechanistic.shared.study_stage2a import validate_procedure
        from econ_mechanistic.stage2a.followup_plan import declarations

        validate_procedure(root, procedure, winner, files, file_hash(winner_path), gates)
        followup, omissions = declarations(index, winner, gates, risky_only=evidence['risky_only'])
        if split == 'test' and 'followup' in procedure and procedure['followup'] != followup:
            raise Blocked('Declared follow-up differs from the frozen design and replay')
    else:
        followup = procedure['followup'] if split == 'test' else []
    units = compile_units(index, winner, gates, split=split, risky_only=evidence['risky_only'],
                          followup=followup, stage2a=stage2a)
    return {'schema_version': 2, 'model': model, 'freeze_sha256': file_hash(freeze),
            'winner_sha256': file_hash(winner_path), 'split_sha256': winner['split_sha256'],
            'procedure': procedure_name, 'procedure_sha256': file_hash(procedure_path),
            'inventory_sha256': digest(units), 'units': units, 'split': split, 'omissions': omissions,
            **({'ev_cell3': ev_cell3} if ev_cell3 else {})}


def publish_design(root, directory, *, model, split_manifest, rows, prompts, audit_pair_ids, ledger, storage_policy, job2):
    """Materialize addressed formal pairs from design rows only, before freeze."""
    root, directory = Path(root).resolve(), Path(directory).resolve()
    if not directory.is_relative_to(root) or (root/'prereg/frozen.json').exists():
        raise Blocked('Publish design-only pair inputs inside the package before freeze')
    split_path = safe_path(root, split_manifest)
    assignments = read_json(split_path)['assignments']
    indexes = {}
    for split in ('validation', 'test'):
        pairs = [p for p in rows if p['recipient']['split'] == split]
        if any(any(key in p or key in p['recipient'] for key in
                   ('input_ids', 'logits', 'observed_p_a', 'observed_gap', 'activation'))
               for p in pairs):
            raise Blocked('Confirmation design accepts formal data only')
        index = index_pairs(pairs, assignments, split)
        for pair in pairs:
            location = directory/split/(digest(pair['id'])+'.json')
            recipient = prompts[pair['recipient']['formal_prompt_id']]
            prompt_ids = {recipient['id']}
            if recipient.get('unswapped_prompt_id'):
                prompt_ids.add(recipient['unswapped_prompt_id'])
            immutable_json(location, {'pair': pair, 'prompts': {pid: prompts[pid] for pid in prompt_ids}})
            a, b = (recipient['formal']['options'][recipient['label_roles'].index(role)] for role in ('a', 'b'))
            menu_hashes = [digest(sorted(digest(option) for option in menu))
                           for menu in ((a, b), (pair['donor_a'], b))]
            index[pair['id']].update(path=str(location.relative_to(root)), file_sha256=file_hash(location),
                                     audit=pair['id'] in audit_pair_ids, menu_sha256=menu_hashes)
        indexes[split] = index
    if not indexes['test'] or not indexes['validation'] or not set(audit_pair_ids) <= set().union(*indexes.values()):
        raise Blocked('Design needs test and validation inventories and known audit IDs')
    name = directory/'design.json'
    immutable_json(name, {'schema_version': 1, 'model': model, 'splits': indexes,
                          'split_sha256': file_hash(split_path), 'ledger': ledger, 'storage_policy': storage_policy,
                          'job2_sha256': file_hash(safe_path(root, job2))})
    return str(name.relative_to(root))


def _publish(root, output, model, manifest, result, gates, rehearsal, causal_headline, *, final_evidence=None):
    prefix = 'exploratory-' if rehearsal else ''
    evidence = output/f'{prefix}step08.evidence.json'
    if final_evidence is None:
        immutable_json(evidence, {'manifest': manifest, 'results': result, 'causal_headline': causal_headline,
                                  'analysis': 'exploratory' if rehearsal else 'primary'})
    else:
        evidence = final_evidence
    gate_dir = output/'reports/gates' if rehearsal else root/'reports/gates'
    primary = result[0]
    records = []
    equivalence = primary.get('ev_cell3_equivalence')
    if primary['ranks_read']:
        for gate, decision, value, ci, key in (
            ('C4.rank1', primary['rank1_decision'], primary['rank_ia']['1']['raw'], None, 'rank1'),
            ('C4.reverse', primary['reverse']['decision'], primary['reverse']['reverse_span']['mean'],
             primary['reverse']['reverse_span']['ci'], 'reverse_interchange'),
        ):
            records.append((gate, decision, value, ci, key))
        for audit, gate in [('rank_identity', 'rank1_identity'), ('content_audit', 'content_audit')]:
            if audit in primary:
                records.append((f'C4.{gate}', primary[audit]['decision'],
                                primary[audit].get('utility_spearman'), None, gate))
        records += [(f'C4.input_swap.cell{cell}', item['decision'], item['estimate'], item['ci95'], 'input_swap_reference')
                    for cell, item in primary['input_swap_reference'].items() if cell != '3' or equivalence is None]
        if equivalence is not None:
            records.append(('C4.ev_cell3_equivalence', equivalence['decision'], equivalence['mean'], None, None))
        records.append(('C4.permuted', primary['permuted']['decision'], primary['permuted']['observed'], None, None))
    if primary['ranks_read']:
        decisions = {record[1] for record in records}
        decisions.add(primary['degradation']['decision'])
        aggregate = 'FAIL' if 'FAIL' in decisions else 'PASS' if decisions == {'PASS'} else 'UNRESOLVED'
    else:
        aggregate = primary['floor']['decision']
    records.append(('C4', aggregate, None, None, None))
    names = [str((gate_dir/f'{prefix}{model}.C4.floor.json').relative_to(root))]
    if primary['ranks_read'] and final_evidence is None:
        gate_dir = output/'provisional-gates'
    for gate, decision, value, ci, key in records:
        name = gate_dir/f'{prefix}{model}.{gate}.json'
        stamp = read_json(name)['timestamp'] if name.exists() else datetime.now(timezone.utc).isoformat()
        # The floor determines read order. Later causal decisions still await degradation.
        if gate != 'C4.floor' and decision == 'PASS' and primary['degradation']['decision'] != 'PASS':
            decision = 'UNRESOLVED'
        report = GateReport(gate_id=gate, step=8, model=model, analysis='exploratory' if rehearsal else 'primary',
                            inputs_sha256=file_hash(evidence), statistic=value, ci95=ci,
                            threshold=gates['cells']['cell2'] if gate == 'C4.ev_cell3_equivalence' else
                            gates['bottleneck'][key] if key else gates['bottleneck'] if gate == 'C4'
                            else {'percentile': gates['das']['permuted_percentile']},
                            permuted_p95=primary.get('permuted', {}).get('p95') if gate == 'C4.permuted' else None,
                            decision=decision, branch_taken='confirmation' if primary['ranks_read'] else 'stop_before_ranks',
                            timestamp=stamp, git_commit=git_revision(root))
        immutable_json(name, report.model_dump(mode='json'))
        names.append(str(name.relative_to(root)))
    if equivalence is not None and final_evidence is not None:
        immutable_json(output/'exploratory-step08-ev-cell3-input-swap.json', {
            'analysis': 'exploratory', 'model': model,
            'conditions': [{'condition': item['condition'], 'original': item['input_swap_reference']['3'],
                            'swap_oriented': item['exploratory_ev_cell3_swap_oriented']}
                           for item in result if 'ev_cell3_equivalence' in item],
        })
    if not rehearsal and primary['floor']['decision'] != 'PASS':
        immutable_json(root/f'decisions/NOGO-C4.floor.{model}.yaml', {
            'gate_id': 'C4.floor', 'model': model, 'decision': 'STOP', 'affected': ['job3.step09', 'job3.step10'],
            'reason': 'Full-site floor did not pass. Rank measurements remain unopened.', 'report': names[0]})
    return {'evidence': str(evidence.relative_to(root)), 'reports': names, 'ranks_read': primary['ranks_read']}


def run(root, config, output, *, rehearsal=False, step=8):
    root, output = Path(root).resolve(), Path(output).resolve()
    sub = {k: v for k, v in parse_data(safe_path(root, config['job2']).read_bytes()).items() if k != 'probe'}
    model = sub['model']
    expected = root/'artifacts/job3'/model/('exploratory-validation-rehearsal' if rehearsal else 'confirmation')
    if output != expected or set(config) != {'job2', 'procedure', 'manifest'}:
        raise Blocked('Use the model-specific Step 8 output directory and declared configuration')
    split = 'validation' if rehearsal else 'test'
    if step not in {8, 9, 10}:
        raise Blocked('Invalid Stage 2a step')
    with execution_scope(f'job3.step{step:02d}', model), single_writer(output/'.stage2a.lock'):
        no_go(root)
        entry, spec, _, receipt = study_job2.admission(root, sub, step=step)
        _runtime(sub, receipt)
        manifest = read_json(safe_path(root, config['manifest']))
        if manifest != compile_manifest(root, model, config['procedure'], split=split):
            raise Blocked('Step 8 manifest differs from the compiled inventory')
        frozen_files = read_json(root/'prereg/frozen.json')['files']
        procedure = read_json(safe_path(root, config['procedure']))
        design = descriptor(root, procedure['design'], frozen_files)
        if file_hash(safe_path(root, config['job2'])) != design['job2_sha256']:
            raise Blocked('Confirmation runtime inputs differ from the frozen Job 2 binding')
        return _execute(root, sub, spec, entry, output, manifest, config['manifest'], rehearsal, step)


def _execute(root, sub, spec, entry, output, manifest, manifest_name, rehearsal, step=8):
    model, split = spec.name, manifest['split']
    gates = parse_data((root/'config/gates.yaml').read_bytes())
    frozen = read_json(root/'prereg/frozen.json')
    procedure = read_json(safe_path(root, manifest['procedure']))
    if procedure['source_sha256'] != source_hash():
        raise Blocked('Confirmation procedure source tree changed')
    _, winner, selection_evidence = validate_winner(root, model)
    if rehearsal:
        admission = safe_path(root, selection_evidence)
    else:
        admission = safe_path(root, f'decisions/HUMAN-4.{model}.json')
        human4 = read_json(admission)
        validate_transition(root, human4, gate='HUMAN-4', model=model)
        if human4['confirmation_manifest'] != manifest_name:
            raise Blocked('Study Step 8 requires its exact HUMAN-4-bound inventory')
    replay = winner['replay']
    chosen = replay['winner']
    target = chosen['job']['target']
    site = Site(**chosen['job']['site'])
    index = descriptor(root, procedure['design'], frozen['files'])['splits'][split]
    assignments = descriptor(root, winner['split_manifest'], frozen['files'])['assignments']
    certainty, cert = bound_gate(root, model, 'C2.certainty')
    fits, fit_paths = _fits(root, model, entry['target_branch'], risky_only=cert['risky_only'],
                             certainty_hash=certainty.inputs_sha256)
    if any(frozen['files'].get(str(path.relative_to(root))) != file_hash(path) for path in fit_paths):
        raise Blocked('Confirmation choice fits differ from the freeze')
    if not rehearsal:
        from econ_mechanistic.shared.stage2a_readiness import verify_readiness
        verify_readiness(root, procedure, manifest, model)
    if step in {9, 10} and 'stage2a' not in procedure:
        raise Blocked('Steps 9–10 require a complete Stage 2a procedure')
    polarity = None
    if chosen['job']['rank'] == 1 and 'utility' in fits:
        ref = procedure.get('rank1_polarity', {})
        path = safe_path(root, ref.get('path', ''))
        calibration = read_json(path)
        polarity = calibration.get('polarity')
        if (file_hash(path) != ref.get('sha256') or calibration.get('split') != 'train'
                or calibration.get('rotation_sha256') != chosen['rotation_sha256'] or polarity not in {-1, 1}):
            raise Blocked('Bind a train-only rank-1 polarity calibration for the winning rotation')
    if not rehearsal and not procedure['ledger'].startswith('s3://'):
        raise Blocked('Study confirmation needs the procedure-bound durable object store')
    objects = Objects(procedure['ledger'], policy=procedure.get('storage_policy'))
    identity = {'run_id': digest({'manifest': manifest, 'purpose': split}), 'model_revision': spec.revision,
                'model': f'exploratory-rehearsal-{model}' if rehearsal else model,
                'human4_sha256': file_hash(admission), **{k: manifest[k] for k in
                    ('freeze_sha256', 'winner_sha256', 'split_sha256', 'procedure_sha256')}}
    inventory = {'identity': identity, 'units': manifest['units']}
    immutable_json(output/'run-config.json', {'identity': identity, 'inventory_sha256': digest(inventory),
                                              'seed': sub['seed'], 'tokenizer_revision': spec.tokenizer_revision,
                                              'source_sha256': source_hash()})

    def authorize(unit):
        no_go(root)
        if unit['split'] != split or file_hash(admission) != identity['human4_sha256']:
            raise Blocked('Confirmation unit authorization changed')

    runner_cls = ValidationRehearsal if rehearsal else MeasurementRunner
    runner = runner_cls(objects, identity, inventory, digest(inventory), maximum_bytes=1<<20,
                        directory=output/'receipts', authorize=authorize)
    # Load formal prompt files and model lazily inside the first acquired unit.
    clusters = descriptor(root, sub['clusters'], frozen['files'])
    tokenizer = None
    live = None
    templates = {t.id: t for t in load(root/'config/stimuli.yaml', StimuliConfig).templates}
    fixed_chance_pairs = None

    def allow_row(row):
        if row['split'] != split or assignments.get(row['problem_id']) != split:
            raise Blocked('Step 8 refuses a row outside its authorized split')
        require_unit(row, spec.revision)

    def apparatus():
        nonlocal tokenizer, live
        if tokenizer is None:
            tokenizer = load_tokenizer(spec)
            lm, _ = load_model(spec, sub['device'], tokenizer=tokenizer)
            live = LiveInterventions(lm, spec.revision, authorize=allow_row)
        return live, tokenizer

    def pairs(unit):
        nonlocal fixed_chance_pairs
        apparatus()
        for pair_id in unit['pair_ids']:
            row = index[pair_id]
            require_unit({'problem_id': row['problem_id'], 'split': split, 'pair_id': pair_id}, spec.revision)
            payload = descriptor(root, row['path'], frozen['files'])
            pair, prompts = payload['pair'], payload['prompts']
            if digest(pair) != row['sha256']:
                raise Blocked('Pair content differs from its frozen design index')
            if unit['measurement'] == 'fixed_chance' and split == 'test':
                from econ_interp.stage0.stimuli.fixed_chance import manifest_path, read_pairs
                if fixed_chance_pairs is None:
                    path = manifest_path(f'artifacts/job1/{model}/pair-inputs/inputs.json')
                    fixed_chance_pairs = {p['id']: p for p in read_pairs(root, model, path, step=8, split='test')}
                if fixed_chance_pairs.get(pair_id) != pair:
                    raise Blocked('Fixed-chance unit differs from the bound D69 split inventory')
            encoded = encode_pair(pair, prompts, templates, tokenizer, spec, revision=spec.revision,
                                  assignments=assignments, clusters=clusters, allowed_splits={split},
                                  cross_frame=bool(pair.get('donor_frame')))
            for role in ('recipient', 'donor'):
                encoded[role]['pair_id'] = pair_id
            if pair.get('donor_frame'):
                companion = pair['within_frame_pair_id']
                within = {k: v for k, v in pair.items() if k not in {'donor_frame', 'within_frame_pair_id'}}
                within['id'] = companion
                if companion not in index or index[companion]['sha256'] != digest(within):
                    raise Blocked('Cross-frame pair lacks its frozen canonical counterpart')
                reference = encode_pair(within, prompts, templates, tokenizer, spec, revision=spec.revision,
                                        assignments=assignments, clusters=clusters, allowed_splits={split})
                encoded['within_donor'] = {**reference['donor'], 'pair_id': pair_id}
            yield attach(encoded, pair, fits, gates)

    class LazyKernel:
        revision = spec.revision

        def __getattr__(self, name):
            return getattr(live, name)

    refs = replay_refs(replay)

    def instrument(unit):
        control = unit['control']
        if control.startswith('random:'):
            _, rank, seed = control.split(':')
            return _rotation(sub['device'], spec.d_model, int(rank), int(seed))
        sha = unit['instrument_sha256']
        return load_rotation(root, spec, sub['device'], sha, refs[sha])

    def audit_projection(pair, module, measurement):
        if (not index[pair['id']]['audit'] or 'utility' not in fits
                or site.role == 'a_span' and procedure.get('audit_projection') != 'positionwise'):
            return None
        row = pair['recipient']
        amount = Lottery.from_dict(pair['target_menu']['a'])
        if len(amount.outcomes) != 2 or not hasattr(module, 'rotate_layer'):
            return None
        estimate = len(row['input_ids'])*spec.d_model*4
        print(f'Step 8 projection capture estimate: {estimate} bytes', flush=True)
        with torch.no_grad():
            projection = module.rotate_layer(live.capture(row, site).float())[0].cpu().numpy()
        if measurement == 'rank_identity':
            projected = (projection[:, 0]*polarity).tolist()
        else:
            projected = projection.flatten().tolist()
        utility = fits['utility']
        return {'projection': projected, 'utility': value(amount, utility['spec']['family'], utility['params']),
                'ev': float(amount.ev), **{cue: value(amount, cue, {}) for cue in CUES}}

    def record_floor(unit, report):
        prefix = 'exploratory-' if rehearsal else ''
        evidence = output/f'{prefix}floor-{digest(unit)[:16]}.json'
        immutable_json(evidence, {'unit': unit, 'report': report})
        if unit['analysis'] != 'primary':
            return
        gate_dir = output/'reports/gates' if rehearsal else root/'reports/gates'
        path = gate_dir/f'{prefix}{model}.C4.floor.json'
        floor = report['floor']
        timestamp = read_json(path)['timestamp'] if path.exists() else datetime.now(timezone.utc).isoformat()
        gate = GateReport(gate_id='C4.floor', step=8, model=model, analysis='exploratory' if rehearsal else 'primary',
                          inputs_sha256=file_hash(evidence), statistic=floor['estimate'], ci95=floor['ci95'],
                          threshold=gates['bottleneck']['full_site_floor'], permuted_p95=None,
                          decision=floor['decision'], branch_taken='rank_eligible' if floor['decision'] == 'PASS'
                          else 'stop_before_ranks', timestamp=timestamp, git_commit=git_revision(root))
        immutable_json(path, gate.model_dump(mode='json'))

    if step != 8:
        from econ_mechanistic.shared.study_stage2a import run_followup

        return run_followup(root, output, manifest, procedure, step, runner=runner, kernel=LazyKernel(),
                            load_pairs=pairs, instrument=instrument, apparatus=apparatus, templates=templates,
                            winner=winner, spec=spec, sub=sub, site=site, fits=fits, gates=gates,
                            assignments=assignments, clusters=clusters, behavioral_target=entry['target_branch'])

    executor = Confirmation(runner, LazyKernel(), manifest['units'], load_pairs=pairs, instrument=instrument,
                            audit_projection=audit_projection, target=target, site=site, last_layer=spec.n_layers-1,
                            gates=gates, seed=sub['seed'], degradation={'decision': 'UNRESOLVED', 'reason': 'pending_step10'},
                            on_floor=record_floor, ev_cell3=bool(manifest.get('ev_cell3')))
    return _publish(root, output, model, manifest, executor.execute(), gates, rehearsal, winner['causal_headline'])
