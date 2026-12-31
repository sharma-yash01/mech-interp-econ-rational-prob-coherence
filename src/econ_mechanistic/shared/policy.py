"""Validate immutable policy transitions without impersonating a human signer.

These validators complement scientific evaluators; a transition cannot turn a
configuration or a fixture report into measured evidence.
"""
from pathlib import Path

from econ_interp.shared.guards import Blocked, frozen, no_go
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.reports.gate_report import GateReport


PREDECESSOR = {'HUMAN-1': None, 'HUMAN-2': None, 'HUMAN-3': 'HUMAN-2',
               'HUMAN-4': 'HUMAN-3', 'HUMAN-5': 'HUMAN-4'}
REQUIRED = {
    'HUMAN-1': {'budget'},
    'HUMAN-2': {'C2.valid_mass', 'C2.family', 'C2.utility_gate', 'C2.mixture',
                'C2.certainty', 'C2.coherence', 'C3', 'C7'},
    'HUMAN-3': {'C2.localization', 'C2.routing'},
    'HUMAN-4': {'C1.winner', 'C1.permuted'},
    'HUMAN-5': {'C6'},
}


def checked(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise Blocked('Missing or escaping policy artifact: ' + str(name))
    return path


def validate_transition(root, record, *, gate, model, seen=None, allow_terminal=False):
    root = Path(root).resolve()
    from econ_interp.shared.guards import execution_scope
    with execution_scope(gate, model):
        no_go(root)
    seen = set() if seen is None else seen
    fingerprint = digest(record)
    if fingerprint in seen:
        raise Blocked('Cyclic policy transition')
    seen.add(fingerprint)
    if gate not in PREDECESSOR or record.get('gate_id') != gate or record.get('model') != model:
        raise Blocked('Wrong transition scope')
    version = record.get('schema_version')
    if record.get('kind') != 'evidence_bound_policy_transition' or version not in {1, 2}:
        raise Blocked('Unsupported transition record')
    allowed = {'CONTINUE', 'TERMINAL'} if allow_terminal else {'CONTINUE'}
    if record.get('fixture') is not False or record.get('decision') not in allowed:
        raise Blocked('Transition is not production continuation evidence')
    policy_path = checked(root, 'config/scientific-spec.yaml')
    policy = parse_data(policy_path.read_bytes())
    authority_path = checked(root, policy['authority'])
    authority = parse_data(authority_path.read_bytes())
    if authority.get('instructions', {}).get('automation_authority') != 'accepted_for_HUMAN_1_through_5':
        raise Blocked('Authority does not delegate this transition')
    if record.get('policy_sha256') != file_hash(policy_path) or record.get('authority_sha256') != file_hash(authority_path):
        raise Blocked('Policy/authority identity changed')
    if gate not in policy['automation']['authorized_checkpoints']:
        raise Blocked('Checkpoint is not delegated')
    review_authority = root/'decisions/USER-2026-12-10-human-review-artifacts.yaml'
    if version == 2 and review_authority.exists() and record.get('review_authority_sha256') != file_hash(review_authority):
        raise Blocked('Run-local HUMAN review authority is not bound')
    amendment = policy['automation'].get('execution_amendment')
    if amendment and record.get('execution_amendment_sha256') != file_hash(checked(root, amendment)):
        raise Blocked('Execution amendment is not bound by transition')
    for group in ('inputs', 'outputs', 'gate_reports'):
        if not isinstance(record.get(group), dict) or not record[group]:
            raise Blocked('Missing transition ' + group)
        for name, expected in record[group].items():
            if file_hash(checked(root, name)) != expected:
                raise Blocked('Transition artifact changed: ' + name)
    predecessor = 'HUMAN-1' if version == 2 and gate == 'HUMAN-2' else PREDECESSOR[gate]
    if predecessor:
        previous_path = checked(root, record.get('predecessor', ''))
        if file_hash(previous_path) != record.get('predecessor_sha256'):
            raise Blocked('Predecessor identity mismatch')
        previous = read_json(previous_path)
        validate_transition(root, previous, gate=predecessor,
                            model=None if predecessor in {'HUMAN-1', 'HUMAN-2'} else model, seen=seen)
    reports = [GateReport.model_validate(read_json(checked(root, p))) for p in record['gate_reports']]
    if version == 2:
        _validate_branches(root, record, reports, policy, gate, model)
    scopes = [] if version == 2 else policy['coverage']['models'] if gate == 'HUMAN-2' else [model]
    # Eligibility/terminal-branch freeze needs a dedicated complete evaluator;
    # this strict path accepts only complete passing prerequisite sets.
    for scope in scopes:
        selected = [r for r in reports if r.model == scope]
        if len({r.gate_id for r in selected}) != len(selected):
            raise Blocked('Duplicate model/gate evidence')
        required = {'technical_benchmark'} if gate == 'HUMAN-1' and amendment else REQUIRED[gate]
        if not required <= {r.gate_id for r in selected}:
            raise Blocked('Incomplete checkpoint evidence for ' + str(scope))
        if any(r.analysis != 'primary' or r.decision != 'PASS' for r in selected):
            raise Blocked('Nonpassing evidence requires explicit branch evaluation')
        semantic_hashes = set(record['inputs'].values())
        for name in record['inputs']:
            if name.endswith('.json'):
                semantic_hashes.add(digest(read_json(checked(root, name))))
        if any(r.inputs_sha256 not in semantic_hashes for r in selected):
            raise Blocked('Gate evidence payload not bound by transition inputs')
    if gate != 'HUMAN-1':
        if not frozen(root) or record.get('frozen_sha256') != file_hash(root / 'prereg/frozen.json'):
            raise Blocked('Transition requires exact verified freeze')
    if gate == 'HUMAN-5':
        primary = policy['coverage']['main_primary_candidate']
        if version == 2:
            primary = read_json(root/'prereg/frozen.json')['selections']['eligibility']['primary']
        if model != primary:
            raise Blocked('Circuit/SAE entry is primary-only')
    return record


def _validate_branches(root, record, reports, policy, gate, model, freeze_manifest=None):
    from econ_mechanistic.shared.branches import cohort, stage
    hashes = set(record['inputs'].values())
    values = {}
    for name in record['inputs']:
        if name.endswith('.json'):
            value = read_json(checked(root, name))
            values[name] = value
            hashes.add(digest(value))
    expansion = record.get('expansion_freeze')
    expected_analysis = 'exploratory' if expansion else 'primary'
    if expansion and gate != 'HUMAN-3':
        raise Blocked('Expansion closure is implemented only at the site checkpoint')
    if any(r.inputs_sha256 not in hashes or r.analysis != expected_analysis for r in reports):
        raise Blocked('Gate payload missing from bound primary evidence')
    if any(r.timestamp == 'fixture' or r.git_commit == 'fixture' for r in reports):
        raise Blocked('Fixture gate reports cannot authorize production transitions')
    if len({(r.model, r.gate_id) for r in reports}) != len(reports):
        raise Blocked('Duplicate transition evidence')
    if gate == 'HUMAN-1':
        if model is not None or len(reports) != 1 or reports[0].gate_id != 'technical_benchmark' or reports[0].decision != 'PASS':
            raise Blocked('Accepted technical benchmark required')
        expected = {'decision': 'CONTINUE', 'branch': 'technical_feasibility'}
    elif gate == 'HUMAN-2':
        if model is not None:
            raise Blocked('HUMAN-2 closes the full cohort')
        from econ_interp.stage0.cohort_freeze import cohort_authority_bindings
        from econ_interp.stage0.gate_scope import resolve_report
        from econ_interp.stage0.profile.power import require_afriat
        if not cohort_authority_bindings(root, policy) <= record['inputs'].keys():
            raise Blocked('HUMAN-2 must bind the recorded roster and methods amendments')
        for name in record['gate_reports']:
            if name.endswith('.roster.json'):
                original = name.removesuffix('.roster.json')+'.json'
                active, provenance = resolve_report(root, original)
                if active != name or not set(provenance) <= record['inputs'].keys():
                    raise Blocked('The re-emitted report lacks its bound original and authority')
        gates = parse_data(checked(root, 'config/gates.yaml').read_bytes())
        require_afriat([r.model_dump() for r in reports], policy, values.values(), gates)
        losses_path = record.get('validation_losses')
        if losses_path not in values:
            raise Blocked('Replication losses must be bound inputs')
        expected = cohort([r.model_dump() for r in reports if r.model is not None], policy, values[losses_path])
        for m, entry in expected['models'].items():
            if entry['status'] == 'ELIGIBLE' and not any(r.model == m and r.gate_id == 'C3.confounds' and r.decision == 'PASS' for r in reports):
                raise Blocked('Every eligible model requires confound acceptance')
        frozen_selections = (freeze_manifest or read_json(root/'prereg/frozen.json'))['selections']
        if frozen_selections.get('eligibility') != expected:
            raise Blocked('Cohort freeze differs from evaluated eligibility')
    else:
        if expansion:
            from econ_mechanistic.shared.study_job2 import expansion_handoff
            handoff = expansion_handoff(root, expansion, model)
            if record.get('expansion_freeze_sha256') != file_hash(checked(root, expansion)):
                raise Blocked('Expansion freeze identity changed')
            eligible = handoff['eligibility']
        else:
            eligibility = (freeze_manifest or read_json(root/'prereg/frozen.json'))['selections']['eligibility']
            eligible = eligibility['models'].get(model, {})
        if eligible.get('status') != 'ELIGIBLE':
            raise Blocked('Model is not eligible in cohort freeze')
        if any(r.model != model for r in reports):
            raise Blocked('Wrong model in stage transition')
        expected = stage(gate, model, [r.model_copy(update={'analysis': 'primary'}).model_dump() for r in reports])
        if gate == 'HUMAN-3' and expected['decision'] == 'TERMINAL':
            failed = next(r for r in reports if r.gate_id == 'C2.localization')
            if failed.branch_taken != 'behavioral_only_fallbacks_exhausted':
                raise Blocked('Localization terminal branch requires measured fallback exhaustion')
        if gate == 'HUMAN-4' and expected['decision'] == 'CONTINUE':
            from econ_mechanistic.shared.study_job3_reports import confirmation_bindings

            manifest = record.get('confirmation_manifest')
            if manifest not in record['inputs']:
                raise Blocked('HUMAN-4 requires the bound confirmation manifest')
            inputs, outputs = confirmation_bindings(root, model, manifest)
            if not inputs <= record['inputs'].keys() or not outputs <= record['outputs'].keys():
                raise Blocked('HUMAN-4 omits confirmation inputs or replay rotations')
        if gate == 'HUMAN-5':
            complete = record.get('stage2a_completion')
            if complete not in values or values[complete].get('status') != 'COMPLETE' or values[complete].get('model') != model:
                raise Blocked('Circuit entry requires bound model-specific Stage 2a completion')
            from econ_mechanistic.shared.stage2a_readiness import verify_completion

            completed = verify_completion(root, {'path': complete, 'sha256': record['inputs'][complete]}, model)
            human4 = read_json(checked(root, record['predecessor']))
            if completed['manifest'] != read_json(checked(root, human4['confirmation_manifest'])):
                raise Blocked('Stage 2a completion differs from the predecessor confirmation')
    if record.get('evaluation') != expected or record['decision'] != expected['decision']:
        raise Blocked('Recorded branch differs from evidence-based evaluation')


def produce_transition(root, *, gate, model, inputs, outputs, gate_reports, evaluation,
                       run_directory, run_id, predecessor=None, validation_losses=None,
                       stage2a_completion=None, snapshot_sha256=None, expansion_freeze=None,
                       confirmation_manifest=None):
    """Publish an immutable checked transition and retain its HUMAN-X review.

    No fixture shortcut: tests use isolated roots, and production admission still
    depends on source/freeze, evidence, stop records and all predecessor checks.
    """
    from datetime import datetime, timezone
    from econ_interp.shared.reports.review import _publish, write_review
    from econ_interp.shared.io import canonical, git_revision
    root = Path(root).resolve()
    def bindings(names):
        return {name: file_hash(checked(root, name)) for name in names}
    policy_path = checked(root, 'config/scientific-spec.yaml')
    policy = parse_data(policy_path.read_bytes())
    record = {'schema_version': 2, 'kind': 'evidence_bound_policy_transition',
              'fixture': False, 'gate_id': gate, 'model': model, 'decision': evaluation['decision'],
              'evaluation': evaluation, 'policy_sha256': file_hash(policy_path),
              'authority_sha256': file_hash(checked(root, policy['authority'])),
              'inputs': bindings(inputs), 'outputs': bindings(outputs), 'gate_reports': bindings(gate_reports),
              'run_id': run_id, 'snapshot_sha256': snapshot_sha256}
    amendment = policy['automation'].get('execution_amendment')
    if amendment:
        record['execution_amendment_sha256'] = file_hash(checked(root, amendment))
    review_authority = root/'decisions/USER-2026-12-10-human-review-artifacts.yaml'
    if review_authority.exists():
        record['review_authority_sha256'] = file_hash(review_authority)
    if predecessor:
        record.update(predecessor=predecessor, predecessor_sha256=file_hash(checked(root, predecessor)))
    if gate != 'HUMAN-1':
        record['frozen_sha256'] = file_hash(checked(root, 'prereg/frozen.json'))
    if validation_losses:
        record['validation_losses'] = validation_losses
    if stage2a_completion:
        record['stage2a_completion'] = stage2a_completion
    if confirmation_manifest:
        record['confirmation_manifest'] = confirmation_manifest
    if expansion_freeze:
        record.update(expansion_freeze=expansion_freeze, expansion_freeze_sha256=file_hash(checked(root, expansion_freeze)))
    validate_transition(root, record, gate=gate, model=model, allow_terminal=True)
    name = gate + ('.'+model if model else '') + '.json'
    run_directory = Path(run_directory)
    target = root/'decisions'/name
    # Reuse timestamp on idempotent publication; scientific bindings cannot change.
    if target.exists():
        old = read_json(target)
        record['timestamp'] = old.get('timestamp')
        if record != old:
            raise Blocked('Immutable transition identity changed')
    else:
        record['timestamp'] = datetime.now(timezone.utc).isoformat()
    evidence = {'transition': record, 'evaluation': evaluation}
    report = dict(gate_id=gate, step=int(gate[-1]), model=model, analysis='exploratory' if expansion_freeze else 'primary',
                  inputs_sha256=digest(evidence), statistic=None, ci95=None, threshold={}, permuted_p95=None,
                  decision='PASS' if record['decision'] == 'CONTINUE' else 'FAIL',
                  branch_taken=str(evaluation.get('branch', evaluation.get('headline_branch'))),
                  timestamp=record['timestamp'], git_commit=git_revision(root))
    review = write_review(root, report, evidence,
                          run={'directory': run_directory, 'run_id': run_id, 'snapshot_sha256': snapshot_sha256, 'fixture': False})
    _publish(run_directory/'decisions'/name, canonical(record)+b'\n')
    _publish(target, canonical(record)+b'\n')
    return {'transition': str(target), 'decision': record['decision'], 'review': review}
