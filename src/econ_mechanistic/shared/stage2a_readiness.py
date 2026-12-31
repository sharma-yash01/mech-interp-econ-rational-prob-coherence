"""Chat 4 receipt contract, verified before the first held-out measurement."""
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.stage0.freeze import safe_path


def verify_readiness(root, procedure, manifest, model):
    from econ_mechanistic.shared.study_confirmation import compile_manifest

    if not procedure.get('readiness'):
        raise Blocked('Step 8 requires the Chat 4 validation rehearsal and train-side readouts')
    receipt = read_json(safe_path(root, procedure['readiness']))
    keys = ('freeze_sha256', 'winner_sha256', 'split_sha256', 'procedure_sha256', 'inventory_sha256')
    if (receipt.get('schema_version'), receipt.get('model'), receipt.get('decision')) != (1, model, 'COMPLETE') or any(
            receipt.get(key) != manifest[key] for key in keys):
        raise Blocked('Stage 2a readiness does not bind the admitted confirmation')
    records = receipt.get('artifacts', {})
    required = {'rehearsal', 'position_baseline', 'value_readout_a_first', 'value_readout_a_second'}
    if set(records) != required:
        raise Blocked('Stage 2a readiness omits the validation rehearsal or train-side readouts')
    loaded = {}
    for role, ref in records.items():
        path = safe_path(root, ref['path'])
        if file_hash(path) != ref['sha256']:
            raise Blocked(f'Stage 2a readiness artifact changed: {role}')
        loaded[role] = read_json(path)
    rehearsal = loaded.pop('rehearsal')
    validation = compile_manifest(root, model, manifest['procedure'], split='validation')
    if rehearsal.get('manifest') != validation:
        raise Blocked('Stage 2a readiness needs the corresponding exploratory validation inventory')
    if not rehearsal.get('results') or not rehearsal['results'][0].get('ranks_read'):
        raise Blocked('Validation rehearsal did not exercise the primary Step 8 path')
    completion = verify_completion(root, receipt.get('validation_completion'), model, analysis='exploratory')
    measured = set(completion['measured'])
    if completion['manifest'] != validation or not {8, 9, 10} <= {
            unit['step'] for unit in validation['units'] if digest(unit) in measured}:
        raise Blocked('Readiness requires completed validation measurements at Steps 8–10')
    if records.keys()-{'rehearsal'} != procedure['stage2a']['readouts'].keys() or any(
            records[role] != ref for role, ref in procedure['stage2a']['readouts'].items()):
        raise Blocked('Readiness readouts differ from the admitted procedure')
    for role, record in loaded.items():
        if (record.get('role'), record.get('fit_split'), record.get('model'), record.get('winner_sha256')) != (
                role, 'train', model, manifest['winner_sha256']):
            raise Blocked('Stage 2a readout is not a winner-bound train fit')
        for name, sha in record['files'].items():
            if file_hash(safe_path(root, name)) != sha:
                raise Blocked('Stage 2a fitted readout payload changed')
        if not record['files']:
            raise Blocked('Stage 2a readout has no fitted payload')
    return receipt


def verify_completion(root, ref, model, *, analysis='primary'):
    from econ_interp.shared.reports.gate_report import GateReport
    from econ_mechanistic.shared.study_stage2a import evidence_for

    if not isinstance(ref, dict):
        raise Blocked('Missing bound Stage 2a completion')
    completion = evidence_for(root, ref)
    if (completion.get('schema_version'), completion.get('status'), completion.get('model'),
            completion.get('analysis')) != (1, 'COMPLETE', model, analysis):
        raise Blocked('Stage 2a completion uses the wrong model or analysis')
    manifest = completion['manifest']
    if manifest.get('split') != ('test' if analysis == 'primary' else 'validation'):
        raise Blocked('Wrong split in Stage 2a completion')
    evidence = evidence_for(root, completion['evidence'])
    ledger = evidence['ledger']
    units = {digest(unit) for unit in manifest['units']}
    measured, skipped = set(completion['measured']), set(completion['skipped'])
    if (evidence['manifest'] != manifest or manifest['model'] != model or ledger['ambiguous']
            or measured & skipped or measured | skipped != units or measured != set(ledger['complete'])
            or skipped != set(ledger['unexecuted']) or completion['skipped'] != ledger['skipped']
            or completion['omissions'] != manifest['omissions']):
        raise Blocked('Stage 2a completion does not account for the sealed measurement inventory')
    required = {'C4', 'C4.floor', 'C5', 'necessity', 'degradation'}
    if analysis == 'primary':
        required.update(('C1.winner', 'C1.permuted'))
    if not required <= completion['reports'].keys():
        raise Blocked('Stage 2a completion lacks required gates')
    for gate, binding in completion['reports'].items():
        report = GateReport.model_validate(evidence_for(root, binding))
        if (report.gate_id, report.model, report.analysis) != (gate, model, analysis):
            raise Blocked('Stage 2a completion gate is outside the admitted scope')
    return completion


def publish_readiness(root, config, output, test_manifest_name):
    from econ_mechanistic.shared.study_confirmation import compile_manifest
    from econ_mechanistic.shared.study_stage2a import reference
    from econ_mechanistic.stage2a.step7 import immutable_json

    manifest = read_json(safe_path(root, test_manifest_name))
    model = manifest['model']
    if output.resolve() != root/'artifacts/job3'/model/'exploratory-validation-rehearsal':
        raise Blocked('Seal readiness from the model-specific validation rehearsal directory')
    procedure = read_json(safe_path(root, config['procedure']))
    if manifest != compile_manifest(root, model, config['procedure'], split='test'):
        raise Blocked('Readiness needs the exact compiled test manifest')
    rehearsal = output/'exploratory-step08.evidence.json'
    validation_completion = reference(root, output/'exploratory-stage2a-completion.json')
    completion = verify_completion(root, validation_completion, model, analysis='exploratory')
    validation = compile_manifest(root, model, config['procedure'], split='validation')
    step8 = read_json(rehearsal)
    measured = set(completion['measured'])
    if (completion['manifest'] != validation or read_json(safe_path(root, config['manifest'])) != validation
            or step8['manifest'] != validation or not step8['results'][0]['ranks_read'] or not {8, 9, 10} <= {
                unit['step'] for unit in validation['units'] if digest(unit) in measured}):
        raise Blocked('Validation rehearsal is incomplete')
    keys = ('freeze_sha256', 'winner_sha256', 'split_sha256', 'procedure_sha256', 'inventory_sha256')
    receipt = {'schema_version': 1, 'model': model, 'decision': 'COMPLETE',
               **{key: manifest[key] for key in keys}, 'validation_completion': validation_completion,
               'artifacts': {'rehearsal': reference(root, rehearsal), **procedure['stage2a']['readouts']}}
    path = (root/procedure['readiness']).resolve()
    if path.parent != output:
        raise Blocked('Readiness must be written inside the model-specific rehearsal output')
    immutable_json(path, receipt)
    verify_readiness(root, procedure, manifest, model)
    return reference(root, path)
