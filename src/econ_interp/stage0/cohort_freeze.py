"""Snapshot the Job 2 cohort and its measured eligibility."""
import math
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, C7_CONTINUATION, c7_continuation
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, write_json
from econ_interp.stage0.freeze import safe_path, tracking_files, write_candidate
from econ_interp.stage0.gate_scope import resolve_report
from econ_mechanistic.shared.branches import cohort


PRIMARY_FAILURE_AUTHORITY = "decisions/USER-2026-12-24-primary-model-failure.yaml"
ROSTER_AND_METHOD_RECORDS = {
    'decisions/USER-2026-12-27-primary-and-job2-rules.yaml',
    'decisions/USER-2026-12-27-job2-scope-and-rules.yaml',
    'decisions/USER-2026-12-27-roster-archive-parity-reporting.yaml',
    'decisions/USER-2026-12-27-step9a-and-repair.yaml',
    'decisions/USER-2026-12-27-utility-gate-and-dissociation.yaml',
    'decisions/USER-2026-12-28-cue-table.yaml',
    'decisions/USER-2026-12-28-tiers-and-exploratory-sites.yaml',
    'decisions/USER-2026-12-28-two-gamble-supply-and-chance-rival.yaml',
    'decisions/USER-2026-12-28-utility-gate-fixes.yaml',
    C7_CONTINUATION,
}
ARTIFACTS = {'fits', 'bootstrap_draws', 'pairs', 'split_manifest', 'clusters',
             'profile', 'power', 'behavior_report', 'capture_inventory', 'model_selection'}


def _bound_report(root, model, gate, evidence):
    """The model's recorded gate outcome, only if it was computed from this exact evidence."""
    name, _ = resolve_report(root, f"reports/gates/{model}.{gate}.json")
    report = read_json(safe_path(root, name))
    if (report["model"], report["gate_id"], report["inputs_sha256"]) != (model, gate, digest(evidence)):
        raise Blocked(f"{gate} report for {model} does not match its evidence file; rerun that step")
    return report


def _stopped_before_final_fit(root, model):
    for gate in ('C2.valid_mass', 'C2.coherence', 'C3'):
        source = root/f'reports/gates/{model}.{gate}.json'
        if not source.is_file():
            continue
        raw = read_json(source)
        if raw['decision'] != 'FAIL' or (gate == 'C3' and raw['branch_taken'] != 'repairs_exhausted'):
            continue
        evidence = read_json(safe_path(root, f'reports/{model}./{gate}.evidence.json'))
        _bound_report(root, model, gate, evidence)
        return True
    return False


def cohort_authority_bindings(root, policy):
    from econ_interp.stage0.stimuli.pair_inputs import SUPPLY_ADVISORY_AUTHORITY, recipient_supply_authority

    coverage = policy['coverage']
    amendment = coverage['primary_failure_authority']
    continuation = coverage['primary_continuation_authority']
    roster = coverage['roster_authority']
    revoked = parse_data(safe_path(root, amendment).read_bytes())
    continued = parse_data(safe_path(root, continuation).read_bytes())
    approved = parse_data(safe_path(root, roster).read_bytes())
    designation = parse_data(safe_path(root, 'decisions/USER-2026-12-27-primary-and-job2-rules.yaml').read_bytes())
    if (revoked.get('supersedes', {}).get('record') != PRIMARY_FAILURE_AUTHORITY
            or 'D60_continue_Y1' not in continued.get('instructions', {})
            or coverage['main_primary_candidate'] not in designation['instructions']['O17_primary']
            or approved['instructions'].get('D28_job2_roster') != coverage['models']
            or coverage['primary_candidate_ineligible'] != 'continue_eligible_models_as_secondary_keep_fixed_primary'):
        raise Blocked('Missing or inconsistent December 27 cohort authority')
    if coverage.get('c7_failure') and (coverage.get('c7_failure_authority') != C7_CONTINUATION
                                       or c7_continuation(root) != set(coverage['models'])):
        raise Blocked('Missing or inconsistent C7 continuation authority')
    recipient_supply_authority(root)
    return {PRIMARY_FAILURE_AUTHORITY, amendment, continuation, roster, SUPPLY_ADVISORY_AUTHORITY,
            *ROSTER_AND_METHOD_RECORDS}


def build_selections(root, config):
    """Write one selection record per model, and the validation losses that rank the replication candidates."""
    root = Path(root).resolve()
    if set(config) != {"models", "output"}:
        raise ValueError("Freeze selections need the per-model directories and one output directory")
    policy = parse_data(safe_path(root, "config/scientific-spec.yaml").read_bytes())
    if set(config["models"]) != set(policy["coverage"]["models"]):
        raise Blocked("Freeze must account for all roster models")
    if (root/"prereg/frozen.json").exists():
        raise Blocked("The cohort is already frozen; its selections cannot be rebuilt")
    output = (root/config["output"]).resolve()
    if not output.is_relative_to(root):
        raise Blocked("Freeze selections must stay inside the package")
    records = {}
    for model, entry in config["models"].items():
        if set(entry) != {"train_fit", "evaluation"}:
            raise ValueError("Each model needs its train_fit and evaluation directories")
        if _stopped_before_final_fit(root, model):
            continue
        fit_name = f"{entry['train_fit']}/selected.fit.json"
        metrics_name = f"{entry['evaluation']}/behavior_metrics.parquet"
        selection = read_json(safe_path(root, f"{entry['train_fit']}/selection.json"))
        fitted = read_json(safe_path(root, fit_name))
        gate = read_json(safe_path(root, f"{entry['evaluation']}/utility_gate.json"))
        selected = selection["selected_id"]
        if fitted["id"] != selected or set(fitted["fit_splits"]) != {"pilot", "train"}:
            raise Blocked(f"{model}: the selected pilot + train fit is missing or differs from the pilot selection")
        family = _bound_report(root, model, "C2.family", selection)
        utility = _bound_report(root, model, "C2.utility_gate", gate)
        if family["branch_taken"] != fitted["spec"]["family"]:
            raise Blocked(f"{model}: the fitted family differs from the recorded family selection")
        fit_sha = file_hash(root/fit_name)
        scope_path = f"{entry['train_fit']}/fit-scope.json"
        if (fit_sha != gate.get('selected_fit_sha256')
                or file_hash(safe_path(root, scope_path)) != gate.get('fit_scope_sha256')):
            raise Blocked(f"{model}: the utility gate must bind the selected train fit and its scope")
        losses = [row["log_loss"] for row in read_parquet(safe_path(root, metrics_name)) if row["id"] == selected]
        if len(losses) != 1 or not math.isfinite(losses[0]):
            raise Blocked(f"{model}: needs exactly one finite validation log loss for {selected}")
        records[model] = {
            "schema_version": 1, "model": model, "selected_id": selected, "family": fitted["spec"]["family"],
            "noise": fitted["spec"]["noise"]["kind"], "fit": {"path": fit_name, "sha256": fit_sha},
            "utility_gate": utility["decision"], "validation_log_loss": float(losses[0]),
            "metrics": {"path": metrics_name, "sha256": file_hash(root/metrics_name)},
        }
    # Every model is checked before anything is written.
    for model, record in records.items():
        write_json(output/f"{model}.selection.json", record)
    write_json(output/"validation-losses.json", {model: r["validation_log_loss"] for model, r in records.items()})
    return {"status": "SELECTIONS_WRITTEN", "models": records}


def prepare(root, config, *, outcomes=None):
    root = Path(root).resolve()
    required = {'schema_version', 'models', 'inputs', 'def_resolutions'}
    optional = {'run_snapshot', 'gate_reports', 'validation_losses', 'human1',
                'environment_lock', 'prereg_text', 'job3_inputs'}
    if config.get('schema_version') != 2 or not required <= config.keys() or set(config) - required - optional:
        raise ValueError('Cohort snapshot needs the configured models and their input artifacts')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    if set(config['models']) != set(policy['coverage']['models']):
        raise Blocked('Freeze must account for all roster models')
    snapshot_sha = None
    names = set(config['inputs'])
    tracking = [config.get(key) for key in ('human1', 'environment_lock', 'prereg_text')]
    names |= tracking_files(root, [*tracking, *config.get('gate_reports', ())])
    if config.get('run_snapshot'):
        snapshot = read_json(safe_path(root, config['run_snapshot']))
        snapshot_sha = snapshot['snapshot_sha256']
        if digest(snapshot['payload']) != snapshot_sha:
            raise Blocked('Run snapshot hash mismatch')
        names.add(config['run_snapshot'])

    if outcomes is None:
        selection = {'decision': 'UNRESOLVED', 'reason': 'No measured eligibility supplied to snapshot'}
    else:
        loss_path = config.get('validation_losses')
        if not loss_path:
            raise Blocked('Measured eligibility selection needs model validation losses')
        names.add(loss_path)
        selection = cohort(outcomes, policy, read_json(safe_path(root, loss_path)))
    transition = None
    if outcomes is not None:
        authority_names = cohort_authority_bindings(root, policy)
        names.update(authority_names)
        names |= tracking_files(root, [
            "decisions/USER-2026-12-24-label-counterbalancing.yaml",
            "decisions/USER-2026-12-24-model-roster.yaml",
            "decisions/USER-2026-12-24-v2.6-implementation.yaml",
        ])
        methods = policy.get('analysis', {}).get('job2')
        if methods:
            names.add(methods['authority'])
            if methods['pending_study_rules']:
                raise Blocked('Resolve the registered Job 2 study rules before this freeze')
            for model, entry in config['models'].items():
                if selection['models'][model]['status'] != 'ELIGIBLE':
                    continue
                record_name = entry['artifacts'].get('fit_recovery')
                if not record_name:
                    raise Blocked(f'Missing fit recovery binding for {model}')
                recovery = require_fit_recovery(root, record_name, model)
                if recovery['boundary_review']:
                    names.add(recovery['boundary_review']['path'])
                if methods.get('probe_design') == 'frozen_development_targets_v1':
                    names.update(probe_design_bindings(root, model))
                if methods.get('close_call_repair_rule'):
                    names.update(repaired_stimulus_bindings(root, model, entry["artifacts"]))
                if 'exploratory_fixed_chance' in methods:
                    from econ_interp.stage0.stimuli.fixed_chance import freeze_bindings, manifest_path

                    inventory = manifest_path(entry["artifacts"]["pair_input_manifest"])
                    names.update(freeze_bindings(root, inventory, model, methods['exploratory_fixed_chance']))
        if config.get("human1"):
            transition = {
                "inputs": sorted(set(config["inputs"]) | {config["validation_losses"]} | authority_names),
                "gate_reports": sorted(config.get("gate_reports", [])),
                "predecessor": config["human1"], "validation_losses": config["validation_losses"],
            }
        if transition:
            names |= set(transition["inputs"]) | set(transition["gate_reports"]) | {transition["predecessor"]}
    if 'job3_inputs' in config:
        from econ_interp.stage0.stimuli.job3_inputs import freeze_bindings
        from econ_interp.stage0.stimuli.pairs import DIGIT_RULE
        from econ_mechanistic.shared.job4_selection import AUTHORITY as R12

        declarations = config.get('job3_inputs', {})
        if (root/R12).is_file():
            from econ_mechanistic.shared.study_job3 import FREEZE_RULES as methods_record
            if outcomes is not None:
                from econ_mechanistic.shared.study_job3 import user_rule

                pending = ('job3_transfer_pass', 'job3_secondary_multiplicity', 'job3_ev_plus_chance_fit',
                           'job3_whole_line_degradation', 'job3_followup_controls', 'job3_k15')
                if not (root/methods_record).is_file():
                    raise Blocked('Chat A study freeze awaits approval of: '+', '.join(pending))
                recorded = parse_data((root/methods_record).read_bytes())['instructions']
                waiting = [key for key in pending if recorded.get(key, {}).get('decision') != 'approved']
                if waiting:
                    raise Blocked('Chat A study freeze awaits approval of: '+', '.join(waiting))
                for instruction in pending:
                    user_rule(root, methods_record, instruction)
                names.add(methods_record)
            names.update({R12, 'decisions/USER-2026-12-31-four-job-run.yaml',
                          'decisions/USER-2026-12-31-job3-secondary-decision-values.yaml'})
        eligible = {model for model, item in selection.get('models', {}).items() if item['status'] == 'ELIGIBLE'}
        if not eligible <= declarations.keys() or not declarations.keys() <= config['models'].keys():
            raise Blocked('Declare Job 3 freeze inputs for every eligible model')
        minimum = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())['stimuli']['heuristic_diagnostic_min']
        step7 = policy['analysis'].get('step7', {})
        for model in sorted(eligible if outcomes is not None else declarations):
            names.update(freeze_bindings(root, entry=declarations[model], model=model, policy=policy, minimum=minimum))
            if 'whole_line_sites' in step7:
                pool = f'artifacts/job1/{model}/pairs/whole-line'
                record = read_json(safe_path(root, f'{pool}/manifest.json'))
                if ((record.get('model'), record.get('status')) != (model, 'CONSTRUCTED') or
                        record.get('sha256') != file_hash(safe_path(root, f'{pool}/pairs.parquet')) or
                        any(file_hash(safe_path(root, name)) != sha for name, sha in record['inputs'].items())):
                    raise Blocked('K1 pool differs from the bound construction inputs')
                if record.get('digit_rule') != DIGIT_RULE:
                    raise Blocked('Rebuild the whole-line pool: its digit match also fixed the chances')
                names.update((f'{pool}/manifest.json', f'{pool}/pairs.parquet', *record['inputs']))
        names.update(step7[key]['authority'] for key in ('whole_line_sites', 'ev_cell3') if key in step7)
    model_selections = {}
    for model, entry in config['models'].items():
        if set(entry) != {'model_config', 'artifacts'}:
            raise ValueError('Per-model snapshot entry requires model config and artifacts')
        model_config = parse_data(safe_path(root, entry['model_config']).read_bytes())
        if model_config['name'] != model:
            raise Blocked('Model configuration identity mismatch')
        names.add(entry['model_config'])
        artifacts = entry['artifacts']
        ineligible = selection.get('models', {}).get(model, {}).get('status') == 'INELIGIBLE'
        if not ineligible and artifacts.get('pairs'):
            from econ_interp.stage0.stimuli.development_pairs import verify_view, view_paths
            pairs = safe_path(root, artifacts['pairs'])
            if view_paths(pairs)[0].is_file():
                manifest, data, _ = verify_view(pairs, model, source_hash=file_hash(pairs))
                names.update(str(path.relative_to(root)) for path in (manifest, data))
        for kind, name in artifacts.items():
            if ineligible or kind in {'behavior_report', 'power'}:
                names |= tracking_files(root, [name])
            else:
                names.add(name)
        if not ineligible and 'model_selection' in artifacts and artifacts['model_selection'] in names:
            selected = read_json(safe_path(root, artifacts['model_selection']))
            if selected['model'] != model or (snapshot_sha and selected.get('snapshot_sha256') != snapshot_sha):
                raise Blocked('Model selection identity mismatch')
            model_selections[model] = selected

    selections = {'eligibility': selection, 'models': model_selections,
                  'def_resolutions': config['def_resolutions']}
    return write_candidate(root, version=2, names=names, selections=selections,
                           prereg_text=config.get('prereg_text'), snapshot_sha256=snapshot_sha,
                           **({"transition": transition} if transition else {}))


def require_fit_recovery(root, name, model):
    report = read_json(safe_path(root, name))
    if (report.get('decision') != 'PASS' or report.get('model') != model
            or report.get('spec_sha256') != file_hash(safe_path(root, 'config/scientific-spec.yaml'))
            or not report.get('fit_recovery') or not report.get('observed_boundaries')):
        raise Blocked(f'Fit recovery or boundary review is unresolved for {model}')
    for path, binding in report['observed_boundaries'].items():
        if file_hash(safe_path(root, path)) != binding['sha256']:
            raise Blocked(f'Stale fit review: {path}')
    review = report.get('boundary_review')
    if review and file_hash(safe_path(root, review['path'])) != review['sha256']:
        raise Blocked('Stale boundary identifiability approval')
    return report


def probe_design_bindings(root, model):
    name = f'artifacts/job1/{model}/probe-inputs/probe-design.json'
    design = read_json(safe_path(root, name))
    if design.get('model') != model or design.get('schema_version') != 1:
        raise Blocked('Probe design is for a different model or schema')
    source = design['inputs']
    return [name, *(design[k] for k in ('rows', 'analysis_clusters', 'fitted', 'geometry_draws')), *source]


def repaired_stimulus_bindings(root, model, artifacts):
    repair_name = artifacts['close_call_repair']
    input_name = artifacts['pair_input_manifest']
    repair = read_json(safe_path(root, repair_name))
    inputs = read_json(safe_path(root, input_name))
    pair_binding = inputs['close_call_repair']
    if (repair['model'] != model or inputs['model'] != model or pair_binding['path'] != repair_name
            or pair_binding['sha256'] != file_hash(root/repair_name)
            or repair['stimuli'] != str(Path(repair_name).parent/'stimuli')
            or repair['swapped_stimuli'] != str(Path(repair_name).parent/'stimuli-label-swap')):
        raise Blocked(f'Pair inputs do not bind the repaired stimulus design for {model}')
    names = [repair_name, input_name]
    for key, folder_key in (('stimuli', 'stimuli'), ('supplement', 'swapped_stimuli')):
        folder = repair[folder_key]
        name = folder+'/design_manifest.json'
        location = safe_path(root, name)
        if (file_hash(location) != inputs['inputs_sha256'][key]
                or file_hash(location) != repair['manifests'][Path(folder).name]):
            raise Blocked(f'Repaired stimulus manifest changed for {model}')
        names.append(name)
        for relative, checksum in read_json(location)['files'].items():
            path = f'{folder}/{relative}'
            if file_hash(safe_path(root, path)) != checksum:
                raise Blocked(f'Repaired stimulus file changed: {path}')
            names.append(path)
    for name, expected in inputs.get('files', {}).items():
        path = str(Path(input_name).parent/name)
        if file_hash(safe_path(root, path)) != expected:
            raise Blocked(f'Frozen pair input changed: {path}')
        names.append(path)
    return names


def prepare_cli(root, config):
    reports = config.get("gate_reports")
    losses = config.get("validation_losses")
    if not reports and not losses:
        return prepare(root, config)
    if not reports or not losses or not config.get("human1"):
        raise Blocked("Measured cohort freeze requires gate reports, validation losses and HUMAN-1")
    active, provenance, missing = [], [], []
    evidence_by_report = {
        f"reports/gates/{model}.{gate}.json": f"reports/{model}./{gate}.evidence.json"
        for model in config["models"] for gate in
        ("C2.valid_mass", "C2.family", "C2.coherence", "C2.certainty", "C2.utility_gate",
         "C2.mixture", "C3", "C3.confounds", "C7")}
    for name in reports:
        if name in evidence_by_report and not (root/name).is_file():
            missing.append(name)
            continue
        chosen, bindings = resolve_report(root, name)
        active.append(chosen)
        provenance.extend(bindings)
    outcomes = [read_json(safe_path(root, name)) for name in active]
    applicable = set(config["inputs"]) - {evidence_by_report[name] for name in missing}
    resolved = {**config, "gate_reports": active, "inputs": sorted(applicable | set(provenance))}
    try:
        return prepare(root, resolved, outcomes=[report for report in outcomes if report["model"] is not None])
    except Blocked as exc:
        if missing:
            raise Blocked(f'{exc}. Gate reports absent: {", ".join(missing)}') from exc
        raise


def finalize(root, *, run_directory=None, run_id=None):
    from econ_interp.stage0.freeze import finalize as publish_snapshot
    from econ_interp.shared.reports.gate_report import GateReport
    from econ_mechanistic.shared.policy import _validate_branches, produce_transition, validate_transition

    root = Path(root).resolve()
    manifest = read_json(safe_path(root, "prereg/frozen_candidate.json"))
    binding = manifest.get("transition")
    if binding is None:
        return publish_snapshot(root)
    policy = parse_data(safe_path(root, "config/scientific-spec.yaml").read_bytes())
    reports = [GateReport.model_validate(read_json(safe_path(root, name))) for name in binding["gate_reports"]]
    evaluation = manifest["selections"]["eligibility"]
    predecessor = read_json(safe_path(root, binding["predecessor"]))
    validate_transition(root, predecessor, gate="HUMAN-1", model=None)
    record = {
        "inputs": {name: file_hash(safe_path(root, name)) for name in binding["inputs"]},
        "gate_reports": {name: manifest["files"][name] for name in binding["gate_reports"]},
        "validation_losses": binding["validation_losses"], "evaluation": evaluation,
        "decision": evaluation["decision"],
    }
    _validate_branches(root, record, reports, policy, "HUMAN-2", None, freeze_manifest=manifest)
    result = publish_snapshot(root)
    return {**result, **produce_transition(
        root, gate="HUMAN-2", model=None, inputs=binding["inputs"], outputs=["prereg/frozen.json"],
        gate_reports=binding["gate_reports"], evaluation=evaluation,
        run_directory=run_directory or root/"reports/analytical-runs/cohort-freeze",
        run_id=run_id or "cohort-freeze-"+result["sha256"][:16],
        predecessor=binding["predecessor"], validation_losses=binding["validation_losses"],
        snapshot_sha256=manifest.get("snapshot_sha256"),
    )}
