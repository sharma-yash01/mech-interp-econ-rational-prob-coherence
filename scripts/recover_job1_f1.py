#!/usr/bin/env python3
"""Run D74 F1 or prepare probe inputs from the saved Job 1 evidence."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, c7_continuation, execution_scope, no_go
from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json
from econ_interp.shared.storage import single_writer
from econ_interp.stage0.behavior import recovery_f1
from econ_interp.stage0.cohort_freeze import require_fit_recovery
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.gate_scope import bound_gate, resolve_report
from econ_interp.stage0.stimuli import probe_inputs, probe_selections


def verify_previous(root, model):
    """Verify the saved scientific prerequisites directly, without launching earlier steps."""
    if (root/'prereg/frozen.json').exists() or (root/f'prereg/expansion/{model}.json').exists():
        raise Blocked('F1 pre-freeze actions require an unfrozen checkout')
    for gate in ('C3', 'C3.confounds', 'C7'):
        name, _ = resolve_report(root, f'reports/gates/{model}.{gate}.json')
        report, _ = bound_gate(root, model, gate, report_name=name)
        if report.decision != 'PASS' and not (
                gate == 'C7' and report.decision == 'FAIL' and model in c7_continuation(root)):
            raise Blocked(f'F1 continuation requires a resolved {gate} outcome for {model}')
    job = f'artifacts/job1/{model}'
    pair_manifest = read_json(safe_path(root, job+'/pair-inputs/inputs.json'))
    selected_pilot = read_json(safe_path(root, job+'/pilot-fit/selected.fit.json'))
    if (pair_manifest['model'] != model or pair_manifest['status'] != 'INPUTS_CONSTRUCTED'
            or pair_manifest['inputs_sha256']['fit'] != digest(selected_pilot)):
        raise Blocked('Saved Job 1 pair inputs do not bind the saved fit')
    for name in ('pairs/pairs.parquet', 'pairs/clusters.json', 'power/power.json'):
        safe_path(root, f'{job}/{name}')
    scope = read_json(safe_path(root, job+'/train-fit/fit-scope.json'))
    if scope['model'] != model or any(file_hash(safe_path(root, f'{job}/train-fit/{name}')) != sha
                                      for name, sha in scope['files'].items()):
        raise Blocked('Saved pilot-plus-train fit evidence changed')


def probe_plan(root, model, config):
    path = f'artifacts/job1/{model}/fit-recovery.json'
    report = require_fit_recovery(root, path, model)
    if report.get('method') != 'D74_F1' or any(file_hash(safe_path(root, name)) != sha
                                             for name, sha in report['inputs'].items()):
        raise Blocked('Probe inputs require current F1 recovery evidence')
    probe_selections.selections(root, config)
    prepared = probe_inputs.prepare(root, probe_selections.inputs_config(config))
    operator = parse_data(safe_path(root, f'job2-config/operator/{model}.yaml').read_bytes())
    settings = probe_selections.inputs_config(config)
    storage = probe_selections.planned_archive(root, prepared['design'], settings['model_config'], operator['archive'])
    print('Planned Step 6 archive', canonical(storage).decode(), flush=True)
    write_json(root/settings['output']/'archive-plan.json', storage)
    return {'status': 'PROBE_INPUTS_WRITTEN', 'probe': prepared, 'estimate': storage}


def run(root, action, model):
    authority = parse_data(safe_path(root, recovery_f1.AUTHORITY).read_bytes())
    if model not in authority['instructions']['D74_fit_recovery']['models']:
        raise Blocked('F1 covers the three authorized Job 2 models')
    with execution_scope('behavior.recovery', model):
        no_go(root)
        verify_previous(root, model)
        job = (root/f'artifacts/job1/{model}').resolve()
        if not job.is_relative_to(root/'artifacts/job1'):
            raise Blocked('Recovery output must stay in its own checkout')
        with single_writer(job/'recovery-f1.lock'):
            if action == 'probe-inputs':
                config = parse_data(safe_path(root, f'job1-config/{model}/probe.yaml').read_bytes())
                return probe_plan(root, model, config)
            config = parse_data(safe_path(root, f'job1-config/{model}/fit-recovery.yaml').read_bytes())
            gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
            return recovery_f1.run(root, config, gates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('recovery', 'probe-inputs'))
    parser.add_argument('model')
    args = parser.parse_args()
    try:
        value = run(ROOT, args.action, args.model)
    except Blocked as exc:
        print(f'BLOCKED {exc}', file=sys.stderr)
        raise SystemExit(2)
    if args.action == 'recovery':
        print(canonical({key: value[key] for key in ('model', 'decision', 'boundary_review_status',
                                                    'observed_boundaries_sha256', 'blocking_failures')}).decode())
        print('64-point family-selection check', value['family_selection']['status'])
        if value['decision'] != 'PASS':
            raise SystemExit(3)
    else:
        print(canonical(value).decode())
