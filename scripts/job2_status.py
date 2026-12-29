#!/usr/bin/env python3
"""List the recorded Job 2 dispositions and evidence paths for the approved roster."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, frozen
from econ_interp.shared.io import read_json
from econ_interp.shared.paths import package_root
from econ_interp.stage0.expansion_freeze import ROSTER
from econ_mechanistic.shared.job2_configs import roster as job2_roster
from econ_mechanistic.shared.pre_freeze import NAME
from econ_mechanistic.shared.study_job2 import expansion_handoff


def status(root):
    roster = parse_data((root/ROSTER).read_bytes())['instructions']
    cohort, _ = job2_roster(root)
    core = {}
    core_issue = None
    try:
        if frozen(root):
            core = read_json(root/'prereg/frozen.json')['selections']['eligibility']['models']
    except (Blocked, KeyError, ValueError) as exc:
        core_issue = str(exc)
    rows = []
    for role, names in (('core', roster['core_six']), ('expansion', roster['expansion_causal_if_gates_pass']),
                        ('behavior_only', roster['expansion_behavior_only'])):
        for name in names:
            model = name if role == 'core' else 'exploratory-'+name
            row = {'model': model, 'role': 'job2_cohort' if model in cohort else role,
                   'eligibility': 'PENDING', 'job2': 'PENDING'}
            try:
                if model in core:
                    row.update(eligibility=core[model]['status'], reason=core[model].get('reason'),
                               causal_headline=core[model].get('causal_headline'))
                elif core_issue and (role == 'core' or model in cohort):
                    row.update(eligibility='UNVERIFIED', reason=core_issue)
                elif (role == 'behavior_only' and model not in cohort) or name == 'llama-3.1-8b-instruct':
                    row.update(eligibility='BEHAVIOR_ONLY', job2='EXCLUDED')
                elif role == 'expansion' and model not in cohort:
                    path = f'prereg/expansion/{model}.json'
                    if (root/path).is_file():
                        eligibility = expansion_handoff(root, path, model)['eligibility']
                        row.update(eligibility=eligibility['status'], reason=eligibility.get('reason'))
            except (Blocked, ValueError, KeyError) as exc:
                row.update(eligibility='UNVERIFIED', reason=str(exc))
            if row['eligibility'] in {'INELIGIBLE', 'BEHAVIOR_ONLY'}:
                row['job2'] = 'EXCLUDED'
            gate_directory = root/'reports/gates'
            row['gates'] = {gate: read_json(gate_directory/f'{model}.{gate}.json')['decision']
                            for gate in ('C2.valid_mass', 'C2.coherence', 'C3', 'C7', 'C2.localization', 'C2.routing')
                            if (gate_directory/f'{model}.{gate}.json').is_file()}
            stage = root/f'decisions/HUMAN-3.{model}.json'
            if row['eligibility'] == 'ELIGIBLE' and stage.is_file():
                from econ_mechanistic.shared.policy import validate_transition
                try:
                    selection = validate_transition(root, read_json(stage), gate='HUMAN-3', model=model, allow_terminal=True)
                    row['job2'] = selection['evaluation']['branch']
                    row['sites_receipt'] = sorted(selection['outputs'])
                except (Blocked, ValueError, KeyError) as exc:
                    row.update(job2='UNVERIFIED', reason=str(exc))
            row['stops'] = [str(path.relative_to(root)) for path in sorted((root/'decisions').glob(f'NOGO-*.{model}.yaml'))]
            row['probe_reports'] = [str(path.relative_to(root)) for path in
                                    sorted((root/f'artifacts/job2/{model}').glob('**/step06.json')) if NAME not in path.parts]
            early = root/f'artifacts/job2/{model}'/NAME
            row['exploratory_pre_freeze'] = {f'step{step:02d}': (value.get('result') or value)['decision'] for step in (4, 5, 6)
                                             if (early/f'step{step:02d}.json').is_file()
                                             for value in [read_json(early/f'step{step:02d}.json')]}
            row['archive_restore_receipts'] = [str(path.relative_to(root)) for path in
                                               sorted((root/f'artifacts/job2/{model}').glob('**/archive-restore.json'))]
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    rows = status(package_root())
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print('| Model | Role | Eligibility | Job 2 |')
        print('| --- | --- | --- | --- |')
        for row in rows:
            print(f"| {row['model']} | {row['role']} | {row['eligibility']} | {row['job2']} |")
