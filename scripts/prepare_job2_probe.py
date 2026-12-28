#!/usr/bin/env python3
"""Prepare the prespecified Step 6 inputs before finalizing a model's freeze.

--action selections writes the validation masks, behavioral intervals and
number-geometry draws; --action inputs assembles the probe rows and design;
--action all runs both in order. --action plan-archive prints and logs the
Step 6 archive size from the bound probe rows, before any capture.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import write_json
from econ_interp.shared.paths import package_root
from econ_interp.stage0.stimuli import probe_selections
from econ_interp.stage0.stimuli.probe_inputs import prepare


def run(root, config, action, operator=None):
    if action == 'plan-archive':
        if operator is None:
            raise ValueError('plan-archive needs --operator with the archive settings')
        settings = probe_selections.inputs_config(config)
        plan = probe_selections.planned_archive(root, f"{settings['output']}/probe-design.json",
                                                settings['model_config'], operator['archive'])
        print('Planned Step 6 archive:', json.dumps(plan), flush=True)
        write_json(Path(root)/settings['output']/'archive-plan.json', plan)
        return plan
    result = {}
    if action in {'selections', 'all'}:
        result['selections'] = probe_selections.selections(root, config)
    if action in {'inputs', 'all'}:
        result['inputs'] = prepare(root, probe_selections.inputs_config(config))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--action', choices=['selections', 'inputs', 'all', 'plan-archive'], default='all')
    parser.add_argument('--operator', type=Path, help='Per-model Job 2 operator YAML (plan-archive only)')
    args = parser.parse_args()
    operator = parse_data(args.operator.read_bytes()) if args.operator else None
    try:
        value = run(package_root(), parse_data(args.config.read_bytes()), args.action, operator)
    except Blocked as exc:
        print(json.dumps({'status': 'BLOCKED', 'reason': str(exc)}, indent=2))
        raise SystemExit(2)
    print(json.dumps(value, indent=2))
