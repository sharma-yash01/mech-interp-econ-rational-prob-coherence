"""Prepare locally; launch the complete production roster one eligible phase at a time."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from y1.config import load
from y1.sweep import Sweep, jobs, inspect, execute, preflight, resolve_models
from y1.guards import Blocked
from y1.io import write_json
from y1.capture_config import CAPTURE_MODES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'check', 'resolve-models', 'preflight', 'collect'])
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--config', default='config/experiment/full-sweep.yaml')
    p.add_argument('--phase', choices=['pilot-inference', 'profile-inference', 'train-validation-inference'])
    p.add_argument('--output', type=Path)
    p.add_argument('--capture', choices=CAPTURE_MODES,
                   help='Central capture policy for every job; default from y1.capture_config')
    p.add_argument('--target', action='store_true', help='check: include target lock and phase eligibility; no model forwards')
    p.add_argument('--offline', action='store_true', help='Resolve tokenizer metadata only from the local HF cache')
    p.add_argument('--leading-space', choices=['true', 'false'])
    a = p.parse_args()
    if a.target and a.action != 'check': p.error('--target requires check')
    if a.action in {'collect', 'preflight'} and not a.phase: p.error(a.action+' requires an explicit --phase; never crosses stage gates')
    if a.action == 'resolve-models' and a.leading_space is None: p.error('resolve-models requires explicit --leading-space')
    if a.action != 'resolve-models' and (a.offline or a.leading_space is not None): p.error('Metadata flags require resolve-models')
    try:
        sweep = load(a.root/a.config, Sweep)
        if a.capture is not None:
            sweep = Sweep.model_validate({**sweep.model_dump(), 'capture': a.capture})
        if a.action == 'plan':
            expanded = jobs(a.root, sweep, a.phase)
            result = {'status': 'PLAN_ONLY', 'scope': sweep.scope, 'job_count': len(expanded),
                      'jobs': [{**j, 'run': j['run'].model_dump()} for j in expanded]}
        elif a.action == 'check': result = inspect(a.root, sweep, a.phase, target=a.target)
        elif a.action == 'resolve-models': result = resolve_models(a.root, sweep, leading_space=a.leading_space == 'true', offline=a.offline)
        elif a.action == 'preflight': result = preflight(a.root, sweep, a.phase)
        else: result = execute(a.root, sweep, a.phase)
    except (Blocked, ValueError, OSError, KeyError) as exc:
        result = {'status': 'BLOCKED', 'reason': str(exc)}
    if a.output: write_json(a.output, result)
    print(json.dumps(result, indent=2))
    return 2 if result['status'] == 'BLOCKED' else 0


if __name__ == '__main__': raise SystemExit(main())
