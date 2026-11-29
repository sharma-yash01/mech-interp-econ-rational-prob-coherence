# Wiring: Operator entrypoint for y1.sweep and storage planning/recovery; resolves configs and
# runs one explicitly eligible phase.
"""Prepare locally; launch the complete production roster one eligible phase at a time."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from y1.config import load
from y1.sweep import Sweep, jobs, inspect, execute, preflight, resolve_models
from y1.guards import Blocked
from y1.checkpoint import control_json as write_json
from y1.capture_config import CAPTURE_MODES
from y1.fleet_cli import ACTIONS,add_arguments,dispatch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['plan', 'check', 'resolve-models', 'preflight', 'collect', 'storage-policy', 'materialize', 'estimate-storage','checkpoint','checkpoint-status','checkpoint-and-stop','restore',*ACTIONS])
    add_arguments(p)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--config', default='config/experiment/full-sweep.yaml')
    p.add_argument('--phase', choices=['pilot-inference', 'profile-inference', 'train-validation-inference'])
    p.add_argument('--output', type=Path)
    p.add_argument('--manifest', type=Path, help='materialize: downloaded model marker or handoff JSON')
    p.add_argument('--destination', help='Checkpoint URI, filesystem directory, or empty restore directory')
    p.add_argument('--checkpoint', help='Explicit checkpoint pointer JSON or version-bound S3 manifest')
    p.add_argument('--from-run', type=Path, help='Stopped retained EBS or Lambda run root')
    p.add_argument('--checkpoint-config', type=Path, help='Explicit v2.3 controls and acceptance evidence')
    p.add_argument('--storage-env', action='store_true', help='Resolve exact-chunk storage and S3 destination from Y1_STORAGE_* / Y1_S3_* environment arguments')
    p.add_argument('--capture', choices=CAPTURE_MODES,
                   help='Central capture policy for every job; default from y1.capture_config')
    p.add_argument('--target', action='store_true', help='check: include target lock and phase eligibility; no model forwards')
    p.add_argument('--offline', action='store_true', help='Resolve tokenizer metadata only from the local HF cache')
    p.add_argument('--leading-space', choices=['true', 'false'])
    a = p.parse_args()
    if a.parallel and a.action!='collect':p.error('--parallel selects fleet collection; use fleet-plan to prepare a parallel plan')
    if a.gpus is not None and (a.action not in {'collect','fleet-plan','fleet-agent'} or a.action=='collect' and not a.parallel):
        p.error('--gpus requires collect --parallel, fleet-plan or fleet-agent')
    if a.target and a.action != 'check': p.error('--target requires check')
    if a.action in {'collect', 'preflight', 'estimate-storage'} and not a.phase: p.error(a.action+' requires an explicit --phase; never crosses stage gates')
    if a.action == 'resolve-models' and a.leading_space is None: p.error('resolve-models requires explicit --leading-space')
    if a.action != 'resolve-models' and (a.offline or a.leading_space is not None): p.error('Metadata flags require resolve-models')
    if a.action=='materialize' and (a.manifest is None or a.destination is None): p.error('materialize requires --manifest and --destination')
    if a.action not in {'materialize','checkpoint','checkpoint-and-stop','restore'} and (a.manifest or a.destination): p.error('Recovery flags require materialize')
    try:
        from y1.checkpoint_cli import recovery_dispatch, execution_context
        if a.action in {'checkpoint','checkpoint-and-stop','checkpoint-status','restore'}:
            result=recovery_dispatch(a)
            if a.output: write_json(a.output,result)
            print(json.dumps(result,indent=2))
            return 0
        sweep = load(a.root/a.config, Sweep)
        if a.capture is not None:
            sweep = Sweep.model_validate({**sweep.model_dump(), 'capture': a.capture})
        if a.storage_env or __import__('os').environ.get('Y1_STORAGE_BACKEND'):
            from y1.storage import policy_from_env
            sweep=Sweep.model_validate({**sweep.model_dump(),'storage':policy_from_env().model_dump()})
        if a.action in ACTIONS or a.action=='collect' and a.parallel:
            with execution_context(a): result=dispatch(a,sweep)
        elif a.action == 'storage-policy':
            if sweep.storage is None: raise ValueError('Specify --storage-env or storage in the sweep configuration')
            result={'status':'POLICY_RESOLVED','storage':sweep.storage.resolved()}
        elif a.action == 'estimate-storage':
            from y1.storage_estimate import estimate_sweep
            result=estimate_sweep(a.root,sweep,a.phase)
        elif a.action == 'materialize':
            from y1.storage_handoff import materialize_handoff
            from y1.sweep import inside
            result=materialize_handoff(a.manifest,inside(a.root,str(a.destination)))
        elif a.action == 'plan':
            expanded = jobs(a.root, sweep, a.phase)
            result = {'status': 'PLAN_ONLY', 'scope': sweep.scope, 'job_count': len(expanded),
                      'jobs': [{**j, 'run': j['run'].model_dump()} for j in expanded]}
        elif a.action == 'check': result = inspect(a.root, sweep, a.phase, target=a.target)
        elif a.action == 'resolve-models': result = resolve_models(a.root, sweep, leading_space=a.leading_space == 'true', offline=a.offline)
        elif a.action == 'preflight': result = preflight(a.root, sweep, a.phase)
        else:
            with execution_context(a): result = execute(a.root, sweep, a.phase)
    except TimeoutError as exc:
        result={'status':'TIMEOUT','reason':str(exc)}
    except (Blocked, ValueError, OSError, KeyError, RuntimeError) as exc:
        result = {'status': 'BLOCKED', 'reason': str(exc)}
    if a.output: write_json(a.output, result)
    print(json.dumps(result, indent=2))
    from y1.config import PARALLEL_EXIT_CODES
    return PARALLEL_EXIT_CODES.get(result['status'],0)


if __name__ == '__main__': raise SystemExit(main())
