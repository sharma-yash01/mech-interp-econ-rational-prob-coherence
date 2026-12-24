# Wiring: Operator entrypoint for econ_interp.shared.sweep and storage planning/recovery; resolves configs and
# runs one explicitly eligible phase.
"""Prepare locally; launch the complete production roster one eligible phase at a time."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.config import load
from econ_interp.shared.sweep import Sweep, jobs, inspect, execute, preflight, resolve_models
from econ_interp.shared.guards import Blocked
from econ_interp.shared.checkpoint import control_json as write_json
from econ_interp.shared.fleet_cli import ACTIONS,dispatch


def main():
    from econ_interp.shared.sweep_arguments import parser
    p = parser()
    a = p.parse_args()
    if a.parallel and a.action!='collect':p.error('--parallel selects fleet collection; use fleet-plan to prepare a parallel plan')
    if a.gpus is not None and (a.action not in {'collect','fleet-plan','fleet-agent'} or a.action=='collect' and not a.parallel):
        p.error('--gpus requires collect --parallel, fleet-plan or fleet-agent')
    if a.target and a.action != 'check': p.error('--target requires check')
    if a.apparatus_only and (a.action != 'check' or not a.target or not a.phase):
        p.error('--apparatus-only requires check --target and an explicit phase')
    if a.action in {'collect', 'preflight', 'estimate-storage'} and not a.phase: p.error(a.action+' requires an explicit --phase; never crosses stage gates')
    if a.action == 'resolve-models' and a.leading_space is None: p.error('resolve-models requires explicit --leading-space')
    if a.action != 'resolve-models' and (a.offline or a.leading_space is not None): p.error('Metadata flags require resolve-models')
    if a.action=='materialize' and (a.manifest is None or a.destination is None): p.error('materialize requires --manifest and --destination')
    if a.action not in {'materialize','checkpoint','checkpoint-and-stop','restore'} and (a.manifest or a.destination): p.error('Recovery flags require materialize')
    try:
        from econ_interp.shared.checkpoint_cli import recovery_dispatch, execution_context
        if a.action in {'checkpoint','checkpoint-and-stop','checkpoint-status','restore'}:
            result=recovery_dispatch(a)
            if a.output: write_json(a.output,result)
            print(json.dumps(result,indent=2))
            return 0
        sweep = load(a.root/a.config, Sweep)
        if a.capture is not None:
            sweep = Sweep.model_validate({**sweep.model_dump(), 'capture': a.capture})
        if a.storage_env or __import__('os').environ.get('Y1_STORAGE_BACKEND'):
            from econ_interp.shared.storage import policy_from_env
            sweep=Sweep.model_validate({**sweep.model_dump(),'storage':policy_from_env().model_dump()})
        if a.action in ACTIONS or a.action=='collect' and a.parallel:
            with execution_context(a, sweep): result=dispatch(a,sweep)
        elif a.action == 'storage-policy':
            if sweep.storage is None: raise ValueError('Specify --storage-env or storage in the sweep configuration')
            result={'status':'POLICY_RESOLVED','storage':sweep.storage.resolved()}
        elif a.action == 'estimate-storage':
            from econ_interp.shared.storage_estimate import estimate_sweep
            result=estimate_sweep(a.root,sweep,a.phase)
        elif a.action == 'materialize':
            from econ_interp.shared.storage_handoff import materialize_handoff
            from econ_interp.shared.sweep import inside
            result=materialize_handoff(a.manifest,inside(a.root,str(a.destination)))
        elif a.action == 'plan':
            expanded = jobs(a.root, sweep, a.phase)
            result = {'status': 'PLAN_ONLY', 'scope': sweep.scope, 'job_count': len(expanded),
                      'jobs': [{**j, 'run': j['run'].model_dump()} for j in expanded]}
        elif a.action == 'check':
            result = inspect(a.root, sweep, a.phase, target=a.target, apparatus_only=a.apparatus_only)
        elif a.action == 'resolve-models': result = resolve_models(a.root, sweep, leading_space=a.leading_space == 'true', offline=a.offline)
        elif a.action == 'preflight': result = preflight(a.root, sweep, a.phase)
        else:
            with execution_context(a, sweep): result = execute(a.root, sweep, a.phase)
    except TimeoutError as exc:
        result={'status':'TIMEOUT','reason':str(exc)}
    except (Blocked, ValueError, OSError, KeyError, RuntimeError) as exc:
        result = {'status': 'BLOCKED', 'reason': str(exc)}
    if a.output: write_json(a.output, result)
    print(json.dumps(result, indent=2))
    from econ_interp.shared.config import PARALLEL_EXIT_CODES
    return PARALLEL_EXIT_CODES.get(result['status'],0)


if __name__ == '__main__': raise SystemExit(main())
