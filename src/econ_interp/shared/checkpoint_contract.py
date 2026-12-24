"""Dependency and launch contracts for portable collection recovery."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3

from econ_interp.shared.io import digest, file_hash, read_json

CONTRACT = 'recovery-contract/launch.json'


def launch_arguments(command, root):
    from econ_interp.shared.sweep_arguments import parser
    positions = [i for i, arg in enumerate(command) if Path(arg).name == 'run_sweep.py']
    if len(positions) != 1:
        raise ValueError('Recovery requires an explicit run_sweep.py relaunch command')
    args = [str(arg).replace('{root}', str(root)) for arg in command[positions[0]+1:]]
    try:
        return parser().parse_args(args)
    except SystemExit as exc:
        raise ValueError('Invalid saved relaunch arguments') from exc


def relative(root, path):
    from econ_interp.shared.checkpoint import checked_path
    root = Path(root).resolve()
    path = Path(path)
    path = path if path.is_absolute() else root/path
    name = str(path.absolute().relative_to(root))
    checked_path(root, name)
    return name


def launch_identity(root, args, sweep, phase, *, legacy=None):
    """Bind numerical work independently of GPU placement for elastic plans."""
    plan = read_json(Path(root)/args.fleet_plan) if args.fleet_plan else None
    if plan and (plan['plan_sha256'] != digest(plan['identity']) or plan['phase'] != phase):
        raise ValueError('Invalid relaunch fleet plan')
    fleet_role = args.action == 'fleet-agent' or args.action == 'collect' and args.parallel
    elastic = plan.get('schema_version') == 2 if plan else fleet_role and legacy is not True
    ignored = {'root', 'endpoint', 'host', 'port', 'owner', 'checkpoint_config', 'output',
               'config', 'capture', 'storage_env', 'fleet_plan'}
    if elastic:
        ignored.add('gpus')
    value = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k not in ignored}
    value['phase'] = args.phase or phase
    if value['phase'] != phase:
        raise ValueError('Relaunch phase differs from checkpoint')
    if fleet_role and not elastic:
        from econ_interp.shared.fleet_cli import discover_devices
        count = len(discover_devices())
        requested = args.gpus if args.gpus is not None else count
        if not 0 < requested <= count:
            raise ValueError('Relaunch GPU capacity is unavailable')
        value['host_gpu_count'] = requested
        value['gpus'] = requested
        if plan and args.gpus is not None and args.action == 'collect' and args.gpus != plan['gpus']:
            raise ValueError('Launch changes saved fleet capacity')
    return {'arguments': value, 'sweep': plan['identity']['sweep'] if plan else sweep.model_dump(),
            'fleet_plan_sha256': plan['plan_sha256'] if plan else None}


def bind_launch(root, cfg, args, sweep, *, resolved_legacy=False):
    from econ_interp.shared.checkpoint import control_json
    from econ_interp.shared.config import load
    from econ_interp.shared.sweep import Sweep
    root = Path(root).resolve()
    path = root/CONTRACT
    expected = launch_arguments(cfg.relaunch, root)
    if expected.action not in {'collect', 'fleet-coordinator', 'fleet-agent'}:
        raise ValueError('Checkpoint relaunch must resume collection or a fleet role')
    if args.action != expected.action:
        # Local fleet children inherit the parent's bound launch and immutable plan.
        if args.action not in {'fleet-worker', 'fleet-agent', 'fleet-coordinator', 'sync-only'} or not path.exists():
            raise ValueError('Process role has no bound checkpoint launch')
        validate_bound_files(root, read_json(path))
        return
    saved_sweep = sweep if resolved_legacy else load(root/expected.config, Sweep)
    if expected.capture is not None:
        saved_sweep = Sweep.model_validate({**saved_sweep.model_dump(), 'capture': expected.capture})
    if not resolved_legacy and (expected.storage_env or os.environ.get('Y1_STORAGE_BACKEND')):
        from econ_interp.shared.storage import policy_from_env
        saved_sweep = Sweep.model_validate({**saved_sweep.model_dump(), 'storage': policy_from_env().model_dump()})
    prior = read_json(path) if path.exists() else None
    legacy = resolved_legacy or (prior is not None and prior.get("schema_version") == 1)
    if prior and prior.get("fleet_plan"):
        args.fleet_plan = Path(prior["fleet_plan"])
        expected.fleet_plan = args.fleet_plan
    actual = launch_identity(root, args, sweep, cfg.phase, legacy=legacy)
    declared = launch_identity(root, expected, saved_sweep, cfg.phase, legacy=legacy)
    if actual != declared:
        raise ValueError('Effective launch differs from configured recovery relaunch')
    elastic = (args.fleet_plan and read_json(root/args.fleet_plan).get("schema_version") == 2
               or not legacy and args.fleet_plan is None and (args.action == "fleet-agent" or args.action == "collect" and args.parallel))
    value = {'schema_version': 2 if elastic else 1, 'identity': actual,
             'config_path': relative(root, args.config),
             'fleet_plan': relative(root, args.fleet_plan) if args.fleet_plan else None}
    if path.exists():
        old = read_json(path)
        if old['identity'] != value['identity']:
            raise ValueError('Restored launch changes saved scientific configuration or topology')
        validate_bound_files(root, old)
        return
    value['input_files'] = input_files(root, Sweep.model_validate(actual['sweep']), cfg.phase)
    value['capture_remote_bound'] = 0
    if args.fleet_plan:
        value['capture_remote_bound'] = (read_json(Path(root)/args.fleet_plan).get('capacity') or {}).get('raw_fallback_bytes', 0)
    if sweep.storage and sweep.storage.remote and sweep.capture != 'off' and not args.fleet_plan:
        from econ_interp.shared.storage_estimate import estimate_sweep
        estimate = estimate_sweep(root, sweep, cfg.phase)
        value['capture_remote_bound'] = sum(row[k]['raw_required_bytes'] for row in estimate['models']
            for k in ('independent', 'joint_context_upper_bound'))
    control_json(path, value)


def input_files(root, sweep, phase):
    from econ_interp.shared.sweep import jobs
    from econ_interp.shared.checkpoint import checked_path
    required = {sweep.study_design, sweep.run_template, sweep.runtime_profile, 'config/gates.yaml'}
    for job in jobs(root, sweep, phase):
        run = job['run']
        required.update((run.model_config_path, job['joint_policy']))
        if run.split_manifest: required.add(run.split_manifest)
        manifest_name = str(Path(run.stimuli_path)/'design_manifest.json')
        required.add(manifest_name)
        manifest = read_json(checked_path(root, manifest_name))
        required.update(str(Path(run.stimuli_path)/name) for name in manifest['files']
                        if name not in {'construction_acceptance.json', 'exploratory_construction.json'})
    return {name: file_hash(checked_path(root, name)) for name in sorted(required)}


def validate_bound_files(root, contract):
    from econ_interp.shared.checkpoint import checked_path
    for name, sha in contract['input_files'].items():
        if file_hash(checked_path(root, name)) != sha:
            raise ValueError('Saved phase input/configuration changed: '+name)


def adopt_launch(root, cfg, command, original_root=None):
    """Bind a stopped legacy run only through its explicit accepted relaunch."""
    from econ_interp.shared.config import load
    from econ_interp.shared.sweep import Sweep
    command = [arg.replace(original_root, str(root)) if original_root else arg for arg in command]
    args = launch_arguments(command, root)
    args.root = Path(root)
    sweep = load(Path(root)/args.config, Sweep)
    if args.capture is not None:
        sweep = Sweep.model_validate({**sweep.model_dump(), 'capture': args.capture})
    # A legacy environment-only policy must be recovered from record identities,
    # never from the replacement host's environment.
    if args.storage_env or os.environ.get('Y1_STORAGE_BACKEND'):
        policies = {}
        for path in Path(root).rglob('records/identity.json'):
            if '.recovery' in path.relative_to(root).parts: continue
            run = read_json(path)['inputs'].get('run', {})
            if run.get('phase') == cfg.phase:
                policies[digest(run.get('storage'))] = run.get('storage')
        if len(policies) != 1:
            raise ValueError('Legacy environment storage requires one unambiguous saved phase policy')
        sweep = Sweep.model_validate({**sweep.model_dump(), 'storage': next(iter(policies.values()))})
        # Store a resolved configuration and remove its environment dependency.
        from econ_interp.shared.checkpoint import control_json
        name = 'recovery-contract/adopted-sweep.json'
        control_json(Path(root)/name, sweep.model_dump())
        command = [arg for arg in command if arg != '--storage-env']
        if '--config' in command: command[command.index('--config')+1] = name
        else: command += ['--config', name]
        args = launch_arguments(command, root)
    # Ambient overrides must not participate in import. bind_launch can consume
    # the already resolved saved sweep via this explicit argument.
    bind_launch(root, cfg.model_copy(update={'relaunch': command}), args, sweep, resolved_legacy=True)


def bind_fleet_plan(root, path, plan):
    from econ_interp.shared.checkpoint import control_json
    contract_path = Path(root)/CONTRACT
    if not os.environ.get('Y1_CHECKPOINT_CONFIG'): return
    contract = read_json(contract_path)
    old = contract['identity'].get('fleet_plan_sha256')
    if old is not None and old != plan['plan_sha256']:
        raise ValueError('Fleet plan differs from recovery launch')
    contract['fleet_plan'] = relative(root, path)
    contract['identity']['fleet_plan_sha256'] = plan['plan_sha256']
    contract['identity']['sweep'] = plan['identity']['sweep']
    contract['capture_remote_bound'] = (plan.get('capacity') or {}).get('raw_fallback_bytes', 0)
    control_json(contract_path, contract)


def inventory(root, cfg):
    """Derive phase inputs and outputs; include is supplemental, never authoritative."""
    from econ_interp.shared.checkpoint import checked_path, files
    from econ_interp.shared.config import RunConfig
    from econ_interp.shared.sweep import Sweep, jobs, output_root
    from econ_interp.shared.storage_async import options
    root = Path(root).resolve()
    if not (root/CONTRACT).is_file():
        raise ValueError('Missing effective launch contract; explicitly bind/adopt the stopped launch first')
    contract = read_json(root/CONTRACT)
    validate_bound_files(root, contract)
    required = {CONTRACT, contract['config_path']}
    optional = {'reports/preflight', 'reports/readiness', 'recovery-contract',
                options()['ledger_path']}
    runs = []
    sweep = Sweep.model_validate(contract['identity']['sweep'])
    optional.add(str(output_root(sweep)/'_sweep'/cfg.phase))
    required.update((sweep.study_design, sweep.run_template, sweep.runtime_profile))
    for job in jobs(root, sweep, cfg.phase):
        runs.append(job['run'].model_dump())
        required.add(job['joint_policy'])
    plan_path = contract.get('fleet_plan')
    if plan_path:
        required.add(plan_path)
        optional.add(str(Path(plan_path).parent))
        plan = read_json(root/plan_path)
        if plan['plan_sha256'] != contract['identity']['fleet_plan_sha256']:
            raise ValueError('Bound fleet plan changed')
        for task in plan['tasks']:
            payload = task['payload']
            if payload.get('run'): runs.append(payload['run'])
            if payload.get('base'): optional.add(payload['base'])
            if payload.get('joint_policy'): required.add(payload['joint_policy'])
    # Also include active shard runs on agents and existing adopted outputs.
    for path in root.rglob('records/identity.json'):
        if '.recovery' in path.relative_to(root).parts: continue
        value = read_json(path)['inputs']
        if value.get('run', {}).get('phase') == cfg.phase:
            runs.append(value['run'])
    for raw in runs:
        run = RunConfig.model_validate(raw)
        if not (checked_path(root, run.stimuli_path)/'design_manifest.json').is_file():
            raise ValueError('Missing constructed input manifest: '+run.stimuli_path)
        required.update((run.model_config_path, run.stimuli_path))
        if run.split_manifest: required.add(run.split_manifest)
        optional.add(run.output_path)
        if run.sequence_manifest:
            optional.add(run.sequence_manifest)
            if (root/run.output_path/'records/identity.json').exists():
                required.add(run.sequence_manifest)
                schedule = read_json(checked_path(root, run.sequence_manifest))
                required.add(schedule['independent_baseline'])
    required.update(name for name in optional if checked_path(root, name).exists())
    return files(root, sorted(required))


def completed_jobs(root):
    """A completion proof binds every retained file and the logical observation set."""
    from econ_interp.shared.config import RunConfig
    from econ_interp.shared.storage_handoff import job_closure
    result = {}
    for path in Path(root).rglob('records/identity.json'):
        if '.recovery' in path.relative_to(root).parts: continue
        identity = read_json(path)
        raw = identity['inputs'].get('run')
        if not raw: continue
        output = path.parent.parent
        if not (output/'complete.json').exists(): continue
        closure = job_closure(root, RunConfig.model_validate(raw), verify_current_inputs=False)
        result[str(output.relative_to(root))] = {
            'identity': identity['hash'], 'report_sha256': digest(read_json(output/'complete.json')),
            'units': sorted(closure['units']),
            'files': {name: file_hash(Path(root)/name) for name in closure['files']}}
    return result


def verify_completed_jobs(manifest):
    for proof in manifest.get('completed_jobs', {}).values():
        for name, sha in proof['files'].items():
            if manifest['files'].get(name, {}).get('sha256') != sha:
                raise ValueError('Completed job is outside checkpoint dependency closure')


def phase_contract(root, cfg):
    from econ_interp.shared.sweep import Sweep, jobs, output_root
    value = read_json(Path(root)/CONTRACT)
    sweep = Sweep.model_validate(value['identity']['sweep'])
    expected = {j['run'].output_path: j['model'] for j in jobs(root, sweep, cfg.phase)}
    handoffs = {}
    if value.get('fleet_plan'):
        database = Path(root)/value['fleet_plan']
        database = database.parent/'tasks.sqlite'
        if database.exists():
            with closing(sqlite3.connect(database)) as db:
                for model, serialized in db.execute("SELECT model,result FROM tasks WHERE kind='handoff' AND state='COMPLETE'"):
                    result = json.loads(serialized)
                    if result.get('status') == 'MODEL_HANDOFF_COMMITTED': handoffs[model] = result
    else:
        directory = Path(root)/output_root(sweep)/'_sweep'/cfg.phase
        for path in directory.glob('*.json'):
            row = read_json(path)
            if row.get('id', '').endswith('/remote_handoff'):
                if row['sha256'] != digest(row['record']): raise ValueError('Corrupt sweep handoff record')
                handoffs[row['id'].removesuffix('/remote_handoff')] = row['record']
    remote = sweep.storage is not None and sweep.storage.remote
    return {'expected_jobs': expected, 'remote_required': remote,
            'policy': sweep.storage.model_dump() if remote else None, 'handoffs': handoffs}


def reconcile_tasks(root, manifests):
    """Discard unsupported completion and its dependents, preserving committed records."""
    proofs = {}; locations = {}
    for manifest in manifests:
        verify_completed_jobs(manifest)
        for name, value in manifest.get('completed_jobs', {}).items():
            proofs.setdefault(name, []).append(value)
        host = manifest.get('host_id')
        host = 'host:'+host if host is not None else 'coordinator'
        for name, ids in manifest['frontier'].items():
            locations.setdefault(name, {}).setdefault(host, set()).update(ids)
    for path in Path(root).rglob('tasks.sqlite'):
        with closing(sqlite3.connect(path)) as db, db:
            db.row_factory = sqlite3.Row
            rows = list(db.execute('SELECT * FROM tasks'))
            db.execute('CREATE TABLE IF NOT EXISTS recovery_task_hosts (task_id TEXT PRIMARY KEY, hosts TEXT NOT NULL)')
            db.execute('DELETE FROM recovery_task_hosts')
            for row in rows:
                if row['kind'] != 'collect': continue
                output = json.loads(row['payload'])['run']['output_path']
                available = locations.get(output, {})
                union = set().union(*available.values()) if available else set()
                if not union: continue
                hosts = sorted(host for host, ids in available.items() if ids == union)
                if not hosts:
                    raise ValueError('Saved shard progress spans hosts without a complete recoverable copy: '+output)
                db.execute('INSERT INTO recovery_task_hosts VALUES (?,?)', (row['id'], json.dumps(hosts)))
            valid = set()
            pending = {r['id']: r for r in rows if r['state'] == 'COMPLETE'}
            while pending:
                advanced = False
                for ident, row in list(pending.items()):
                    if not set(json.loads(row['dependencies'])) <= valid: continue
                    result = json.loads(row['result']) if row['result'] else {}
                    raw = result.get('run')
                    supported = raw and any(
                        p['report_sha256'] == digest(result.get('report'))
                        for p in proofs.get(raw['output_path'], []))
                    planned = json.loads(row['payload']).get('run')
                    if raw and planned:
                        operational = {'device', 'resume'}
                        supported = supported and ({k: v for k, v in raw.items() if k not in operational}
                            == {k: v for k, v in planned.items() if k not in operational})
                    # Handoffs must be reverified by their existing idempotent task;
                    # a scheduler COMPLETE flag is never remote-closure evidence.
                    if supported and row['kind'] != 'handoff': valid.add(ident)
                    del pending[ident]; advanced = True
                if not advanced: break
            for row in rows:
                if row['state'] in {'COMPLETE', 'RUNNING', 'FINALIZING'} and row['id'] not in valid:
                    db.execute("UPDATE tasks SET state='READY',owner=NULL,expires=0,result=NULL,error=NULL,attempt=attempt+1 WHERE id=?", (row['id'],))
            db.execute('DELETE FROM io_leases')


def relaunch_command(root, manifest, cfg):
    """Rebuild environmental overrides from the saved resolved sweep, never ambient env."""
    from econ_interp.shared.checkpoint import control_json
    contract = read_json(Path(root)/CONTRACT)
    validate_bound_files(root, contract)
    saved = contract['identity']
    sweep_path = 'recovery-contract/resolved-sweep.json'
    control_json(Path(root)/sweep_path, saved['sweep'])
    from econ_interp.shared.sweep import Sweep
    # Both the saved command and the requested replacement must have the same
    # effective study settings. Only the latter supplies new host endpoints.
    for candidate in (manifest['relaunch'], cfg.relaunch):
        args = launch_arguments(candidate, root)
        args.fleet_plan = Path(root)/contract['fleet_plan'] if contract.get('fleet_plan') else None
        if args.capture is not None and args.capture != saved['sweep']['capture']:
            raise ValueError('Relaunch changes saved capture policy')
        if launch_identity(root, args, Sweep.model_validate(saved['sweep']), cfg.phase,
                           legacy=contract.get("schema_version") == 1) != saved:
            raise ValueError('Relaunch arguments differ from the sealed launch contract')
    command = [arg.replace('{root}', str(root)) for arg in cfg.relaunch]
    start = next(i for i, arg in enumerate(command) if Path(arg).name == 'run_sweep.py')
    import sys
    command[0] = sys.executable
    command[start] = str(Path(root)/'scripts/run_sweep.py')
    tail = []; i = start+1
    replaced = {'--root', '--config', '--checkpoint-config', '--fleet-plan', '--capture'}
    while i < len(command):
        key = command[i].split('=', 1)[0]
        if key in replaced:
            i += 1 if '=' in command[i] else 2
        elif key == '--storage-env': i += 1
        else: tail.append(command[i]); i += 1
    command = command[:start+1]+tail+['--root', str(root), '--config', sweep_path,
        '--checkpoint-config', str(Path(root)/'.recovery/config.json')]
    if contract.get('fleet_plan'):
        command += ['--fleet-plan', str(Path(root)/contract['fleet_plan'])]
    return command
