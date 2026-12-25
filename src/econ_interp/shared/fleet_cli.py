"""CLI integration for manually provisioned GPU hosts; no AWS resource creation."""
from pathlib import Path
import os
import secrets
import signal
import subprocess
import sys
import threading
import time

from econ_interp.shared.config import FLEET_DEFAULTS
from econ_interp.shared.fleet import Client, Ledger, plan, serve, worker, settings
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.storage import single_writer
from econ_interp.shared.storage_async import UploadLedger, UploadService, options


ACTIONS=('fleet-plan','fleet-coordinator','fleet-worker','fleet-agent','status','wait','sync-only')


def add_arguments(parser):
    parser.add_argument('--parallel',action='store_true',help='Use batched, sharded fleet execution, including on one GPU')
    parser.add_argument('--gpus',type=int,help='Fleet GPU capacity; defaults to visible GPUs for a local launch')
    parser.add_argument('--endpoint',help='Existing authenticated coordinator endpoint')
    parser.add_argument('--host',default=FLEET_DEFAULTS['host'])
    parser.add_argument('--port',type=int,default=FLEET_DEFAULTS['port'])
    parser.add_argument('--fleet-plan',type=Path,help='Previously resolved immutable fleet plan JSON')
    parser.add_argument('--ledger',type=Path,help='Local fleet/upload ledger path')
    parser.add_argument('--device',help='Worker logical device; set visibility before starting the process')
    parser.add_argument('--owner',help='Unique worker slot identity')
    parser.add_argument('--cpu-worker',action='store_true',help='Run reducers/handoffs rather than GPU collection')
    parser.add_argument('--timeout',type=float,help='Status wait deadline in seconds')


def token():
    value=os.environ.get(settings()['token_environment'])
    if not value: raise ValueError('Set '+settings()['token_environment']+' outside source/config bundles')
    return value


def initialize(root,resolved):
    directory=Path(root)/settings()['ledger_path']/resolved['plan_sha256']
    directory.mkdir(parents=True,exist_ok=True)
    path=directory/'plan.json'
    elastic = resolved.get("schema_version") == 2
    if digest(resolved["identity"]) != resolved["plan_sha256"]:
        raise ValueError("Fleet plan hash mismatch")
    immutable = {k: v for k,v in resolved.items() if k != "gpus"} if elastic else resolved
    if path.exists():
        if read_json(path) != immutable:
            raise ValueError("Stored fleet plan changed")
    else:
        write_json(path, immutable)
    if elastic and "gpus" in resolved:
        write_json(directory.parent/"launches"/(resolved["plan_sha256"]+".json"), {"requested_gpus": resolved["gpus"]})
    from econ_interp.shared.checkpoint_contract import bind_fleet_plan
    bind_fleet_plan(root, path, resolved)
    ledger=Ledger(directory/'tasks.sqlite',resolved['identity'], None if elastic else resolved['gpus'])
    for task in resolved['tasks']:
        ledger.add(task['id'],task['model'],task['kind'],task['payload'],task['dependencies'],task['cost'])
    return ledger


def coordinate(root,resolved,host,port,auth):
    endpoint = f'http://{host}:{port}'
    os.environ['Y1_ROOT'] = str(root)
    os.environ[settings()['endpoint_environment']] = endpoint
    ledger = initialize(root, resolved)
    processes = []

    def supervise():
        if any(process.poll() not in (None, 0) for process in processes):
            raise RuntimeError("Fleet reducer process failed")

    def terminate(*_):
        raise SystemExit(0)

    # Exactly one coordinator owns SQLite. Reducers communicate through its API.
    with single_writer(ledger.path.with_suffix('.lock')):
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            for index in range(settings()['coordinator_workers']):
                command = [sys.executable, str(Path(root)/'scripts/run_sweep.py'), 'fleet-worker',
                           '--root', str(root), '--endpoint', endpoint, '--owner', f'coordinator-cpu-{index}',
                           '--device', 'cpu', '--cpu-worker']
                processes.append(subprocess.Popen(command, cwd=root))
            serve(ledger, host, port, auth, supervise=supervise)
        finally:
            signal.signal(signal.SIGTERM, previous)
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=settings()['request_timeout_seconds'])
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def host_agent(root,endpoint,auth,devices):
    """Uploader lifetime is owned by the host agent, independent of GPU children."""
    root=Path(root);os.environ['Y1_ROOT']=str(root)
    os.environ[settings()['endpoint_environment']]=endpoint
    os.environ[settings()['host_workers_environment']]=str(len(devices))
    ledger=UploadLedger(root/options()['ledger_path'])
    processes=[]; stop=threading.Event()
    with single_writer(ledger.path.with_suffix('.service.lock')):
        service=threading.Thread(target=UploadService(ledger).run,args=(stop,),daemon=True); service.start()
        try:
            for device in devices:
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(device)}
                owner=os.uname().nodename+':'+str(device)
                command=[sys.executable,str(root/'scripts/run_sweep.py'),'fleet-worker','--endpoint',endpoint,'--owner',owner,'--device','cuda:0']
                processes.append(subprocess.Popen(command,cwd=root,env=env))
            while any(p.poll() is None for p in processes):
                failed=[p for p in processes if p.poll() not in (None,0)]
                if failed: raise RuntimeError('GPU worker failed; host admission stopped')
                time.sleep(settings()['poll_seconds'])
            if any(p.returncode for p in processes): raise RuntimeError('GPU worker failed')
            from econ_interp.shared.checkpoint import stop_requested
            return {'status':'CHECKPOINT_STOPPED'} if stop_requested() else ledger.wait()
        finally:
            for process in processes:
                if process.poll() is None: process.terminate()
            for process in processes:
                try: process.wait(timeout=settings()['request_timeout_seconds'])
                except subprocess.TimeoutExpired: process.kill(); process.wait()
            stop.set(); service.join(timeout=options()['request_timeout_seconds'])



def discover_devices(limit=None):
    """Read the accelerator inventory afresh without initializing the parent CUDA runtime."""
    limit = settings()["maximum_gpus"] if limit is None else min(limit, settings()["maximum_gpus"])
    if limit < 1:
        raise ValueError("GPU worker cap must be positive")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    mask = None if visible is None else [s.strip() for s in visible.split(",") if s.strip()]
    try:
        output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid",
                                          "--format=csv,noheader,nounits"], text=True,
                                         stderr=subprocess.DEVNULL, timeout=settings()["request_timeout_seconds"])
        inventory = [tuple(v.strip() for v in line.split(",")) for line in output.splitlines() if line]
        return [uuid for index, uuid in inventory if mask is None or index in mask or uuid in mask][:limit]
    except (OSError, subprocess.SubprocessError):
        output = subprocess.check_output([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                                         text=True, timeout=settings()["request_timeout_seconds"])
        count = int(output.strip())
        devices = list(map(str, range(count))) if mask is None else mask[:count]
        return devices[:limit]


def refresh_slots(slots, devices, spawn, drain):
    desired = set(devices)
    for device, (process, retiring) in list(slots.items()):
        if process.poll() is not None:
            del slots[device]
        elif device not in desired and not retiring:
            drain(device, process)
            slots[device] = (process, True)
    for device in devices:
        if device not in slots:
            slots[device] = (spawn(device), False)


def elastic_host_agent(root, endpoint, auth, limit):
    from contextlib import nullcontext
    import signal

    from econ_interp.shared.checkpoint import stop_requested

    root = Path(root)
    client = Client(endpoint, auth)
    local = client.call("status", detail=False)
    policy = local.get("storage_policy") or {}
    remote = policy.get("backend") in {"filesystem", "s3"}
    ledger = UploadLedger(root/options()["ledger_path"]) if remote else None
    stop = threading.Event()
    slots = {}
    service = None

    def spawn(device):
        worker_id = f"{os.uname().nodename}:{device}:{secrets.token_hex(8)}"
        environment = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "Y1_ROOT": str(root),
                       settings()["host_workers_environment"]: str(settings()["maximum_gpus"])}
        command = [sys.executable,str(root/"scripts/run_sweep.py"),"fleet-worker","--endpoint",endpoint,
                   "--owner",worker_id,"--device","cuda:0"]
        return subprocess.Popen(command, cwd=root, env=environment)

    def drain(device, process):
        try:
            process.send_signal(signal.SIGUSR1)
        except ProcessLookupError:
            pass

    lock = single_writer(root/settings()["ledger_path"]/"elastic-host.lock")
    with lock, single_writer(ledger.path.with_suffix(".service.lock")) if ledger else nullcontext():
        if ledger:
            service = threading.Thread(target=UploadService(ledger).run, args=(stop,), daemon=True)
            service.start()
        try:
            refresh_by = 0.
            while True:
                remote_status = client.call("status", detail=False)
                if stop_requested() or remote_status["status"] in {"PHASE_COMPLETE", "FAILED", "CHECKPOINT_STOPPED"}:
                    break
                now = time.monotonic()
                if now >= refresh_by:
                    refresh_slots(slots, discover_devices(limit), spawn, drain)
                    refresh_by = now+settings()["heartbeat_seconds"]
                time.sleep(settings()["poll_seconds"])
            for device, (process, retiring) in slots.items():
                if not retiring and process.poll() is None:
                    drain(device, process)
            for process, _ in slots.values():
                try:
                    process.wait(timeout=settings()["request_timeout_seconds"])
                except subprocess.TimeoutExpired:
                    process.terminate()
                    process.wait(timeout=settings()["request_timeout_seconds"])
            if stop_requested():
                return {"status": "CHECKPOINT_STOPPED"}
            if remote_status["status"] == "PHASE_COMPLETE" and ledger:
                ledger.wait()
            return remote_status
        finally:
            for process, _ in slots.values():
                if process.poll() is None:
                    process.terminate()
            stop.set()
            if service:
                service.join(timeout=options()["request_timeout_seconds"])


def local_launch(root,sweep,phase,gpus,host,port,resolved_plan=None):
    limit = gpus if gpus is not None else settings()['gpus']
    devices = discover_devices(limit)
    count = len(devices)
    if not count: raise ValueError('No eligible GPUs are visible')
    if resolved_plan is not None:
        resolved=read_json(resolved_plan)
        if resolved['phase'] != phase or (resolved.get('schema_version') != 2 and resolved['gpus'] != count):
            raise ValueError('Saved fleet topology/phase differs from launch')
    else:
        if (Path(root)/'.recovery/restored.json').exists(): raise ValueError('Restored fleet requires its saved --fleet-plan')
        resolved=plan(root,sweep,phase,count)
    auth=os.environ.get(settings()['token_environment']) or secrets.token_urlsafe(settings()['token_bytes'])
    os.environ[settings()['token_environment']]=auth
    ledger=initialize(root,resolved)
    # A child coordinator can keep serving reducers while GPU workers finish.
    command=[sys.executable,str(Path(root)/'scripts/run_sweep.py'),'fleet-coordinator','--fleet-plan',str(ledger.path.parent/'plan.json'),'--host',host,'--port',str(port)]
    process=subprocess.Popen(command,cwd=root)
    endpoint=f'http://{host}:{port}'; client=Client(endpoint,auth)
    try:
        deadline=time.monotonic()+settings()['request_timeout_seconds']
        while True:
            try: client.call('status'); break
            except OSError:
                if process.poll() is not None or time.monotonic()>=deadline: raise RuntimeError('Fleet coordinator did not start')
                time.sleep(settings()['poll_seconds'])
        host_result=(elastic_host_agent(root,endpoint,auth,limit) if resolved.get("schema_version") == 2
                      else host_agent(root,endpoint,auth,devices))
        if host_result['status']=='CHECKPOINT_STOPPED':return host_result
        result=client.call('status')
        if result['status']!='PHASE_COMPLETE': raise RuntimeError('Fleet ended without verified phase handoffs')
        if os.environ.get('Y1_CHECKPOINT_CONFIG'): client.call('checkpoint',stop=True)
        return result
    finally:
        process.terminate()
        try: process.wait(timeout=settings()['request_timeout_seconds'])
        except subprocess.TimeoutExpired: process.kill(); process.wait()


def dispatch(args,sweep):
    root=args.root.resolve(); action=args.action
    os.environ['Y1_ROOT']=str(root)
    if action=='fleet-plan':
        if not args.phase or args.gpus is None: raise ValueError('fleet-plan requires --phase and --gpus')
        return plan(root,sweep,args.phase,args.gpus)
    if action=='fleet-coordinator':
        if args.fleet_plan is None: raise ValueError('fleet-coordinator requires --fleet-plan')
        coordinate(root,read_json(args.fleet_plan),args.host,args.port,token())
        return {'status':'COORDINATOR_STOPPED'}
    if action in {'fleet-worker','fleet-agent'}:
        if not args.endpoint: raise ValueError('Supply the existing coordinator --endpoint')
        auth=token()
        if action=='fleet-worker':
            if not args.owner or not args.device: raise ValueError('Supply --owner and --device')
            if not args.cpu_worker:
                import torch
                torch.set_num_threads(settings()['cpu_threads_per_worker'])
            if args.cpu_worker:
                client = Client(args.endpoint, auth)
                deadline = time.monotonic() + settings()['request_timeout_seconds']
                while True:
                    try:
                        client.call('status', detail=False)
                        break
                    except OSError:
                        if time.monotonic() >= deadline:
                            raise
                        time.sleep(settings()['poll_seconds'])
            draining = threading.Event()
            previous = signal.signal(signal.SIGUSR1, lambda *_: draining.set())
            try:
                return worker(root,Client(args.endpoint,auth),args.owner,args.device,'cpu' if args.cpu_worker else 'gpu',draining=draining)
            finally:
                signal.signal(signal.SIGUSR1, previous)
        remote = Client(args.endpoint, auth).call("status", detail=False)
        if remote.get("elastic"):
            return elastic_host_agent(root, args.endpoint, auth, args.gpus)
        import torch
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        devices=visible.split(',') if visible else list(map(str,range(torch.cuda.device_count())))
        if args.gpus is not None:
            if not 0<args.gpus<=len(devices): raise ValueError('Requested host GPUs are not visible')
            devices=devices[:args.gpus]
        if not devices: raise ValueError('No GPUs visible to host agent')
        return host_agent(root,args.endpoint,auth,devices)
    if action in {'status','wait'}:
        if args.endpoint:
            client=Client(args.endpoint,token()); deadline=None if args.timeout is None else time.monotonic()+args.timeout
            while True:
                value=client.call('status')
                if action=='status' or value['status'] in {'FAILED','PHASE_COMPLETE'}: return value
                if deadline is not None and time.monotonic()>=deadline: raise TimeoutError('Fleet is still running')
                time.sleep(settings()['poll_seconds'])
        ledger=UploadLedger(args.ledger or root/options()['ledger_path'])
        return ledger.status() if action=='status' else ledger.wait(args.timeout)
    if action=='sync-only':
        ledger=UploadLedger(args.ledger or root/options()['ledger_path']); stop=threading.Event()
        with single_writer(ledger.path.with_suffix('.service.lock')):
            thread=threading.Thread(target=UploadService(ledger).run,args=(stop,),daemon=True); thread.start()
            try: return ledger.wait(args.timeout)
            finally: stop.set(); thread.join(timeout=options()['request_timeout_seconds'])
    if action=='collect' and args.parallel:
        return local_launch(root,sweep,args.phase,args.gpus,args.host,args.port,args.fleet_plan)
    raise ValueError('Unsupported fleet action')
