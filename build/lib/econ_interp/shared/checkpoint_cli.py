"""Recovery CLI and existing supervisor integration; restore never starts inference."""
from contextlib import contextmanager
import os
import time
from pathlib import Path
from econ_interp.shared.checkpoint import (load_config, bind_runtime, supervision, checkpoint_status,
                           restore, import_run, runtime, host_server)


def configuration(args):
    path = args.checkpoint_config or os.environ.get('Y1_CHECKPOINT_CONFIG')
    if not path: raise ValueError('Supply --checkpoint-config with explicit accepted engineering limits')
    return Path(path).resolve(), load_config(path)


def recovery_dispatch(args):
    _, cfg = configuration(args)
    if args.destination and args.action in {'checkpoint','checkpoint-and-stop'} and args.destination != cfg.destination:
        raise ValueError('Destination differs from accepted checkpoint configuration')
    if args.action in {'checkpoint','checkpoint-and-stop'}:
        if not args.endpoint or not args.timeout: raise ValueError('Checkpoint request needs --endpoint and bounded --timeout')
        from econ_interp.shared.fleet import Client, settings
        from econ_interp.shared.fleet_cli import token
        if args.timeout > settings()['request_timeout_seconds']:
            raise ValueError('Request exceeds fleet HTTP deadline; use periodic checkpoints and checkpoint-status')
        return Client(args.endpoint, token(),timeout=args.timeout).call('checkpoint', stop=args.action=='checkpoint-and-stop')
    if args.action == 'checkpoint-status':
        if not args.checkpoint: raise ValueError('Specify --checkpoint')
        return checkpoint_status(args.checkpoint, cfg, args.root)
    if not args.destination or bool(args.checkpoint) == bool(args.from_run):
        raise ValueError('restore requires --destination and exactly one of --checkpoint/--from-run')
    if args.from_run: return import_run(args.from_run, args.destination, cfg, args.root)
    return restore(args.checkpoint, args.destination, cfg, apparatus_root=args.root)


@contextmanager
def execution_context(args, sweep=None):
    path = args.checkpoint_config or os.environ.get('Y1_CHECKPOINT_CONFIG')
    if not path:
        yield; return
    path, cfg = configuration(args)
    if args.phase is not None and cfg.phase != args.phase: raise ValueError('Checkpoint phase differs from collection')
    os.environ['Y1_ROOT'] = str(args.root.resolve())
    os.environ['Y1_CHECKPOINT_CONFIG'] = str(path)
    if args.endpoint:
        from econ_interp.shared.config import FLEET_DEFAULTS
        os.environ[FLEET_DEFAULTS['endpoint_environment']] = args.endpoint
    if sweep is not None:
        from econ_interp.shared.checkpoint_contract import bind_launch
        bind_launch(args.root, cfg, args, sweep)
    if args.action in {'fleet-worker','fleet-agent','sync-only'}:
        service=bind_runtime(args.root, cfg)
        if args.action=='fleet-agent':
            with host_server(service): yield
        else: yield
    elif args.action=='collect' and args.parallel:
        # The child coordinator owns renewal/publication; the parent only binds the epoch.
        bind_runtime(args.root, cfg, acquire=True)
        yield
    else:
        with supervision(args.root, cfg): yield
