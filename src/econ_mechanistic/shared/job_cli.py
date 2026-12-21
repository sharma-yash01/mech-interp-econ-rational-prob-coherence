"""Combined-job inspection and isolated fixture execution. No cloud provisioning."""
import argparse
import json
import time
import threading
from pathlib import Path

from econ_interp.shared.checkpoint import Objects, Ownership
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.paths import package_root
from econ_interp.shared.run_snapshot import resolve_configuration
from econ_interp.shared.config_data import parse_data
from econ_mechanistic.shared.controller import Controller, Limits
from econ_mechanistic.shared.workflow import Task, build, manifest, select
from econ_mechanistic.shared.interruption import StopControl, monitor
from econ_mechanistic.shared.workflow_checkpoint import WorkflowCheckpoints, restore


def inspect(root):
    resolved = resolve_configuration(root)
    tasks = build(resolved['configuration']['common']['scientific_policy'])
    # Explicit inventory, not a production backend hidden behind fixture success.
    return {'status': 'PRODUCTION_BLOCKED', 'execution_authorized': False,
            'unresolved_configuration': resolved['unresolved'],
            'missing_production_adapters': sorted({t.operation for t in tasks}),
            'tasks': [t.record() for t in tasks], 'code_sha256': resolved['code_sha256']}


def prepare_fixture(root, directory):
    resolved = resolve_configuration(root)
    tasks = build(resolved['configuration']['common']['scientific_policy'])
    fixture_settings = parse_data((Path(root)/'config/run/controller-fixture.yaml').read_bytes())
    snapshot = digest({'purpose': 'scheduler_fixture_only', 'code': resolved['code_sha256'],
                       'configuration': resolved['configuration'], 'fixture_settings': fixture_settings})
    value = {'fixture': True, 'scientific_pass': False, 'fixture_settings': fixture_settings, **manifest(tasks, snapshot)}
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / 'fixture-workflow.json'
    if path.exists() and digest(read_json(path)) != digest(value):
        raise Blocked('Fixture source/configuration changed; use a new fixture directory')
    write_json(path, value)
    return value


def fixture_controller(directory, value, *, selected=None, control=None, publication=None, owner=None):
    tasks = [Task(**{**t, 'dependencies': tuple(t['dependencies']), 'splits': tuple(t['splits'])}) for t in value['tasks']]
    def execute(task):
        # Dependency/scheduling fixture only: never a simulated scientific PASS.
        result = {'fixture': True, 'scientific_pass': False, 'task': task.record()}
        path = directory / 'fixture-results' / (digest(task.id) + '.json')
        write_json(path, result)
        return {'files': [str(path)], 'summary': result}
    def authorize(task):
        if value.get('fixture') is not True:
            raise Blocked('Fixture executor cannot consume production manifests')
    estimates = {t.id: value['fixture_settings']['task_estimate'] for t in tasks}
    source = directory / 'recovery-source.json'
    connection = read_json(source) if source.exists() else {'store': str(directory / 'fixture-durable')}
    return Controller(directory, tasks, value['snapshot_sha256'], Objects(connection['store'], connection.get('storage_policy')),
                      {t.operation: execute for t in tasks}, authorize, estimates,
                      Limits(**value['fixture_settings']['limits']), fixture=True, selected=selected,
                      control=control, publication=publication, owner=owner)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['inspect', 'prepare', 'run', 'resume', 'status', 'drain',
                                          'checkpoint', 'checkpoint-and-stop', 'restore'])
    parser.add_argument('--root', type=Path, default=package_root())
    parser.add_argument('--run-directory', type=Path)
    parser.add_argument('--fixture', action='store_true')
    parser.add_argument('--task', action='append', default=[])
    parser.add_argument('--operation', action='append', default=[])
    parser.add_argument('--with-prerequisites', action='store_true')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--checkpoint-store', help='Explicit relocated filesystem or S3 object store')
    parser.add_argument('--storage-policy', type=Path)
    parser.add_argument('--aws-spot', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.action == 'inspect':
            result = inspect(args.root)
        else:
            if args.run_directory is None:
                parser.error('--run-directory is required')
            directory = args.run_directory.resolve()
            if not args.fixture:
                raise Blocked('Production adapters and target acceptance are incomplete; run inspect for inventory')
            if args.action == 'restore':
                if not args.checkpoint:
                    parser.error('restore requires --checkpoint pointing to a filesystem/S3 checkpoint descriptor')
                policy = parse_data(args.storage_policy.read_bytes()) if args.storage_policy else None
                store = Objects(args.checkpoint_store, policy) if args.checkpoint_store else None
                result = restore(args.checkpoint, directory, policy=policy, store=store)
            elif args.action == 'prepare':
                result = prepare_fixture(args.root, directory)
            else:
                value = read_json(directory / 'fixture-workflow.json')
                if value.get('fixture') is not True:
                    raise Blocked('Not a fixture run')
                settings = parse_data((args.root / 'config/run/recovery.yaml').read_bytes())
                if args.action in {'drain', 'checkpoint-and-stop', 'checkpoint'}:
                    name = 'checkpoint.request' if args.action == 'checkpoint' else 'drain.request'
                    request = {'reason': 'operator', 'requested_at': time.time(),
                               'deadline': time.time() + settings['shutdown_seconds']}
                    write_json(directory / name, request)
                    result = {'status': 'REQUESTED', 'request': name,
                              'completion': 'Observe checkpoint.json and status.json; request is not a completed checkpoint'}
                else:
                    tasks = [Task(**{**t, 'dependencies': tuple(t['dependencies']), 'splits': tuple(t['splits'])}) for t in value['tasks']]
                    chosen = select(tasks, task_ids=args.task, operations=args.operation,
                                    prerequisites=args.with_prerequisites)
                    control = StopControl(directory, settings['shutdown_seconds'])
                    controller = fixture_controller(directory, value, selected=chosen, control=control,
                                                    publication=settings['publication'])
                    if args.action == 'status':
                        result = controller.status()
                    else:
                        # This checks the exact original graph/settings/code without
                        # rewriting the snapshot. Restoration may change paths only.
                        prepare_fixture(args.root, directory)
                        owner = Ownership(controller.objects, 'workflow/' + value['snapshot_sha256'], settings['maximum_manifest_bytes'])
                        owner.acquire(120)
                        controller.owner = owner
                        done = threading.Event()
                        def renew():
                            while not done.wait(30):
                                try:
                                    owner.update(120)
                                except Exception:
                                    control.request('ownership_lost', time.time())
                                    return
                        thread = threading.Thread(target=renew, daemon=True, name='workflow-owner')
                        thread.start()
                        try:
                            if args.action == 'resume':
                                (directory / 'drain.request').unlink(missing_ok=True)
                                (directory / 'shutdown-deadline.json').unlink(missing_ok=True)
                            checkpoints = WorkflowCheckpoints(controller, value, settings['maximum_manifest_bytes'])
                            controller.checkpoint_callback = checkpoints.seal
                            controller.checkpoint_interval = settings['periodic_seconds']
                            checkpoints.seal()
                            with monitor(control, settings, aws_spot=args.aws_spot):
                                result = controller.run()
                        finally:
                            done.set()
                            thread.join(timeout=2)
                            owner.release()
            result = {**result, 'fixture': True, 'scientific_pass': False}
        print(json.dumps(result, indent=2))
        if args.action in {'run', 'resume'} and not result.get('selected_complete'):
            return 3
        return 0
    except (Blocked, ValueError, OSError) as exc:
        parser.exit(2, 'Combined workflow blocked: ' + str(exc) + '\n')
