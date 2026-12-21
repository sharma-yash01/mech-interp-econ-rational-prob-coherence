"""Verified workflow frontiers using the existing filesystem/S3 CAS transport.

Manifests reference durable task outputs, never live SQLite files or partial
payloads. Production admission is separately enforced by the controller.
"""
from pathlib import Path
import tempfile
import uuid

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json


class WorkflowCheckpoints:
    def __init__(self, controller, workflow, maximum):
        self.controller, self.workflow, self.maximum = controller, workflow, maximum

    def seal(self):
        c = self.controller
        records = {}
        reviews = {}
        for task in c.tasks:
            review, _ = c.objects.read(c._review_name(task), self.maximum)
            if review is not None:
                if review['snapshot_sha256'] != c.snapshot or review['task_sha256'] != digest(task.record()):
                    raise Blocked('Checkpoint review identity mismatch')
                for relative, ref in review['artifacts'].items():
                    c.objects.verify(ref)
                    reviews[relative] = ref
            record, _ = c.objects.read(c._commit_name(task), self.maximum)
            if record is not None:
                if record['snapshot_sha256'] != c.snapshot or record['task_sha256'] != digest(task.record()):
                    raise Blocked('Checkpoint task identity mismatch')
                for ref in record['receipts']:
                    c.objects.verify(ref)
                if 'artifacts' not in record:
                    raise Blocked('Task commit lacks relocatable artifact paths')
                records[task.id] = record
        value = {'schema_version': 1, 'kind': 'joint_workflow_checkpoint',
                 'workflow': self.workflow, 'commits': records,
                 'review_artifacts': reviews,
                 'snapshot_sha256': c.snapshot, 'fixture': c.fixture,
                 'generation': uuid.uuid4().hex,
                 'recovery': 'verified_commits_and_live_protected_intents'}
        from econ_interp.shared.io import canonical
        if len(canonical(value)) > self.maximum:
            raise Blocked('Workflow checkpoint exceeds manifest bound')
        key = 'workflow/' + c.snapshot + '/checkpoints/' + value['generation'] + '.json'
        c.objects.cas(key, value, None)
        verified, _ = c.objects.read(key, self.maximum)
        if digest(verified) != digest(value):
            raise Blocked('Checkpoint readback mismatch')
        pointer = {'schema_version': 1, 'store': c.objects.locator,
                   'key': key, 'sha256': digest(value)}
        write_json(c.directory / 'checkpoint.json', pointer)
        return {'checkpoint': pointer, 'committed_tasks': len(records), 'scientific_pass': False}


def restore(pointer, destination, *, policy=None, store=None, maximum=16777216):
    """Install verified outputs atomically; never start execution or copy a lease."""
    import os
    import shutil
    from econ_interp.shared.storage import single_writer
    pointer = read_json(pointer) if not isinstance(pointer, dict) else pointer
    objects = store or Objects(pointer['store'], policy)
    value, _ = objects.read(pointer['key'], maximum)
    if value is None or digest(value) != pointer['sha256'] or value.get('kind') != 'joint_workflow_checkpoint':
        raise Blocked('Invalid workflow checkpoint')
    # Until real handler coverage is accepted, do not turn fixture restore into
    # an alternative production dispatcher.
    if value.get('fixture') is not True:
        raise Blocked('Production workflow restore requires accepted production adapters')
    if value['workflow']['snapshot_sha256'] != value['snapshot_sha256']:
        raise Blocked('Checkpoint snapshot mismatch')
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(destination.parent / ('.restore-' + digest(str(destination)) + '.lock')):
        if destination.exists():
            raise Blocked('Restore requires a new empty destination path')
        staging = Path(tempfile.mkdtemp(prefix='.workflow-restore-', dir=destination.parent))
        try:
            from econ_mechanistic.shared.workflow import Task, validate
            tasks = {t.id: t for t in validate([Task(**{**t, 'dependencies': tuple(t['dependencies']),
                        'splits': tuple(t['splits'])}) for t in value['workflow']['tasks']])}
            for name, record in value['commits'].items():
                if name not in tasks or record['task_sha256'] != digest(tasks[name].record()) or record['snapshot_sha256'] != value['snapshot_sha256']:
                    raise Blocked('Checkpoint commit scope mismatch')
                if sorted(map(digest, record['artifacts'].values())) != sorted(map(digest, record['receipts'])):
                    raise Blocked('Artifact/receipt mismatch')
                for relative, ref in record['artifacts'].items():
                    target = staging / relative
                    if Path(relative).is_absolute() or '..' in Path(relative).parts or not target.resolve().is_relative_to(staging):
                        raise Blocked('Unsafe restored artifact path')
                    if relative in {'fixture-workflow.json', 'recovery-source.json', 'checkpoint.json'}:
                        raise Blocked('Artifact collides with recovery metadata')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    objects.get(ref, target)
                    if file_hash(target) != ref['sha256']:
                        raise Blocked('Restored artifact checksum mismatch')
                current, _ = objects.read('workflow/' + value['snapshot_sha256'] + '/commits/' + digest(name) + '.json', maximum)
                if current != record:
                    raise Blocked('Checkpoint commit differs from durable source')
            for relative, ref in value.get('review_artifacts', {}).items():
                target = staging/relative
                if Path(relative).is_absolute() or not target.resolve().is_relative_to(staging) or not relative.startswith('reviews/'):
                    raise Blocked('Unsafe review artifact path')
                target.parent.mkdir(parents=True, exist_ok=True)
                objects.get(ref, target)
                if file_hash(target) != ref['sha256']:
                    raise Blocked('Restored review checksum mismatch')
            write_json(staging / 'fixture-workflow.json', value['workflow'])
            write_json(staging / 'recovery-source.json', {'store': objects.locator, 'pointer': pointer,
                                                         'storage_policy': policy})
            write_json(staging / 'checkpoint.json', {**pointer, 'store': objects.locator})
            os.replace(staging, destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    return {'status': 'RESTORED', 'run_directory': str(destination), 'execution_started': False,
            'fixture': value['fixture'], 'committed_tasks': len(value['commits'])}
