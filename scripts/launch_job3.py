"""Operator launcher for pinned Job 3 runs and stage archives."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, git_revision, write_json
from econ_interp.shared.storage import single_writer
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.pre_freeze import NAME


def run(root, config, commit, *, devices=None, pre_freeze=False, boundless=False, step8=None,
        stage2a=None, test_manifest=None, time_first_fit=False):
    config = safe_path(root, config)
    revision = git_revision(root)
    state = subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root, text=True)
    if not revision or revision != commit or state.strip():
        raise Blocked('Deploy and verify the intended clean Job 3 commit first')
    if time_first_fit and (not pre_freeze or boundless or step8 or stage2a or devices and ',' in devices):
        raise Blocked('First-fit timing requires one GPU and an approved exploratory fixed-rank grid')
    settings = parse_data(config.read_bytes())
    job2 = parse_data(safe_path(root, settings['job2']).read_bytes())
    model = job2['model']
    if Path(model).name != model or model in {'.', '..'}:
        raise Blocked('Invalid Job 3 launcher model')
    output = root/'artifacts/job3'/model
    if pre_freeze:
        output /= NAME
    if boundless:
        output /= 'exploratory-boundless'
    if stage2a:
        if devices or pre_freeze or boundless or step8 or stage2a not in {'prepare', 'rehearse', 'study'}:
            raise Blocked('Stage 2a requires a single frozen runtime and declared route')
        if (stage2a == 'rehearse') != bool(test_manifest):
            raise Blocked('Only the validation rehearsal takes a compiled test manifest for readiness')
        return launch_stage2a(root, config, revision, output, model, stage2a, test_manifest)
    if step8 and (devices or pre_freeze or boundless or step8 not in {'study', 'rehearse'}):
        raise Blocked('Step 8 accepts one sealed runtime and a declared study or rehearsal route')
    family = 'exploratory-boundless' if boundless else 'exploratory-step07' if pre_freeze else 'step07'
    script = 'step07_das.py'
    if step8:
        output /= 'confirmation' if step8 == 'study' else 'exploratory-validation-rehearsal'
        family = 'step08' if step8 == 'study' else 'exploratory-step08'
        script = 'step08_confirm.py'
    nonce = uuid4().hex
    receipt = output/f'{family}-{nonce}.exit.json'
    command = [sys.executable, str(root/'scripts'/script), '--config', str(config), '--output', str(output)]
    if step8:
        command.append(f'--{step8}')
    if devices:
        command.extend(['--devices', devices])
    if pre_freeze:
        command.append('--pre-freeze')
    if boundless:
        command.append('--boundless')
    if time_first_fit:
        command.append('--time-first-fit')
    with single_writer(output/'.launcher.lock'):
        process = subprocess.run(command, cwd=root, check=False)
        write_json(receipt, {'git_commit': revision, 'model': model, 'scope': family,
                            'exit_code': process.returncode, 'config_sha256': file_hash(config), 'devices': devices})
        result = result_path(output, family)
        if result.is_file() or step8 and (output/'run-config.json').is_file():
            stage_archive(root, output, receipt, family, model, revision)
    return process.returncode


def launch_stage2a(root, config, commit, output, model, route, test_manifest):
    from econ_interp.shared.io import read_json

    folder = {'prepare': 'train-readouts', 'rehearse': 'exploratory-validation-rehearsal',
              'study': 'confirmation'}[route]
    output /= folder
    exploratory = route == 'rehearse'
    prefix = 'exploratory-' if exploratory else ''
    family = 'train-readouts' if route == 'prepare' else f'{prefix}stage2a'
    commands = [('step10_necessity.py', ['--prepare'])] if route == 'prepare' else [
        ('step08_confirm.py', [f'--{route}']),
        ('step09_cells.py', [f'--{route}']),
        ('step10_necessity.py', [f'--{route}']),
    ]
    if exploratory:
        commands.append(('step10_necessity.py', ['--seal-readiness', '--test-manifest', test_manifest]))
    statuses = []
    with single_writer(output/'.launcher.lock'):
        for script, args in commands:
            command = [sys.executable, str(root/'scripts'/script), '--config', str(config), '--output', str(output), *args]
            result = subprocess.run(command, cwd=root, check=False)
            status = result.returncode
            if script == 'step08_confirm.py' and status == 0:
                raw = read_json(output/f'{prefix}step08.evidence.json')
                if not raw['results'][0]['ranks_read']:
                    status = 2
            statuses.append({'script': script, 'mode': args[0], 'exit_code': status})
            if status:
                break
        receipt = output/f'{family}-{uuid4().hex}.exit.json'
        write_json(receipt, {'git_commit': commit, 'model': model, 'scope': family, 'steps': statuses,
                            'exit_code': statuses[-1]['exit_code'], 'config_sha256': file_hash(config)})
        stage_archive(root, output, receipt, family, model, commit)
    return statuses[-1]['exit_code']


def result_path(output, family):
    if family in {'step08', 'exploratory-step08'}:
        return output/f'{family}.evidence.json'
    if family in {'stage2a', 'exploratory-stage2a'}:
        return output/f'{family}-completion.json'
    if family == 'train-readouts':
        return output/'stage2a-readouts.json'
    return output/('exploratory-boundless-status.json' if family == 'exploratory-boundless' else family+'.json')


def stage_archive(root, output, receipt, family, model, commit):
    """Export completed stage evidence and the referenced fit artifacts."""
    import os
    import tarfile
    from econ_interp.shared.io import atomic_bytes, canonical, digest, read_json, sync_directory

    result = result_path(output, family)
    files = [receipt]
    if (output/'run-config.json').is_file():
        files.append(output/'run-config.json')
    if result.is_file():
        files.append(result)
    files.extend(path for path in output.glob('*.json') if path.is_file() and not path.name.endswith('.exit.json'))
    records = output/'fits'
    for metadata in sorted(records.glob('*-fit-*.json')):
        if metadata.name.endswith('.scores.json'):
            continue
        value = read_json(metadata)
        if 'rotation' not in value or 'scores' not in value:
            continue
        for field in ('rotation', 'scores'):
            path = safe_path(output, value[field])
            if path.parent != records or file_hash(path) != value[field+'_sha256']:
                raise Blocked('Refusing to archive an unverified Step 7 fit')
            files.append(path)
        files.append(metadata)
    for directory in (output/'reports/gates', root/'reports/gates' if family == 'step07' else output/'reports/gates'):
        files.extend(path for path in directory.glob(f'*{model}.C1.*.json') if path.is_file())
    if family == 'step07':
        from econ_mechanistic.shared.study_job3_reports import winner_name
        winner = root/winner_name(root, model)
        if winner.is_file():
            files.append(winner)
        human4 = root/f'decisions/HUMAN-4.{model}.json'
        if human4.is_file():
            files.append(human4)
    if family in {'step08', 'exploratory-step08'}:
        gate_dir = root/'reports/gates' if family == 'step08' else output/'reports/gates'
        files.extend(path for path in gate_dir.glob(f'*{model}.C4*.json') if path.is_file())
        stop = root/f'decisions/NOGO-C4.floor.{model}.yaml'
        if family == 'step08' and stop.is_file():
            files.append(stop)
    if family in {'stage2a', 'exploratory-stage2a'}:
        gate_dir = root/'reports/gates' if family == 'stage2a' else output/'reports/gates'
        prefix = 'exploratory-' if family == 'exploratory-stage2a' else ''
        if result.is_file():
            completion = read_json(result)
            for ref in completion['reports'].values():
                path = safe_path(root, ref['path'])
                if file_hash(path) != ref['sha256']:
                    raise Blocked('Refusing to archive a changed Stage 2a gate report')
                files.append(path)
        else:
            files.extend(gate_dir.glob(f'{prefix}{model}.C4*.json'))
            stop = root/f'decisions/NOGO-C4.floor.{model}.yaml'
            if family == 'stage2a' and stop.is_file():
                files.append(stop)
        files.extend(path for path in (output/f'{prefix}degradation').glob('*.json') if path.is_file())
    paths = {str(path.relative_to(root)): path for path in files}
    manifest = {'model': model, 'scope': family, 'git_commit': commit,
                'members': {name: file_hash(path) for name, path in sorted(paths.items())}}
    destination = root/'artifacts/job3-exports'
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination/f'{family}-{model}-{digest(manifest)[:16]}.tar'
    with NamedTemporaryFile(dir=destination, prefix='.partial-stage-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            from io import BytesIO
            with tarfile.open(fileobj=stream, mode='w') as tar:
                encoded = canonical(manifest)+b'\n'
                info = tarfile.TarInfo('stage-manifest.json')
                info.size = len(encoded)
                tar.addfile(info, BytesIO(encoded))
                for name, path in sorted(paths.items()):
                    tar.add(path, arcname=name, recursive=False)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(archive)
            sync_directory(destination)
        finally:
            temporary.unlink(missing_ok=True)
    atomic_bytes(archive.with_suffix('.tar.sha256'), f'{file_hash(archive)}  {archive.name}\n'.encode())
    print(archive, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--commit', required=True)
    parser.add_argument('--devices')
    parser.add_argument('--pre-freeze', action='store_true')
    parser.add_argument('--boundless', action='store_true')
    parser.add_argument('--step8', choices=('rehearse', 'study'))
    parser.add_argument('--stage2a', choices=('prepare', 'rehearse', 'study'))
    parser.add_argument('--test-manifest')
    parser.add_argument('--time-first-fit', action='store_true')
    args = parser.parse_args()
    try:
        raise SystemExit(run(ROOT, args.config, args.commit, devices=args.devices,
                             pre_freeze=args.pre_freeze, boundless=args.boundless, step8=args.step8,
                             stage2a=args.stage2a, test_manifest=args.test_manifest,
                             time_first_fit=args.time_first_fit))
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')
