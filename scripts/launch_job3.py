"""Operator launcher for pinned Job 3 runs and stage archives."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, git_revision, read_json, source_hash, write_json
from econ_interp.shared.storage import single_writer
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.pre_freeze import NAME


def run(root, config, commit, *, devices=None, pre_freeze=False, boundless=False, step8=None,
        stage2a=None, test_manifest=None, time_first_fit=False, gpu_pool=None, borrow_devices=None,
        through_step7=False, after_step7=None, confirm_inventory=None):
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
    if through_step7:
        job2_output = root/'artifacts/job2'/model/'frozen'
        with single_writer(output/'.through-step7.lock'):
            with ExitStack() as leases:
                if gpu_pool:
                    from econ_mechanistic.stage2a.fit_queue import gpu_lease

                    for device in sorted(set([job2['device'], *(devices.split(',') if devices else [])])):
                        lease = gpu_lease(gpu_pool, device)
                        if lease is None:
                            raise Blocked(f'{device} already belongs to another run in this GPU pool')
                        leases.enter_context(lease)
                for script in ('step04_localize.py', 'step05_route.py'):
                    command = [sys.executable, str(root/'scripts'/script), '--config',
                               str(safe_path(root, settings['job2'])), '--output', str(job2_output)]
                    status = subprocess.run(command, cwd=root, check=False).returncode
                    if status:
                        return status
            return run(root, config, commit, devices=devices, gpu_pool=gpu_pool, borrow_devices=borrow_devices)
    if after_step7:
        if borrow_devices:
            raise Blocked('Name every GPU for the sealed route with --devices')
        slots = devices.split(',') if devices else [job2['device']]
        with single_writer(output/'.after-step7.lock'), ExitStack() as leases:
            if gpu_pool:
                from econ_mechanistic.stage2a.fit_queue import gpu_lease

                for device in sorted({job2['device'], *slots}):
                    lease = gpu_lease(gpu_pool, device)
                    if lease is None:
                        raise Blocked(f'{device} already belongs to another run in this GPU pool')
                    leases.enter_context(lease)
            return run_after_step7(root, settings, commit, output, model, after_step7, confirm_inventory, devices)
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
    if gpu_pool:
        command.extend(['--gpu-pool', gpu_pool])
    if borrow_devices:
        command.extend(['--borrow-devices', borrow_devices])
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


def run_after_step7(root, step7, commit, output, model, bindings_name, confirm_inventory, devices=None):
    from econ_mechanistic.shared.study_confirmation import compile_manifest, descriptor
    from econ_mechanistic.shared.study_job3 import FOUR_JOB_AUTHORITY, user_rule
    from econ_mechanistic.shared.study_job3_reports import validate_winner
    from econ_mechanistic.stage2a import secondary_plan
    from econ_mechanistic.stage2a.step7 import immutable_json

    files = read_json(safe_path(root, 'prereg/frozen.json'))['files']
    record = secondary_plan.verified(root, model)[1] if FOUR_JOB_AUTHORITY in files else None
    alone = record is not None and not record['main_winner']
    winner = None if alone else validate_winner(root, model)[1]
    bindings = parse_data(safe_path(root, bindings_name).read_bytes())
    required = {'design', 'heuristics', 'profile_scores', 'degradation'}
    optional = {'whole_line_degradation_authority', 'audit_projection'}
    if not required <= bindings.keys() <= required | optional:
        raise Blocked('Declare the frozen Stage 2a input paths for this model')
    design = descriptor(root, bindings['design'], files)
    for name in required - {'design'}:
        if file_hash(safe_path(root, bindings[name])) != files.get(bindings[name]):
            raise Blocked(f'Stage 2a input differs from the freeze: {bindings[name]}')
    if alone or winner['replay']['winner']['job']['site']['role'] == 'a_span':
        path, _ = user_rule(root, bindings.get('whole_line_degradation_authority'),
                            'job3_whole_line_degradation')
        if files.get(str(path.relative_to(root))) != file_hash(path):
            raise Blocked('Whole-line damage approval must be frozen')
    configs = output/'stage-configs'

    def bind(name, value):
        path = configs/f'{name}.json'
        immutable_json(path, value)
        return str(path.relative_to(root))

    common = {**{name: design[name] for name in ('ledger', 'storage_policy')},
              'design': bindings['design'], 'source_sha256': source_hash()}
    if alone:
        procedure = bind('secondary-procedure', {**common, 'secondary': {'degradation': bindings['degradation']}})
    else:
        config = bind('prepare', {'job2': step7['job2']})
        status = launch_stage2a(root, root/config, commit, output, model, 'prepare', None)
        if status:
            return status
        readouts = read_json(output/'train-readouts/stage2a-readouts.json')
        methods = {name: bindings[name] for name in bindings if name not in {'design', 'audit_projection'}}
        methods['readouts'] = readouts['readouts']
        procedure = bind('procedure', {
            **common, 'stage2a': methods,
            'readiness': str((output/'exploratory-validation-rehearsal/readiness.json').relative_to(root)),
            **({'rank1_polarity': readouts['rank1_polarity']} if readouts.get('rank1_polarity') else {}),
            **({'audit_projection': bindings['audit_projection']} if 'audit_projection' in bindings else {}),
        })
    manifests = {split: compile_manifest(root, model, procedure, split=split) for split in ('test', 'validation')}
    paths = {split: bind(f'{split}-manifest', value) for split, value in manifests.items()}
    configs_by_split = {split: bind(split, {'job2': step7['job2'], 'procedure': procedure, 'manifest': name})
                        for split, name in paths.items()}
    if not alone:
        human4 = bind('human4', {**step7, 'confirmation_manifest': paths['test']})
        status = run(root, human4, commit)
        if status:
            return status
    status = launch_stage2a(root, root/configs_by_split['validation'], commit, output, model, 'rehearse', paths['test'],
                            devices=devices, secondary_only=alone)
    if status:
        return status
    manifest = manifests['test']
    print({'model': model, 'main_winner': not alone, 'selection': winner['selection'] if winner else None,
           'secondary_entrants': sorted(record['entries']) if record else [], 'sealed_units': len(manifest['units']),
           'span_drops': manifest.get('span_drops'), 'inventory_sha256': manifest['inventory_sha256'],
           'winner_sha256': manifest['winner_sha256'], 'procedure_sha256': manifest['procedure_sha256']}, flush=True)
    if confirm_inventory != manifest['inventory_sha256']:
        print('Validation rehearsal finished. Exact --confirm-inventory SHA-256 is required for Step 8.', flush=True)
        return 2
    return launch_stage2a(root, root/configs_by_split['test'], commit, output, model, 'study', None,
                          devices=devices, secondary_only=alone)


def run_fixture_chain(root, config, output, *, checkpoint=lambda _step: None):
    """Exercise the fixture drivers with a sealed inventory and verified stage receipts."""
    from econ_interp.shared.io import digest
    from econ_mechanistic.shared import fixture_drivers, fixture_followup
    from econ_mechanistic.stage2a.step7 import immutable_json

    if config.get('purpose') != 'fixture' or set(config.get('stages', ())) != {str(i) for i in range(4, 11)}:
        raise Blocked('Provide a fixture config for every stage from 4 through 10')
    output = Path(output).resolve()
    common = config['stages']['4']
    if (output.is_relative_to(root) and not output.is_relative_to(root/'reports/fixtures')
            or any(settings.get('purpose') != 'fixture' or any(settings[key] != common[key] for key in ('model', 'seed'))
                   for settings in config['stages'].values())):
        raise Blocked('Use a single tiny fixture model with an isolated fixture output')
    operations = {4: fixture_drivers.localize, 5: fixture_drivers.route, 6: fixture_drivers.probe,
                  7: fixture_drivers.train_das, 8: fixture_drivers.measure_once,
                  9: fixture_followup.cells, 10: fixture_followup.necessity}
    with single_writer(output/'.fixture-chain.lock'):
        freeze = output/'fixture-freeze.json'
        binding = {'purpose': 'fixture', 'stage_inputs_sha256': digest(config['stages']),
                   'gate_settings_sha256': file_hash(root/'config/gates.yaml'),
                   'scientific_settings_sha256': file_hash(root/'config/scientific-spec.yaml')}
        if not freeze.is_file():
            immutable_json(freeze, binding)
            checkpoint(3)
        else:
            immutable_json(freeze, binding)
        previous = file_hash(freeze)
        for step, operation in operations.items():
            receipt = output/f'fixture-step{step:02d}.receipt.json'
            path = output/f'fixture-step{step:02d}.json'
            if receipt.is_file():
                if read_json(receipt) != {'previous_sha256': previous, 'result_sha256': file_hash(path)}:
                    raise Blocked(f'Fixture Step {step} receipt changed')
            else:
                context = fixture_drivers.Fixture(config['stages'][str(step)], output, root)
                result = operation(context) if not path.is_file() else read_json(path)['result']
                context.artifact(path.name, {'analysis': 'fixture', 'scientific_pass': False, 'step': step,
                                             'input_sha256': digest(context.config), 'result_sha256': digest(result),
                                             'result': result})
                checkpoint(step)
                immutable_json(receipt, {'previous_sha256': previous, 'result_sha256': file_hash(path)})
            previous = file_hash(receipt)
            if step == 8 and read_json(path)['result']['fixture_full_site_floor'] != 'PASS':
                raise Blocked('Fixture full-site floor stopped Steps 9 and 10')
    return previous


def launch_stage2a(root, config, commit, output, model, route, test_manifest, *, devices=None, secondary_only=False):
    from econ_interp.shared.io import read_json

    folder = {'prepare': 'train-readouts', 'rehearse': 'exploratory-validation-rehearsal',
              'study': 'confirmation'}[route]
    output /= folder
    exploratory = route == 'rehearse'
    prefix = 'exploratory-' if exploratory else ''
    family = 'train-readouts' if route == 'prepare' else f"{prefix}{'secondary' if secondary_only else 'stage2a'}"
    commands = [('step10_necessity.py', ['--prepare'])] if route == 'prepare' else [
        ('step08_confirm.py', [f'--{route}']),
        ('step09_cells.py', [f'--{route}']),
        ('step10_necessity.py', [f'--{route}']),
    ]
    if secondary_only:
        commands = [command for command in commands if command[0] != 'step09_cells.py']
    if exploratory and not secondary_only:
        commands.append(('step10_necessity.py', ['--seal-readiness', '--test-manifest', test_manifest]))
    statuses = []
    with single_writer(output/'.launcher.lock'):
        for script, args in commands:
            command = [sys.executable, str(root/'scripts'/script), '--config', str(config), '--output', str(output), *args]
            if devices and args[0] in {'--study', '--rehearse'}:
                command.extend(['--devices', devices])
            result = subprocess.run(command, cwd=root, check=False)
            status = result.returncode
            if script == 'step08_confirm.py' and status == 0 and not secondary_only:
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
    if family in {'stage2a', 'exploratory-stage2a', 'secondary', 'exploratory-secondary'}:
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
        files.extend(path for path in [
            *(root/f'prereg/{folder}/{model}.json' for folder in ('secondary-selection', 'job4-selection')),
            *(root/'decisions').glob(f'NOGO-C1.*.{model}.yaml')] if path.is_file())
        winner = root/winner_name(root, model)
        if winner.is_file():
            files.append(winner)
        human4 = root/f'decisions/HUMAN-4.{model}.json'
        if human4.is_file():
            files.append(human4)
            selection = root/f'prereg/job4-selection/{model}.json'
            if selection.is_file():
                files.append(selection)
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
    files.extend(path for path in output.glob('*degradation/*.json') if path.is_file())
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
    parser.add_argument('--commit')
    parser.add_argument('--devices')
    parser.add_argument('--pre-freeze', action='store_true')
    parser.add_argument('--boundless', action='store_true')
    parser.add_argument('--step8', choices=('rehearse', 'study'))
    parser.add_argument('--stage2a', choices=('prepare', 'rehearse', 'study'))
    parser.add_argument('--test-manifest')
    parser.add_argument('--time-first-fit', action='store_true')
    parser.add_argument('--gpu-pool')
    parser.add_argument('--borrow-devices')
    chains = parser.add_mutually_exclusive_group()
    chains.add_argument('--through-step7', action='store_true')
    chains.add_argument('--after-step7', metavar='FROZEN_STAGE2A_BINDINGS')
    chains.add_argument('--fixture-chain', type=Path, metavar='ISOLATED_OUTPUT')
    parser.add_argument('--confirm-inventory')
    args = parser.parse_args()
    if (args.through_step7 or args.after_step7) and any((args.pre_freeze, args.boundless, args.time_first_fit,
                                                        args.step8, args.stage2a, args.test_manifest)):
        parser.error('Choose one launch route')
    if args.confirm_inventory and not args.after_step7:
        parser.error('--confirm-inventory requires --after-step7')
    try:
        if args.fixture_chain:
            config = parse_data(Path(args.config).read_bytes())
            print(run_fixture_chain(ROOT, config, args.fixture_chain))
            raise SystemExit(0)
        if not args.commit:
            parser.error('--commit is required for study routes')
        raise SystemExit(run(ROOT, args.config, args.commit, devices=args.devices,
                             pre_freeze=args.pre_freeze, boundless=args.boundless, step8=args.step8,
                             stage2a=args.stage2a, test_manifest=args.test_manifest,
                             time_first_fit=args.time_first_fit, gpu_pool=args.gpu_pool,
                             borrow_devices=args.borrow_devices, through_step7=args.through_step7,
                             after_step7=args.after_step7, confirm_inventory=args.confirm_inventory))
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')
