#!/usr/bin/env python3
"""Exploratory D76 Step 6 in its own checkout, with read-only Steps 4–5 evidence."""
import argparse
from importlib.metadata import version
from pathlib import Path
import os
import signal
import sys
from uuid import uuid4
from threading import Event

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, execution_scope, no_go
from econ_interp.shared.io import canonical, digest, file_hash, git_revision, read_json, write_json
from econ_interp.shared.models.adapters import load_model
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.reports.review import _publish
from econ_interp.shared.storage import policy_from_env, single_writer
from econ_interp.shared.storage_async import UploadLedger, options, transport
from econ_interp.shared.upload_watch import serve
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared import pre_freeze
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.shared.packed_handoff import bind_steps
from econ_mechanistic.shared.study_job2 import _selected_collected, check_receipt
from econ_mechanistic.stage1 import packed_archive, packed_capture, packed_context, packed_probe
from econ_mechanistic.stage1.capture_stats import CaptureShape
from econ_mechanistic.stage1.packed_smoke import attention_timing, restore_check
from econ_mechanistic.stage1.study_probe import load_design


def checked_bundle(root, upstream, config):
    model = config['model']
    pre_freeze.authorize(root, model)
    no_go(upstream)
    snapshot = pre_freeze.handoff(upstream, config, create=False)
    if snapshot['eligibility']['status'] != 'ELIGIBLE':
        raise Blocked('Packed capture needs a Job 1 model eligible under D75')
    snapshot_hash = file_hash(safe_path(upstream, pre_freeze.snapshot_path(model)))
    design_name = pre_freeze.probe_path(model)
    design_seal = pre_freeze.seal_probe(upstream, model, step=6)
    for name in ('config/gates.yaml', 'config/scientific-spec.yaml', config['model_config']):
        if file_hash(safe_path(root, name)) != snapshot['files'].get(name):
            raise Blocked('Step 6 and Steps 4–5 use different scientific inputs')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    methods = policy['analysis']['job2']
    if ('probe_profiles_and_number_geometry' in methods['pending_study_rules']
            or methods.get('probe_design') != 'frozen_development_targets_v1'):
        raise Blocked('Step 6 needs the resolved design and target rules')
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    spec = load(safe_path(root, config['model_config']), ModelConfig)
    if model != spec.name or config['probe']['archive']['dtype'] != 'bfloat16':
        raise Blocked('Incorrect D76 model or archive precision')
    bundle = load_design(upstream, config, spec, gates, freeze=design_seal['files'])
    identity = {'model': model, 'model_revision': spec.revision, 'tokenizer_revision': spec.tokenizer_revision,
                'steps45_commit': git_revision(upstream), 'step6_commit': git_revision(root),
                'upstream_snapshot_sha256': snapshot_hash, 'probe_seal_sha256': file_hash(upstream/design_name),
                'fit_recovery': snapshot['fit_recovery']['decision'], 'analysis': 'exploratory',
                'causal_headline': snapshot['eligibility'].get('causal_headline'), 'seed': config['seed']}
    if not identity['steps45_commit'] or not identity['step6_commit']:
        raise Blocked('Study execution needs source and capture commit IDs')
    return spec, bundle, identity, gates, policy['analysis']['probes']


def checked_gpu(root, config, spec):
    import torch

    receipt = check_receipt(root, read_json(safe_path(root, config['target_receipt'])), spec)
    device = config['device']
    if (not device.startswith('cuda:') or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device) != (10, 3)
            or torch.__version__ != receipt['target']['torch'] or torch.version.cuda != receipt['target']['cuda']
            or version('transformers') != receipt['target']['transformers']
            or version('pyvene') != receipt['backend']['version']):
        raise Blocked('Packed capture runtime does not match B300 acceptance')
    return receipt, {'gpu': torch.cuda.get_device_name(device), 'python': sys.version.split()[0],
                     'packages': {name: version(name) for name in ('torch', 'transformers', 'pyvene', 'safetensors')}}


def capture(root, upstream, output, config, storage, settings, ledger, *, smoke):
    spec, bundle, identity, _, _ = checked_bundle(root, upstream, config)
    if (upstream/pre_freeze.CONTINUATION_AUTHORITY).is_file():
        if file_hash(safe_path(root, pre_freeze.CONTINUATION_AUTHORITY)) != file_hash(safe_path(upstream, pre_freeze.CONTINUATION_AUTHORITY)):
            raise Blocked('Step 6 requires matching O29 authority')
        source = upstream/f'artifacts/job2/{config["model"]}/{pre_freeze.NAME}'
        smoke_binding = output.parent/'exploratory-packed-smoke/exploratory-step06-binding.json'
        localization_only = (not (source/'step05.json').is_file() if smoke or not smoke_binding.is_file()
                             else read_json(smoke_binding)['probe'] == 'blocked_missing_routing')
        binding, _ = bind_steps(upstream, config['model'], producer_commit=identity['steps45_commit'],
                                step6_commit=identity['step6_commit'], output=output,
                                localization_only=localization_only)
        identity['steps45_binding'] = binding
    receipt, runtime = checked_gpu(root, config, spec)
    size = settings['attention_smoke']['prompts']
    selected = packed_capture.select_rows(bundle, size if smoke else None)
    collected = _selected_collected(upstream, config['score_directories'], {row['id'] for row in selected}, spec)
    rows = packed_context.enrich_rows(selected, collected)
    model, _ = load_model(spec, config['device'])
    shape = CaptureShape.from_model(model, boundaries(spec.architecture, spec.n_layers, spec.layer_module_path))
    kernel = LiveInterventions(model, spec.revision, authorize=bundle['authorized'])
    identity.update({'runtime': runtime, 'parity_sha256': digest(receipt), 'operator_config': config})
    timing_id = digest([identity, settings, [row['id'] for row in rows] if smoke else size])
    if smoke:
        timing = attention_timing(output, rows, shape, kernel, settings, identity_sha256=timing_id)
    else:
        timing = read_json(output.parent/'exploratory-packed-smoke/exploratory-attention-timing.json')
        selected_ids = [row['id'] for row in packed_capture.select_rows(bundle, size)]
        if (timing['run_sha256'] != digest([identity, settings, selected_ids])
                or timing['prompt_count'] != size):
            raise Blocked('Run the same-commit twenty-prompt check before full capture')
        smoke_output = output.parent/'exploratory-packed-smoke'
        smoke_receipt = read_json(smoke_output/'exploratory-restore-check.json')
        smoke_capture = read_json(smoke_output/'exploratory-capture-complete.json')
        smoke_config = read_json(smoke_output/'exploratory-capture-config.json')
        expected = {**identity, 'attention_timing': timing}
        if (smoke_receipt['status'] != 'RESTORE_MATCH' or smoke_receipt['prompts'] != size
                or smoke_capture['status'] != 'CAPTURE_VERIFIED'
                or smoke_receipt['run_sha256'] != smoke_capture['run_sha256']
                or smoke_capture['run_sha256'] != digest(smoke_config)
                or any(smoke_config.get(key) != val for key, val in expected.items())):
            raise Blocked('The twenty-prompt smoke restore has not passed')
    identity['attention_timing'] = timing
    private = [storage.bucket, storage.owner, os.environ.get('Y1_STEP6_SNS_TOPIC'),
               *(os.environ.get(name) for name in ('AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'))]

    def make_context(path, configs, estimate, positions):
        return packed_context.context_pack(path, upstream, model=spec.name, identity=configs, rows=rows,
                                          positions=positions, design=bundle['design'], receipt=receipt,
                                          estimate=estimate, pilot_fit={'development_fit': bundle['fit'],
                                                                       'draws': bundle['geometry_draws']},
                                          code_root=root, forbidden=private)

    result = packed_capture.run_capture(output, rows, shape, kernel, ledger, storage, settings, identity,
                                        attention=timing['include_attention'], make_context=make_context,
                                        forbidden=private)
    if smoke:
        return restore_check(output, result, ledger, storage, transport(storage))
    return result


def probe(root, upstream, output, config, storage, ledger=None):
    model = config['model']
    binding, sites = bind_steps(upstream, model, producer_commit=git_revision(upstream),
                                step6_commit=git_revision(root), output=output)
    if not sites:
        raise Blocked('Step 6 probe needs at least one routed site')
    spec, bundle, identity, gates, settings = checked_bundle(root, upstream, config)
    if 'verdicts' in binding:
        identity['steps45_binding'] = binding
    recorded = read_json(output/'exploratory-capture-config.json')
    capture = read_json(output/'exploratory-capture-complete.json')
    if (capture['status'] != 'CAPTURE_VERIFIED' or capture['run_sha256'] != digest(recorded)
            or any(recorded.get(key) != value for key, value in identity.items())
            or recorded['operator_config'] != config
            or recorded['remote_policy_sha256'] != digest(storage.model_dump())):
        raise Blocked('Capture is outside the bound Step 6 model or design')
    path = output/'exploratory-step06.json'
    if path.exists():
        old = read_json(path)
        if old.get('binding') != binding or old.get('capture_sha256') != digest(capture):
            raise Blocked('Existing probe result belongs to other evidence')
        return old
    train, validation = bundle['train'], bundle['validation']
    replayed, downloads = packed_probe.features(output, capture, train, validation, sites, transport(storage))

    def span(site, values):
        return packed_probe.export_span(output, site, (train, validation), values, ledger, storage)

    sites = packed_probe.analyze(replayed, train, validation, bundle, gates, settings, seed=config['seed'],
                                 publish_span=span)
    result = {'decision': 'WRITTEN', 'analysis': 'exploratory', 'interpretation': 'correlational', 'before_freeze': True,
              'model': spec.name, 'binding': binding, 'fit_recovery': identity['fit_recovery'],
              'causal_headline': identity['causal_headline'], 'capture_sha256': digest(capture),
              'probe_downloads': downloads, 'sites': sites}
    _publish(path, canonical(result)+b'\n')
    return result


def close(upstream, output, config, storage, ledger):
    from types import SimpleNamespace

    capture = read_json(output/'exploratory-capture-complete.json')
    source = upstream/f'artifacts/job2/{config["model"]}/{pre_freeze.NAME}'
    indexes = []
    for ref in capture['objects']:
        name = ref['key'].rsplit('/', 1)[-1]
        if name.endswith('.index.json'):
            path = safe_path(output, name)
            if file_hash(path) != ref['sha256']:
                raise Blocked('Packed index changed before closing')
            value = read_json(path)
            indexes.append((output/value['payload']['file'], value))
    if not indexes:
        raise Blocked('Cannot close an empty Step 6 archive')
    sample = indexes[0][1]
    height = len(sample['layers'])
    width = sample['tensor_entries']['mean']['shape'][-1]
    shape = SimpleNamespace(outputs=tuple(range(height)), width=width)
    moments = packed_archive.merge_stats(output, indexes, shape, sidecars=True)
    current = {name: source/name for name in packed_context.STEP45_FILES if (source/name).is_file()}
    recorded = read_json(output/'exploratory-capture-config.json')
    if git_revision(upstream) != recorded['steps45_commit']:
        raise Blocked('Closing pack requires the original Steps 4–5 checkout')
    binding = recorded.get('steps45_binding')
    localization_only = bool(binding and binding['probe'] == 'blocked_missing_routing')
    if localization_only:
        current = {name: path for name, path in current.items() if str(path.relative_to(upstream)) in binding['files']}
    required = {'step04.json'} if localization_only else {'step04.json', 'step05.json'}
    if required - current.keys():
        raise Blocked('Closing pack is missing its bound localization or routing result')
    if binding:
        checked, sites = bind_steps(upstream, config['model'], producer_commit=recorded['steps45_commit'],
                                    step6_commit=recorded['step6_commit'], output=output,
                                    localization_only=localization_only)
        if checked != binding:
            raise Blocked('Closing pack requires the original O29 binding')
    else:
        sites = read_json(current['step05.json'])['result']['sites']
    if sites:
        probe_path = output/'exploratory-step06.json'
        if not probe_path.is_file():
            raise Blocked('Closing pack waits for the routed Step 6 probe')
        if binding and (read_json(probe_path).get('binding') != binding
                        or read_json(probe_path).get('capture_sha256') != digest(capture)):
            raise Blocked('Closing pack requires the probe from this capture')

    probes = {name: output/name for name in ('exploratory-step06.json', 'exploratory-step06-binding.json')
              if (output/name).is_file()}
    logs = {action: output/f'exploratory-{action}.log' for action in ('capture', 'probe', 'upload')
            if (output/f'exploratory-{action}.log').is_file()}
    span = output/'span-sites'
    # Include versioned span-feature transfer objects if a probe generated them.
    with ledger.db() as db:
        prefix = str(span.resolve())+'/'
        import json
        extra = [json.loads(row['ref']) for row in db.execute(
            "SELECT ref FROM uploads WHERE substr(path,1,?)=? AND state='LOCAL_EVICTABLE'", (len(prefix), prefix))]
    objects = [*capture['objects'], *extra]
    tar = output/'exploratory-closing.tar'
    packed_context.closing_pack(tar, upstream=current, probes=probes,
                               moments={split: output/ref['file'] for split, ref in moments.items()},
                               logs=logs, objects=objects,
                               forbidden=(storage.bucket, storage.owner, os.environ.get('Y1_STEP6_SNS_TOPIC')))
    refs = [packed_capture.enqueue(ledger, storage, p) for p in (tar, tar.with_suffix('.tar.sha256'))]
    ledger.wait(scope=output)
    result = {'analysis': 'exploratory', 'status': 'ALL_FILES_VERIFIED',
              'run_sha256': capture['run_sha256'], 'closing': refs}
    if binding:
        result.update(binding_sha256=digest(binding), verdicts=binding['verdicts'], probe=binding['probe'])
    _publish(output/'exploratory-upload-complete.json', canonical(result)+b'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('capture', 'smoke', 'probe', 'serve', 'close', 'status'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--steps45-root', required=True, type=Path)
    parser.add_argument('--restart', action='store_true', help='Retry a recoverable capture process exit')
    parser.add_argument('--smoke-scope', action='store_true', help='Use the independent smoke upload scope')
    args = parser.parse_args()
    root, upstream = ROOT, args.steps45_root.resolve()
    if root == upstream:
        raise Blocked('Step 6 requires a second checkout')
    config = parse_data(safe_path(root, f'job2-config/{args.model}.yaml').read_bytes())
    if args.model != config['model']:
        raise Blocked('Step 6 model and operator config disagree')
    pre_freeze.authorize(root, args.model)
    settings = parse_data(safe_path(root, 'config/run/step6-packed.yaml').read_bytes())
    smoke = args.smoke_scope or args.action == 'smoke'
    leaf = 'exploratory-packed-smoke' if smoke else 'exploratory-packed'
    output = root/f'artifacts/job2/{args.model}/{leaf}'
    if args.action == 'status':
        path = output/'exploratory-upload-status.json'
        result = read_json(path) if path.exists() else {'state': 'NOT_STARTED'}
        result['capture_verified'] = (output/'exploratory-capture-complete.json').is_file()
        result['probe_written'] = (output/'exploratory-step06.json').is_file()
        result['restored'] = (output/'exploratory-restore-check.json').is_file()
        print(canonical(result).decode())
        return
    storage = policy_from_env()
    if storage.backend != 's3':
        raise Blocked('Packed development capture requires the private S3 destination')
    prefix = storage.prefix
    if (root/pre_freeze.CONTINUATION_AUTHORITY).is_file():
        prefix = f'{prefix}/{git_revision(root)}'
    storage = storage.model_copy(update={'prefix': f'{prefix}/{args.model}/{leaf}',
                                         'transfer_interval_seconds': None})
    ledger = UploadLedger(root/options()['ledger_path'])
    output.mkdir(parents=True, exist_ok=True)
    with execution_scope('job2.step06', args.model):
        if args.action == 'serve':
            stop = Event()
            for signum in (signal.SIGTERM, signal.SIGINT):
                signal.signal(signum, lambda *_: stop.set())
            serve(args.model, output, ledger, storage, settings['upload'], stop=stop,
                  topic=None if smoke else os.environ.get('Y1_STEP6_SNS_TOPIC'))
            return
        with single_writer(output/'action.lock'):
            if args.action in ('capture', 'smoke'):
                marker = output/'exploratory-capture-error.json'
                if marker.exists():
                    if (ledger.status(scope=output)['status'] == 'FAILED'
                            or (output/'exploratory-nonfinite.json').exists()):
                        raise Blocked('A terminal upload error or non-finite capture requires operator review')
                    if not args.restart:
                        raise Blocked('Use --restart after correcting the recorded capture error')
                    marker.rename(output/f'exploratory-capture-error-{uuid4().hex}.json')
                try:
                    result = capture(root, upstream, output, config, storage, settings, ledger, smoke=smoke)
                except Exception as exc:
                    write_json(output/'exploratory-capture-error.json', {'error_type': type(exc).__name__})
                    raise
            elif args.action == 'probe' and not smoke:
                result = probe(root, upstream, output, config, storage, ledger)
            elif args.action == 'close' and not smoke:
                result = close(upstream, output, config, storage, ledger)
            else:
                raise Blocked('Smoke output cannot be probed or used as the study closing pack')
    print(canonical(result).decode())


if __name__ == '__main__':
    try:
        main()
    except Blocked as exc:
        print(f'BLOCKED {exc}', file=sys.stderr)
        raise SystemExit(2)
