"""Synthetic B300 execution acceptance, separate from Step 7 scientific gates."""

from importlib.metadata import version
import math
from time import perf_counter
from tempfile import TemporaryDirectory

import torch

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, source_hash
from econ_interp.shared.models.adapters import load_model
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.interventions import LiveInterventions, Site
from econ_mechanistic.shared.target_acceptance import fixture_readout
from econ_mechanistic.stage2a.boundless import Boundless
from econ_mechanistic.stage2a.das import patched, train
from econ_mechanistic.stage2a.donor_cache import DonorCache
from econ_mechanistic.stage2a.step7 import _rotation, immutable_json


METHODS = ('serial', 'cached', 'batched', 'cached_batched')
ROLES = ('a_span', 'answer_position', 'a_final', 'b_final')


def options(method, size, pad):
    if method not in METHODS or type(size) is not int or not 2 <= size <= 32:
        raise Blocked('Declare a Step 7 execution method and a microbatch between 2 and 32')
    return {'method': method, 'microbatch_size': size if 'batched' in method else 1, 'pad_token_id': pad}


def synthetic_rows(spec, count):
    labels = list(fixture_readout(spec))
    result = []
    for i in range(count):
        rows = []
        for side in range(2):
            start = 3 + (i+side) % 2
            width = 2 + i % 3
            size = 32 + (i+side) % 9
            tokens = [1 + (j*3+i+7*side) % 47 for j in range(size)]
            rows.append({'id': f'{i}-{side}', 'split': 'fixture', 'model_revision': spec.revision,
                         'input_ids': tokens, 'answer_position': size-1, 'label_ids': labels[i % 2:]+labels[:i % 2],
                         'sites': {'a': {'span': list(range(start, start+width)), 'final': start+width-1}},
                         'exploratory_sites': {'b_final': size-6}})
        result.append({'recipient': rows[0], 'donor': rows[1], 'target_p_a': .25 if i % 2 else .75})
    return result


def _performance(device, action):
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    value = action()
    torch.cuda.synchronize(device)
    return value, {'seconds': perf_counter()-start, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                   'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)}


def comparison(kernel, site, pairs, instrument, *, execution, sources=None):
    size = execution['microbatch_size']
    instrument.zero_grad(set_to_none=True)
    gaps, logits = [], []
    for offset in range(0, len(pairs), size):
        items = pairs[offset:offset+size]
        outputs = patched(kernel, site, items, instrument=instrument, gradients=True, donor_sources=sources,
                          microbatch_size=size, pad_token_id=execution['pad_token_id'], label_logits=True)
        gap = torch.stack([out['gap'] for out in outputs])
        target = gap.new_tensor([p['target_p_a'] for p in items])
        (torch.nn.functional.binary_cross_entropy_with_logits(gap, target, reduction='sum')/len(pairs)).backward()
        gaps.append(gap.detach().cpu())
        logits.extend(out['label_logits'].detach().cpu() for out in outputs)
    gradient = torch.cat([p.grad.detach().cpu().flatten() for p in instrument.parameters() if p.grad is not None])
    if any(p.grad is not None for p in kernel.model.parameters()):
        raise Blocked('Step 7 parity produced frozen-model gradients')
    return torch.cat(gaps), torch.stack(logits), gradient


def parity_errors(reference, candidate, *, logits_atol, gradient_rtol):
    gaps, labels, gradients = [(a-b).abs().max().item() for a, b in zip(reference, candidate, strict=True)]
    scale = reference[2].abs().max().item()
    relative = gradients/scale if scale > 0 else None
    finite = all(math.isfinite(val) for val in (gaps, labels, gradients, scale))
    return {'gap_error': gaps if finite else None, 'label_logit_error': labels if finite else None,
            'gradient_error': gradients if finite else None, 'gradient_relative': relative if finite else None,
            'reference_gradient_max': scale if finite else None,
            'passed': finite and relative is not None and max(gaps, labels) <= logits_atol and relative <= gradient_rtol}


def _identity(root, spec, settings, pad, size):
    return {'model': spec.name, 'revision': spec.revision, 'tokenizer_revision': spec.tokenizer_revision,
            'git_commit': git_revision(root), 'source_sha256': source_hash(), 'policy_sha256': digest(settings),
            'dtype': 'bfloat16', 'attention': 'eager', 'capability': [10, 3], 'torch': str(torch.__version__),
            'cuda': torch.version.cuda, 'transformers': version('transformers'), 'pyvene': version('pyvene'),
            'microbatch': size, 'pad_token_id': pad}


def accept(root, model, size, *, device='cuda:0', boundless=False):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (10, 3):
        raise Blocked('Job 3 execution acceptance requires a B300')
    job2 = parse_data(safe_path(root, f'job2-config/{model}.yaml').read_bytes())
    spec = load(safe_path(root, job2['model_config']), ModelConfig)
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    from econ_mechanistic.shared.study_job2 import check_receipt
    check_receipt(root, read_json(safe_path(root, job2['target_receipt'])), spec)
    options('serial', size, 0)
    weights, tokenizer = load_model(spec, device)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    settings = policy['analysis']
    preparation = _identity(root, spec, settings, pad, size)
    kernel = LiveInterventions(weights, spec.revision, fixture=True)
    pairs = synthetic_rows(spec, 2*settings['das']['batch_size'])
    seed = policy['seeds']['das'][0]
    from pyvene import LowRankRotatedSpaceIntervention

    reports = {}
    slot = 'boundless' if boundless else 'fixed'
    path = receipt_path(root, spec.name, slot, preparation)
    if path.exists():
        current = read_json(path)
        if current.get('identity') != preparation or current.get('job2_receipt_sha256') != file_hash(
                safe_path(root, job2['target_receipt'])):
            raise Blocked('Existing Job 3 acceptance is outside the requested runtime')
        return path
    limit = settings['job2']['target_batching_tolerance']['bfloat16_logits']
    for role in ROLES:
        layer = spec.n_layers//2
        site = Site(f'{spec.layer_module_path}.{layer}', role)
        with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
            torch.manual_seed(seed)
            instrument = (Boundless(spec.d_model) if boundless else
                          LowRankRotatedSpaceIntervention(embed_dim=spec.d_model, low_rank_dimension=8)).to(device)
        # Boundless holds a full-width parametrization. Reuse one instrument for parity.
        with TemporaryDirectory() as scratch:
            cache = DonorCache(scratch, kernel, site, [p['donor'] for p in pairs], width=spec.d_model,
                               tokenizer_revision=spec.tokenizer_revision, provenance=preparation)
            reference = comparison(kernel, site, pairs, instrument, execution=options('serial', size, pad))
            values = {}
            for method in METHODS:
                execution = options(method, size, pad)
                donors = cache if 'cached' in method else None
                try:
                    actual = reference if method == 'serial' else comparison(
                        kernel, site, pairs, instrument, execution=execution, sources=donors)
                    values[method] = parity_errors(reference, actual,
                        logits_atol=limit,
                        gradient_rtol=settings['job2']['target_acceptance']['gradient_rtol'])
                except (torch.cuda.OutOfMemoryError, Blocked) as exc:
                    values[method] = {'passed': False, 'error': str(exc)}
            del instrument
            fit_settings = {**settings['das'], 'epochs': 1}
            if boundless:
                fit_settings['boundless'] = settings['step7']['boundless']
            updated_reference = None
            for method, measured in values.items():
                if not measured['passed']:
                    continue
                if method != 'serial' and updated_reference is None:
                    measured.update(passed=False, error='Missing serial optimizer reference')
                    continue
                execution = options(method, size, pad)
                donors = cache if 'cached' in method else None
                try:
                    (trained, _), timing = _performance(device, lambda: train(
                        kernel, site, pairs, width=spec.d_model, rank=8, seed=seed, batch_seed=seed,
                        settings=fit_settings, donor_sources=donors, microbatch_size=execution['microbatch_size'],
                        pad_token_id=pad))
                    trained.eval()
                    def score(instrument, *, sources=donors):
                        step = execution['microbatch_size'] if boundless else 1
                        return [out for i in range(0, len(pairs), step) for out in patched(
                            kernel, site, pairs[i:i+step], instrument=instrument, donor_sources=sources,
                            microbatch_size=step, pad_token_id=pad, label_logits=True)]
                    updated, scoring = _performance(device, lambda: score(trained))
                    values_after_update = torch.stack([torch.cat([row['gap'].view(1), row['label_logits']])
                                                       for row in updated]).cpu()
                    if method == 'serial':
                        updated_reference = values_after_update
                    update_error = (values_after_update-updated_reference).abs().max().item()
                    measured['update_logit_error'] = update_error if math.isfinite(update_error) else None
                    measured['passed'] = math.isfinite(update_error) and update_error <= limit
                    if not boundless:
                        live = score(trained, sources=None) if donors is not None else updated
                        scoring_error = max(
                            (left['label_logits']-right['label_logits']).abs().max().item()
                            for left, right in zip(updated, live, strict=True))
                        measured['serial_scoring_logit_error'] = scoring_error if math.isfinite(scoring_error) else None
                    measured.update(timing=timing, scoring=scoring, cold_capture_seconds=cache.capture_seconds,
                                    optimizer_updates=2, scoring_pairs=len(pairs))
                    if boundless and measured['passed']:
                        rank = trained.learned_dimensions()
                        _, random_timing = _performance(device, lambda: score(
                            _rotation(torch.device(device), spec.d_model, rank, seed)))
                        measured['random_scoring'] = random_timing
                        measured['fixture_learned_dimensions'] = rank
                    del trained
                except torch.cuda.OutOfMemoryError as exc:
                    measured.update(passed=False, error=str(exc))
            reports[role] = values
    receipt = {'identity': preparation, 'synthetic': True, 'method_family': slot, 'roles': reports,
               'job2_receipt_sha256': file_hash(safe_path(root, job2['target_receipt']))}
    immutable_json(path, receipt)
    return path


def receipt_path(root, model, family, identity):
    commit = identity['git_commit']
    if not commit:
        raise Blocked('Step 7 execution acceptance requires a deployed Git commit')
    return root/(f'reports/validation/job3-{model}-{family}-{identity["microbatch"]}'
                 f'-{commit[:12]}-{identity["source_sha256"][:12]}.json')


def resolve(root, spec, routes, config, policy, pad, job2_receipt, *, family='fixed', approved_batching=False):
    size, method = config['microbatch'], config['method']
    execution = options(method, size, pad)
    expected = _identity(root, spec, policy, pad, size)
    if not expected['git_commit']:
        raise Blocked('Step 7 execution acceptance requires a deployed Git commit')
    default = receipt_path(root, spec.name, family, expected).relative_to(root)
    path = safe_path(root, config.get(f'{family}_receipt', default))
    value = read_json(path)
    if (not expected['git_commit'] or value.get('identity') != expected or value.get('synthetic') is not True
            or value.get('method_family') != family or value.get('job2_receipt_sha256') != file_hash(job2_receipt)):
        raise Blocked('Missing or stale Job 3 execution acceptance')
    reports = value['roles']
    limit = policy['job2']['target_batching_tolerance']['bfloat16_logits']
    grad = policy['job2']['target_acceptance']['gradient_rtol']
    for role in routes:
        for evidence in reports[role].values():
            if evidence.get('passed') and not verified_metrics(evidence, limit, grad):
                raise Blocked('Job 3 execution receipt lacks qualifying numerical evidence')
    if approved_batching:
        if family != 'fixed' or method not in {'batched', 'cached_batched'}:
            raise Blocked('R1 requires one batched fixed-rank training method for the model')
        drift = {}
        for role in sorted(routes):
            evidence = reports[role][method]
            scoring_error = evidence.get('serial_scoring_logit_error')
            if (type(scoring_error) not in (int, float) or not 0 <= scoring_error <= limit
                    or not verified_metrics(evidence, limit, grad, update_limit=math.inf)):
                raise Blocked('R1 needs measured finite training drift and passing serial scoring')
            drift[role] = evidence['update_logit_error']
        return {**execution, 'serial_scoring': True, 'scoring_batch_size': 1,
                'optimizer_batch_size': policy['das']['batch_size'], 'training_update_logit_error': drift}, path, value
    selected = accepted_method(reports, routes, execution['method'], family=family)
    if selected != execution['method']:
        execution = options('serial', size, pad)
        print(f'Step 7 pre-fit execution fallback: {method} to serial', flush=True)
    return execution, path, value


def verified_metrics(evidence, limit, gradient_limit, *, update_limit=None):
    quantities = {'gap_error': limit, 'label_logit_error': limit,
                  'update_logit_error': limit if update_limit is None else update_limit,
                  'gradient_relative': gradient_limit}
    for key, maximum in quantities.items():
        candidate = evidence.get(key)
        if type(candidate) not in (int, float) or not math.isfinite(candidate) or not 0 <= candidate <= maximum:
            return False
    for role in ('timing', 'scoring'):
        record = evidence.get(role, {})
        seconds = record.get('seconds')
        peak = record.get('peak_allocated_bytes')
        if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
            return False
        if type(peak) is not int or peak <= 0:
            return False
    scale = evidence.get('reference_gradient_max')
    return type(scale) in (int, float) and math.isfinite(scale) and scale > 0


def accepted_method(receipts, roles, requested, *, family='fixed'):
    def passes(candidate):
        return all(receipts[role][candidate].get('passed') is True
                   and 'timing' in receipts[role][candidate] and 'scoring' in receipts[role][candidate]
                   and (family != 'boundless' or 'random_scoring' in receipts[role][candidate])
                   for role in roles)
    if passes(requested):
        return requested
    if passes('serial'):
        return 'serial'
    raise Blocked('Step 7 has no accepted execution method')
