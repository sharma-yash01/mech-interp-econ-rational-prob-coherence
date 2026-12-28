"""Validate the pinned pyvene apparatus on tiny synthetic inputs on a B300."""
from copy import deepcopy
from functools import wraps
from importlib.metadata import version
from inspect import signature
import math
from pathlib import Path

import torch

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, source_hash, write_json
from econ_interp.shared.models.adapters import load_model
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.interventions import LiveInterventions, Site, tensor
from econ_mechanistic.stage1.routing import knockout


# Answer-position edges to every synthetic token after the first.
KNOCKOUT = [1, 2, 3]
GAP_QUANTITIES = {'self_swap', 'reference_swap', 'instrument_logit', 'knockout', 'cleanup'}


def fixture_readout(spec):
    # On the pinned Qwen3 reference, IDs 20/21 move together after the bf16 swap.
    # Use the verified binary readout for this fixture, with no search over tokens.
    if spec.architecture == 'qwen3':
        return list(spec.verified_label_ids['binary'])
    return [20, 21]


def parity(kernel, first_layer, next_attention, *, gap_atol, gradient_rtol, seed, label_ids=(20, 21)):
    """Independent eager hook references for swap, gradient and attention edge masking.

    Each check compares the pyvene path with a hand-written hook. A reference that
    leaves the gap unchanged cannot show agreement, so the reference swap and
    knockout must each move the gap by more than gap_atol.
    """
    from pyvene import LowRankRotatedSpaceIntervention

    if not all(type(x) in {float, int} and math.isfinite(x) and x > 0 for x in (gap_atol, gradient_rtol)):
        raise ValueError('Record positive gap and gradient tolerances before running parity')
    model = kernel.model
    module = model.get_submodule(first_layer)
    attention = model.get_submodule(next_attention)
    common = {'split': 'fixture', 'model_revision': kernel.revision, 'answer_position': 4,
              'label_ids': list(label_ids), 'sites': {'a': {'span': [1, 2], 'final': 2, 'numbers': [1]}}}
    recipient = {**common, 'id': 'synthetic-recipient', 'input_ids': [10, 11, 12, 13, 14]}
    donor = {**common, 'id': 'synthetic-donor', 'input_ids': [10, 31, 32, 13, 14]}
    site = Site(first_layer, 'a_final')
    source = []
    handle = module.register_forward_hook(lambda mod, args, out: source.append(tensor(out)[:, [2]].detach().clone()))
    try:
        kernel.baseline(donor)
    finally:
        handle.remove()
    baseline = kernel.baseline(recipient)['gap']
    self_swap = kernel.patch(recipient, recipient, site)['gap']

    def with_reference(instrument=None):
        def replace(mod, args, out):
            h = tensor(out)
            changed = h.clone()
            changed[:, [2]] = source[0] if instrument is None else instrument(h[:, [2]].float(), source[0].float()).to(h.dtype)
            return (changed, *out[1:]) if isinstance(out, tuple) else changed

        handle = module.register_forward_hook(replace)
        try:
            return kernel.readout(kernel.forward(recipient), recipient)['gap']
        finally:
            handle.remove()

    expected_swap = with_reference()
    actual_swap = kernel.patch(recipient, donor, site)['gap']
    device = next(model.parameters()).device
    with torch.random.fork_rng(devices=[device] if device.type == 'cuda' else []):
        torch.manual_seed(seed)
        instrument = LowRankRotatedSpaceIntervention(embed_dim=model.config.hidden_size, low_rank_dimension=1).to(device)
    reference = deepcopy(instrument)
    expected_gradient = with_reference(reference)
    actual_gradient = kernel.patch(recipient, donor, site, instrument=instrument, gradients=True)['gap']
    expected_gradient.backward()
    actual_gradient.backward()
    gradients = [(left.grad, right.grad) for left, right in zip(reference.parameters(), instrument.parameters())]
    if any(x is None or y is None or not torch.isfinite(x).all() or not torch.isfinite(y).all() for x, y in gradients):
        raise Blocked('Missing or nonfinite intervention gradients')
    if not any(torch.any(y != 0.) for _, y in gradients) or any(p.grad is not None for p in model.parameters()):
        raise Blocked('Expected nonzero instrument gradients on a frozen language model')
    forward = attention.forward
    signature_ = signature(forward)
    had_override = 'forward' in vars(attention)

    @wraps(forward)
    def reference_knockout(*args, **kwargs):
        bound = signature_.bind_partial(*args, **kwargs)
        mask = bound.arguments['attention_mask'].clone()
        mask[..., 4, KNOCKOUT] = torch.finfo(mask.dtype).min
        bound.arguments['attention_mask'] = mask
        return forward(*bound.args, **bound.kwargs)

    attention.forward = reference_knockout
    try:
        expected_knockout = kernel.baseline(recipient)['gap']
    finally:
        if had_override:
            attention.forward = forward
        else:
            del attention.forward
    actual_knockout = knockout(kernel, recipient, [next_attention], KNOCKOUT)['gap']
    if hasattr(attention, 'y1_attention_mask') or module._forward_hooks:
        raise Blocked('Intervention hooks were left installed')
    errors = {name: float((x-y).detach().abs()) for name, x, y in (
        ('self_swap', self_swap, baseline), ('reference_swap', actual_swap, expected_swap),
        ('instrument_logit', actual_gradient, expected_gradient), ('knockout', actual_knockout, expected_knockout),
        ('cleanup', kernel.baseline(recipient)['gap'], baseline))}
    gradient_error = max(float((x-y).abs().max()) for x, y in gradients)
    scale = max(float(x.abs().max()) for x, _ in gradients)
    relative = gradient_error/scale if scale else math.inf
    effects = {'reference_swap': float((expected_swap-baseline).detach().abs()),
               'knockout': float((expected_knockout-baseline).detach().abs())}
    agreed = all(math.isfinite(x) and x <= gap_atol for x in errors.values()) and relative <= gradient_rtol
    # Agreement within gap_atol says nothing unless the reference moves the gap by more than gap_atol.
    informative = all(math.isfinite(x) and x > gap_atol for x in effects.values())
    return {'decision': 'PASS' if agreed and informative else 'FAIL', 'gap_errors': errors,
            'gradient_max_abs': gradient_error, 'gradient_reference_max_abs': scale, 'gradient_relative': relative,
            'reference_effects': effects, 'informative': informative,
            'fixture': {'recipient_input_ids': recipient['input_ids'], 'donor_input_ids': donor['input_ids'],
                        'label_ids': common['label_ids'], 'answer_position': common['answer_position'],
                        'swap_position': common['sites']['a']['final'], 'knockout_positions': KNOCKOUT,
                        'swap_module': first_layer, 'knockout_module': next_attention, 'seed': seed}}


def tolerances(root):
    """The recorded apparatus tolerances; receipts and admission compare against these."""
    from econ_interp.shared.config_data import parse_data

    recorded = parse_data(safe_path(Path(root), 'config/scientific-spec.yaml').read_bytes())['analysis']['job2'].get(
        'target_acceptance') or {}
    value = {key: recorded.get(key) for key in ('gap_atol', 'gradient_rtol')}
    if not all(type(x) in {float, int} and math.isfinite(x) and x > 0 for x in value.values()):
        raise Blocked('Record analysis.job2.target_acceptance tolerances before B300 acceptance')
    return value


def parity_tiers(root, result):
    """Report per-quantity B300 margins. Only the first tier is binding."""
    from econ_interp.shared.config_data import parse_data

    spec = parse_data(safe_path(Path(root), 'config/scientific-spec.yaml').read_bytes())
    limits = spec['analysis']['job2']['target_acceptance']['reporting_tiers']
    primary = tolerances(root)
    if len(limits) != 3 or sorted(set(limits)) != limits or set(primary.values()) != {limits[0]}:
        raise Blocked('Parity tiers must start at the recorded binding tolerances')
    gaps = result.get('gap_errors', {})
    relative = result.get('gradient_relative')
    gradient_abs = result.get('gradient_max_abs')
    if set(gaps) != GAP_QUANTITIES or any(type(x) not in {float, int} or not math.isfinite(x) or x < 0
                                         for x in (*gaps.values(), relative, gradient_abs)):
        raise Blocked('Parity receipt lacks finite maximum errors for the required quantities')
    quantities = {**{name: {'maximum_error': value, 'unit': 'logits'} for name, value in gaps.items()},
                  'gradient': {'maximum_error': relative, 'maximum_absolute_error': gradient_abs, 'unit': 'relative'}}
    for entry in quantities.values():
        entry['passes'] = [entry['maximum_error'] <= limit for limit in limits]
    return {'limits': limits, 'quantities': quantities}


def accept(root, config):
    root = Path(root).resolve()
    if set(config) != {'model_config', 'device', 'gap_atol', 'gradient_rtol', 'seed', 'output'}:
        raise ValueError('Require pinned model, device and predeclared intervention tolerances')
    recorded = tolerances(root)
    if {key: config[key] for key in recorded} != recorded:
        raise Blocked('Target acceptance tolerances differ from analysis.job2.target_acceptance')
    device = config['device']
    if (not device.startswith('cuda:') or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device) != (10, 3)):
        raise Blocked('Job 2 target acceptance requires a B300')
    model_path = safe_path(root, config['model_config'])
    spec = load(model_path, ModelConfig)
    model, _ = load_model(spec, device, precision='bfloat16')
    model.eval().requires_grad_(False)
    if model.config._attn_implementation != 'eager' or next(model.parameters()).dtype != torch.bfloat16:
        raise Blocked('Expected eager bf16 target apparatus')
    kernel = LiveInterventions(model, spec.revision, fixture=True)
    result = parity(kernel, spec.layer_module_path+'.0', spec.layer_module_path+'.1.'+spec.attn_module_path,
                    gap_atol=config['gap_atol'], gradient_rtol=config['gradient_rtol'], seed=config['seed'],
                    label_ids=fixture_readout(spec))
    value = {**result, 'tolerances': recorded, 'reporting_tiers': parity_tiers(root, result),
             'fixture_prompts': True, 'scientific_gate_evidence': False, 'backend': kernel.backend,
             'model': spec.name, 'revision': spec.revision, 'architecture': spec.architecture,
             'source_sha256': source_hash(), 'git_commit': git_revision(root), 'model_config_sha256': file_hash(model_path),
             'config_sha256': digest(config), 'target': {'gpu': torch.cuda.get_device_name(device),
                   'capability': [10, 3], 'dtype': 'bfloat16', 'attention': 'eager', 'torch': torch.__version__,
                   'cuda': torch.version.cuda, 'transformers': version('transformers')}}
    output = (root/config['output']).resolve()
    if not output.is_relative_to(root/'reports/validation'):
        raise Blocked('Target acceptance belongs under reports/validation')
    if output.exists() and read_json(output) != value:
        raise Blocked('Target evidence differs; use a new receipt path')
    write_json(output, value)
    return value
