"""Safe-point RNG snapshots, without pickle or regenerated scientific inputs.

Collection currently admits evaluation without sampling. A unit that consumes
experimental randomness is blocked until a stochastic replay protocol is accepted.
Registered custom generators are captured alongside Python, NumPy and torch.
"""
from contextlib import contextmanager
from pathlib import Path
import base64
import os
import random

from econ_interp.shared.io import digest, read_json

_generators = {}


def register_generator(name, generator):
    if not name or name in _generators:
        raise ValueError('Experimental generator names must be unique and stable')
    _generators[name] = generator


def _encode(value):
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        return {'type': 'torch', 'bytes': base64.b64encode(bytes(value.cpu().tolist())).decode()}
    if isinstance(value, np.ndarray):
        return {'type': 'numpy', 'dtype': str(value.dtype), 'shape': list(value.shape), 'data': value.tolist()}
    if isinstance(value, tuple): return {'type': 'tuple', 'data': [_encode(v) for v in value]}
    if isinstance(value, list): return [_encode(v) for v in value]
    if isinstance(value, dict): return {k: _encode(v) for k, v in value.items()}
    if isinstance(value, np.generic): return value.item()
    return value


def _decode(value):
    import numpy as np
    import torch
    if isinstance(value, list): return [_decode(v) for v in value]
    if not isinstance(value, dict): return value
    if value.get('type') == 'torch': return torch.tensor(list(base64.b64decode(value['bytes'], validate=True)), dtype=torch.uint8)
    if value.get('type') == 'numpy': return np.asarray(value['data'], dtype=value['dtype']).reshape(value['shape'])
    if value.get('type') == 'tuple': return tuple(_decode(v) for v in value['data'])
    return {k: _decode(v) for k, v in value.items()}


def capture():
    import numpy as np
    import torch
    custom = {}
    for name, generator in sorted(_generators.items()):
        if isinstance(generator, np.random.Generator):
            custom[name] = {'kind': 'numpy_generator', 'state': generator.bit_generator.state}
        elif isinstance(generator, random.Random):
            custom[name] = {'kind': 'python', 'state': generator.getstate()}
        elif isinstance(generator, (torch.Generator, np.random.RandomState)):
            custom[name] = {'kind': 'torch' if isinstance(generator, torch.Generator) else 'numpy', 'state': generator.get_state()}
        else: raise ValueError('Unsupported registered experimental RNG: '+name)
    return _encode({'python': random.getstate(), 'numpy': np.random.get_state(),
        'torch_cpu': torch.get_rng_state(),
        'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
        'custom': custom})


def restore_state(encoded):
    import numpy as np
    import torch
    value = _decode(encoded)
    if set(value['custom']) != set(_generators):
        raise ValueError('Registered RNG inventory differs from saved worker state')
    count = torch.cuda.device_count() if torch.cuda.is_initialized() else 0
    if len(value['torch_cuda']) != count:
        raise ValueError('CUDA generator topology differs from saved worker state')
    random.setstate(value['python']); np.random.set_state(value['numpy'])
    torch.set_rng_state(value['torch_cpu'])
    if count: torch.cuda.set_rng_state_all(value['torch_cuda'])
    for name, entry in value['custom'].items():
        generator = _generators[name]
        if entry['kind'] == 'numpy_generator': generator.bit_generator.state = entry['state']
        elif entry['kind'] == 'python': generator.setstate(entry['state'])
        else: generator.set_state(entry['state'])


@contextmanager
def safe_unit(directory):
    if directory is None or not os.environ.get('Y1_CHECKPOINT_CONFIG'):
        yield; return
    from econ_interp.shared.checkpoint import control_json
    directory = Path(directory)/'recovery-state'
    path = directory/'rng.json'
    if path.exists(): restore_state(read_json(path)['state'])
    state = capture()
    # Saving before work also binds a first unit interrupted before its first commit.
    control_json(path, {'schema_version': 1, 'mode': 'evaluation_no_sampling', 'state': state})
    try:
        yield
    finally:
        current = capture()
        if digest(current) != digest(state):
            control_json(directory/'rng-unresolved.json', {'reason': 'Experimental RNG changed inside a nonsampling unit'})
            raise ValueError('Stochastic continuation requires an accepted replay protocol')
        control_json(path, {'schema_version': 1, 'mode': 'evaluation_no_sampling', 'state': current})


def bind_numerics(root, output, run, model):
    if not os.environ.get('Y1_CHECKPOINT_CONFIG'): return
    import torch
    from econ_interp.shared.checkpoint import load_config, control_json
    cfg = load_config(os.environ['Y1_CHECKPOINT_CONFIG'])
    evidence = read_json(cfg.acceptance)
    if any(module.training for module in model.modules()):
        raise ValueError('Checkpoint collection requires evaluation mode throughout the model')
    device = torch.device(run.device)
    settings = {'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device_type': device.type, 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
        'precision': run.precision, 'parameter_dtypes': sorted({str(p.dtype) for p in model.parameters()}),
        'attention': getattr(model.config, '_attn_implementation', None),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'fp16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        'bf16_reduced_precision_reduction': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        'threads': torch.get_num_threads(), 'interop_threads': torch.get_num_interop_threads(),
        'environment': {k: os.environ.get(k) for k in ('CUBLAS_WORKSPACE_CONFIG', 'NVIDIA_TF32_OVERRIDE',
            'PYTORCH_MPS_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK')},
        'readout_atol': run.readout_atol, 'readout_rtol': run.readout_rtol}
    if settings['attention'] != 'eager': raise ValueError('Recovery requires the accepted eager attention apparatus')
    actual = digest(settings)
    if actual not in evidence.get('numerical_profiles', []):
        raise ValueError('Actual numerical settings lack target acceptance: '+actual+' '+str(settings))
    path = Path(output)/'recovery-state/numerics.json'
    if path.exists():
        previous = read_json(path)
        if previous['sha256'] != digest(previous['settings']): raise ValueError('Corrupt numerical settings binding')
        if previous['sha256'] != actual and actual not in evidence.get('compatible_numerical_profiles', {}).get(previous['sha256'], []):
            raise ValueError('Numerical settings changed without explicit compatibility acceptance')
    else: control_json(path, {'sha256': actual, 'settings': settings})
