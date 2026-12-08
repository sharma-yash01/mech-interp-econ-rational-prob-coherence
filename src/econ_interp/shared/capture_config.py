# Wiring: Supplies central capture modes, component coverage and recording allowances to
# CLI/config resolution and the sweep. Called by scripts/run_carc_collection.py,
# scripts/run_sweep.py, among other consumers.
"""Central capture policy selected by --capture; no model loading or I/O.

Buffer allowances are engineering settings, not scientific gates. The I/O rate
is a planning assumption, never a measured throughput claim. Actual token/site
counts, free disk and capture/readout fidelity are checked on the target.
"""
from copy import deepcopy
from typing import Literal

CaptureMode = Literal['off', 'residual', 'components']
DEFAULT_CAPTURE_MODE: CaptureMode = 'components'
CAPTURE_MODES = ('off', 'residual', 'components')

# Full eligible trajectories, including each teacher-forced answer branch.
# These settings are expanded into resolved_config.json and the resume identity.
CAPTURE_RECORDING = {
    'trajectories': 'all_candidates',
    'storage_dtype': 'bfloat16',
    'shard_bytes': 64 * 1024**2,
    'metadata_bytes': 64 * 1024**2,
    'temporary_bytes': 256 * 1024**2,
    'io_bytes_per_second': float(100 * 1024**2),
}
CAPTURE_COMPONENTS = {
    'off': [],
    'residual': ['residual'],
    'components': ['residual', 'attention', 'qkv', 'heads', 'mlp', 'normalization'],
}


def capture_recording(mode: str) -> dict:
    """Return a fresh policy so callers cannot mutate another job's settings."""
    if mode not in CAPTURE_MODES:
        raise ValueError(f'Unsupported capture mode: {mode!r}')
    if mode == 'off':
        return {'components': []}
    return {**deepcopy(CAPTURE_RECORDING), 'components': list(CAPTURE_COMPONENTS[mode])}
