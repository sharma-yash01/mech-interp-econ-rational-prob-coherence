# Wiring: Supplies central capture modes, component coverage and recording allowances to
# CLI/config resolution and the sweep. Called by scripts/run_carc_collection.py,
# scripts/run_sweep.py, among other consumers.
"""Central capture policy selected by --capture; no model loading.

Buffer allowances are engineering settings, not scientific gates. The I/O rate
is a planning assumption, never a measured throughput claim. Actual token/site
counts, free disk and capture/readout fidelity are checked on the target.
"""
from copy import deepcopy
from typing import Literal

CaptureMode = Literal['off', 'residual', 'components']
from econ_interp.shared.config_data import system_defaults

_CAPTURE = system_defaults()["capture"]
DEFAULT_CAPTURE_MODE: CaptureMode = _CAPTURE["default_mode"]
CAPTURE_MODES = tuple(_CAPTURE["modes"])
CAPTURE_RECORDING = _CAPTURE["recording"]
CAPTURE_COMPONENTS = _CAPTURE["components"]


def capture_recording(mode: str) -> dict:
    """Return a fresh policy so callers cannot mutate another job's settings."""
    if mode not in CAPTURE_MODES:
        raise ValueError(f'Unsupported capture mode: {mode!r}')
    if mode == 'off':
        return {'components': []}
    return {**deepcopy(CAPTURE_RECORDING), 'components': list(CAPTURE_COMPONENTS[mode])}
