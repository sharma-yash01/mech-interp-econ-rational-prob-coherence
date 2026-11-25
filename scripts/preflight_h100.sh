#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || $# == 0 ]]; then
    cat <<'USAGE'
Usage: bash scripts/preflight_h100.sh PHASE [--inputs-only|--environment-only]
PHASE: pilot-inference | profile-inference | train-validation-inference
Default: verify environment, inputs, and exact-production model preflight.
--inputs-only: no CUDA or model forwards; suitable for local preparation.
--environment-only: verify installed lock/CUDA only; does not certify a phase.
Environment: Y1_ROOT, Y1_PYTHON (default ../.venv-h100/bin/python), Y1_SWEEP_CONFIG.
Fresh joint jobs are explicitly deferred until independent baselines complete.
USAGE
    if [[ $# == 0 ]]; then exit 2; fi
    exit 0
fi
phase=$1
case "$phase" in pilot-inference|profile-inference|train-validation-inference) ;; *) echo 'Unsupported collection phase.' >&2; exit 2 ;; esac
mode=${2:-full}
[[ $# -le 2 ]] || { echo 'Too many arguments.' >&2; exit 2; }
case "$mode" in full|--inputs-only|--environment-only) ;; *) echo 'Unknown preflight option.' >&2; exit 2 ;; esac
trap 'echo "Preflight failed at line $LINENO; do not start the affected experiment." >&2' ERR
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Y1_ROOT=$(cd -- "${Y1_ROOT:-$script_dir/..}" && pwd)
cd "$Y1_ROOT"
py=${Y1_PYTHON:-${Y1_VENV:-$Y1_ROOT/../.venv-h100}/bin/python}
config=${Y1_SWEEP_CONFIG:-config/experiment/full-sweep.yaml}
export TOKENIZERS_PARALLELISM=false
if [[ "$mode" != --inputs-only ]]; then
    "$py" -m pip check
    "$py" - <<'PY'
from pathlib import Path
import importlib.metadata as metadata
import platform
import sys
from y1.io import write_json
from y1.runtime import inspect_runtime
if platform.system() != 'Linux' or sys.prefix == sys.base_prefix:
    raise SystemExit('Use an isolated environment on Linux/NVIDIA')
if 'include-system-site-packages = true' in (Path(sys.prefix)/'pyvenv.cfg').read_text().lower():
    raise SystemExit('System site packages must be disabled')
if any(d.metadata['Name'].lower().replace('_', '-') == 'vllm' for d in metadata.distributions()):
    raise SystemExit('vLLM must not share the collection environment')
for path in (Path('requirements/linux-nvidia.in'), Path('requirements/linux-nvidia.lock')):
    pins = [line.strip() for line in path.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith('#')]
    if not pins:
        raise SystemExit(f'Empty dependency file: {path}')
    for pin in pins:
        name, version = pin.split('==')
        if metadata.version(name) != version:
            raise SystemExit(f'Installed dependency differs from {path}: {name}')
report = {'status': 'ENVIRONMENT_VERIFIED', 'runtime': inspect_runtime('cuda:0', 'bfloat16'),
          'model_acceptance': False, 'scientific_gate_evidence': False}
write_json('reports/readiness/h100-environment.json', report)
print(report)
PY
fi
if [[ "$mode" == --environment-only ]]; then exit 0; fi
"$py" scripts/run_sweep.py check --config "$config" --phase "$phase" \
    --output "reports/readiness/sweep-$phase-inputs.json"
if [[ "$mode" == --inputs-only ]]; then exit 0; fi
exec "$py" -u scripts/run_interruptible.py scripts/run_sweep.py preflight \
    --config "$config" --phase "$phase" --output "reports/readiness/h100-$phase-preflight.json"

