#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} == --help || $# == 0 ]]; then
    cat <<'USAGE'
Usage: bash scripts/preflight_h100.sh PHASE [--inputs-only|--environment-only] [--capture MODE] [--storage-env]
PHASE: pilot-inference | profile-inference | train-validation-inference
Default: verify environment, inputs, and exact-production model preflight.
--inputs-only: no CUDA or model forwards; suitable for local preparation.
--environment-only: verify installed lock/CUDA only; does not certify a phase.
Environment: Y1_ROOT, Y1_PYTHON (default .venv/bin/python), Y1_SWEEP_CONFIG, Y1_CAPTURE.
Capture MODE: off (Job 1 default), components, residual; CLI overrides Y1_CAPTURE.
Fresh joint jobs are explicitly deferred until independent baselines complete.
USAGE
    if [[ $# == 0 ]]; then exit 2; fi
    exit 0
fi
phase=$1
case "$phase" in pilot-inference|profile-inference|train-validation-inference) ;; *) echo 'Unsupported collection phase.' >&2; exit 2 ;; esac
shift
mode=full
capture_args=()
if [[ -n ${Y1_CAPTURE:-} ]]; then capture_args=(--capture "$Y1_CAPTURE"); fi
capture_seen=false
storage_args=()
while [[ $# != 0 ]]; do
    case "$1" in
        --inputs-only|--environment-only)
            [[ $mode == full ]] || { echo 'Specify only one preflight mode.' >&2; exit 2; }
            mode=$1; shift ;;
        --storage-env) storage_args=(--storage-env); shift ;;
        --capture)
            [[ $# -ge 2 && -n $2 && $capture_seen == false ]] || { echo 'Specify --capture MODE once.' >&2; exit 2; }
            capture_args=(--capture "$2"); capture_seen=true; shift 2 ;;
        *) echo 'Unknown preflight option.' >&2; exit 2 ;;
    esac
done
trap 'echo "Preflight failed at line $LINENO; do not start the affected experiment." >&2' ERR
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Y1_ROOT=$(cd -- "${Y1_ROOT:-$script_dir/..}" && pwd)
cd "$Y1_ROOT"
py=${Y1_PYTHON:-${Y1_VENV:-$Y1_ROOT/.venv}/bin/python}
config=${Y1_SWEEP_CONFIG:-config/experiment/full-sweep.yaml}
export TOKENIZERS_PARALLELISM=false
if [[ "$mode" != --inputs-only ]]; then
    "$py" -m pip check
    "$py" - <<'PY'
from pathlib import Path
import importlib.metadata as metadata
import platform
import sys
from econ_interp.shared.io import write_json
from econ_interp.shared.runtime import inspect_runtime
from econ_interp.shared.config import PARALLEL_DEPENDENCIES
if platform.system() != 'Linux' or sys.prefix == sys.base_prefix:
    raise SystemExit('Use an isolated environment on Linux/NVIDIA')
if 'include-system-site-packages = true' in (Path(sys.prefix)/'pyvenv.cfg').read_text().lower():
    raise SystemExit('System site packages must be disabled')
if any(d.metadata['Name'].lower().replace('_', '-') == 'vllm' for d in metadata.distributions()):
    raise SystemExit('vLLM must not share the collection environment')
for name,version in PARALLEL_DEPENDENCIES.items():
    if metadata.version(name)!=version:raise SystemExit(f'Parallel dependency differs from config.py: {name}')
import torch
is_b300 = torch.cuda.is_available() and torch.cuda.get_device_capability(0) == (10, 3)
direct = Path('requirements/linux-b300.in' if is_b300 else 'requirements/linux-nvidia.in')
for path in (direct, Path('requirements/linux-nvidia.lock')):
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
if [[ "$mode" == --inputs-only ]]; then
    exec "$py" scripts/run_sweep.py check --config "$config" --phase "$phase" \
        ${capture_args[@]+"${capture_args[@]}"} ${storage_args[@]+"${storage_args[@]}"} \
        --output "reports/readiness/sweep-$phase-inputs.json"
fi
"$py" scripts/run_sweep.py check --config "$config" --phase "$phase" --target --apparatus-only \
    ${capture_args[@]+"${capture_args[@]}"} ${storage_args[@]+"${storage_args[@]}"} \
    --output "reports/readiness/sweep-$phase-apparatus-inputs.json"
exec "$py" -u scripts/run_interruptible.py scripts/run_sweep.py preflight \
    --config "$config" --phase "$phase" ${capture_args[@]+"${capture_args[@]}"} ${storage_args[@]+"${storage_args[@]}"} --output "reports/readiness/h100-$phase-preflight.json"

