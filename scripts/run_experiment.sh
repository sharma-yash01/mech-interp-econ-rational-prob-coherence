#!/usr/bin/env bash
# One phase per invocation. The Python driver enforces eligibility and resume.
set -euo pipefail
if [[ ${1:-} == --help || $# == 0 ]]; then
    cat <<'USAGE'
Usage: bash scripts/run_experiment.sh PHASE [--capture MODE] [--storage-env] [--parallel] [--gpus N]
PHASE: pilot-inference | profile-inference | train-validation-inference
Runs all six declared models, independent then joint, with per-job preflight.
Resume with the identical command and unchanged inputs. No automatic next phase.
MODE: off (Job 1 default), components, residual. Policy: src/econ_interp/shared/capture_config.py.
Environment: Y1_ROOT, Y1_PYTHON, Y1_SWEEP_CONFIG, optional Y1_CAPTURE, Y1_STORAGE_* and Y1_S3_*.
USAGE
    if [[ $# == 0 ]]; then exit 2; fi
    exit 0
fi
case "$1" in pilot-inference|profile-inference|train-validation-inference) ;; *) echo 'Unsupported collection phase.' >&2; exit 2 ;; esac
phase=$1
shift
capture_args=()
if [[ -n ${Y1_CAPTURE:-} ]]; then capture_args=(--capture "$Y1_CAPTURE"); fi
storage_args=()
parallel_args=()
while [[ $# != 0 ]]; do
    case "$1" in
        --capture) [[ $# -ge 2 ]] || { echo 'Expected --capture MODE.' >&2; exit 2; }; capture_args=(--capture "$2"); shift 2 ;;
        --storage-env) storage_args=(--storage-env); shift ;;
        --parallel) parallel_args+=(--parallel); shift ;;
        --gpus) [[ $# -ge 2 ]] || { echo 'Expected --gpus N.' >&2; exit 2; }; parallel_args+=(--gpus "$2"); shift 2 ;;
        *) echo 'Expected --capture MODE or --storage-env.' >&2; exit 2 ;;
    esac
done
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Y1_ROOT=$(cd -- "${Y1_ROOT:-$script_dir/..}" && pwd)
export Y1_ROOT
cd "$Y1_ROOT"
export Y1_PYTHON=${Y1_PYTHON:-${Y1_VENV:-$Y1_ROOT/.venv}/bin/python}
export TOKENIZERS_PARALLELISM=false
bash scripts/preflight_h100.sh "$phase" --environment-only
exec "$Y1_PYTHON" -u scripts/run_interruptible.py scripts/run_sweep.py collect \
    --config "${Y1_SWEEP_CONFIG:-config/experiment/full-sweep.yaml}" --phase "$phase" \
    ${capture_args[@]+"${capture_args[@]}"} ${storage_args[@]+"${storage_args[@]}"} ${parallel_args[@]+"${parallel_args[@]}"} --output "reports/readiness/h100-$phase-execution.json"

