#!/usr/bin/env bash
# One phase per invocation. The Python driver enforces eligibility and resume.
set -euo pipefail
if [[ ${1:-} == --help || $# == 0 ]]; then
    cat <<'USAGE'
Usage: bash scripts/run_experiment.sh PHASE
PHASE: pilot-inference | profile-inference | train-validation-inference
Runs all six declared models, independent then joint, with per-job preflight.
Resume with the identical command and unchanged inputs. No automatic next phase.
Environment: Y1_ROOT, Y1_PYTHON, Y1_SWEEP_CONFIG (as in preflight_h100.sh).
USAGE
    if [[ $# == 0 ]]; then exit 2; fi
    exit 0
fi
[[ $# == 1 ]] || { echo 'Specify exactly one phase.' >&2; exit 2; }
case "$1" in pilot-inference|profile-inference|train-validation-inference) ;; *) echo 'Unsupported collection phase.' >&2; exit 2 ;; esac
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Y1_ROOT=$(cd -- "${Y1_ROOT:-$script_dir/..}" && pwd)
export Y1_ROOT
cd "$Y1_ROOT"
export Y1_PYTHON=${Y1_PYTHON:-${Y1_VENV:-$Y1_ROOT/../.venv-h100}/bin/python}
export TOKENIZERS_PARALLELISM=false
bash scripts/preflight_h100.sh "$1" --environment-only
exec "$Y1_PYTHON" -u scripts/run_interruptible.py scripts/run_sweep.py collect \
    --config "${Y1_SWEEP_CONFIG:-config/experiment/full-sweep.yaml}" --phase "$1" \
    --output "reports/readiness/h100-$1-execution.json"

