#!/usr/bin/env bash
# One Lambda A100: Qwen2.5-1.5B independent pilot, full residual capture.
# Upload this file anywhere on the host; run it with bash. No cloud provisioning.
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }

if [[ ${1:-} == --help ]]; then
    cat <<'HELP'
Usage: bash run_lambda_residual_nov29.sh

Starts bootstrap, missing-stimulus construction, exact preflight and collection
under nohup. You may disconnect after the launcher prints its PID and log path.

Package: ~/mech-interp-econ-rational-prob-coherence (override Y1_ROOT)
Mount:   /lambda/nfs/thesis-y1
Run ID:  qwen15b-residual-fs-01 (override Y1_RUN for a fresh run)

First launch asks for the approved destination allowance in integer bytes unless
Y1_STORAGE_REMOTE_BUDGET_BYTES is exported. Storage settings are saved outside
the package in ~/.config/y1-lambda/<run-id>.env and reused on subsequent launches.
Use a fresh run ID to change settings. The default operator settings from the
runbook are 60-second transfers, 64 GiB staging and 32 GiB local free-space reserve.
Preflight must establish that the exact run fits these limits.

Requires an updated checkout, an attached filesystem and Python 3.11 or uv.
No full-roster sweep, later phase, or protected-test collection is launched.
Transfers do not replace unfinished-run host-loss checkpoints: keep the instance
running until its final verified handoff or an accepted checkpoint is available.
HELP
    exit 0
fi

worker() {
    # FD 9 is inherited from the launcher and held through the final exec.
    flock -n 9 || die 'Launch lock is unavailable; invoke this script without --worker.'
    cd "$Y1_ROOT"
    trap 'code=$?; echo "Pipeline stopped at line $LINENO (exit $code). See this log; later stages were not launched." >&2; exit "$code"' ERR
    printf '\n[%s] Starting %s: residual-only independent pilot\n' "$(date -u +%FT%TZ)" "$Y1_RUN"
    echo "Destination: $Y1_STORAGE_FILESYSTEM_ROOT/$Y1_STORAGE_PREFIX"
    echo "Saved settings: $Y1_OPERATOR_ENV"
    findmnt -T "$Y1_ROOT"
    findmnt -T "$Y1_STORAGE_FILESYSTEM_ROOT"
    df -h "$Y1_ROOT" "$Y1_STORAGE_FILESYSTEM_ROOT"

    if [[ ! -f "$Y1_VENV/pyvenv.cfg" && -z ${Y1_BOOTSTRAP_PYTHON:-} ]]; then
        if command -v python3.11 >/dev/null 2>&1; then
            export Y1_BOOTSTRAP_PYTHON
            Y1_BOOTSTRAP_PYTHON=$(command -v python3.11)
        elif command -v uv >/dev/null 2>&1; then
            uv python install 3.11
            export Y1_BOOTSTRAP_PYTHON
            Y1_BOOTSTRAP_PYTHON=$(uv python find 3.11)
        else
            die 'Python 3.11 is missing. Install Python 3.11 or uv, then rerun this launcher.'
        fi
    fi

    echo '[1/4] Bootstrap and environment verification'
    bash scripts/bootstrap_h100.sh

    echo '[2/4] Stimulus construction/check'
    if [[ ! -f artifacts/stimuli/design_manifest.json ]]; then
        "$Y1_PYTHON" -u scripts/step01a_build.py \
            --config config/stimuli.yaml --output artifacts/stimuli
    fi
    "$Y1_PYTHON" - <<'PY'
import json
from pathlib import Path
path = Path('artifacts/stimuli/construction_acceptance.json')
if not path.is_file() or json.loads(path.read_text()).get('status') != 'PASS':
    raise SystemExit('Stimulus construction acceptance is missing or did not PASS')
PY

    RUN_ARGS=(
        --config config/experiment/stage0.yaml
        --phase pilot-inference
        --model-config-path config/models/qwen2.5-1.5b-instruct.yaml
        --context-mode independent
        --response-protocol empty_assistant_ce_codes_v1
        --capture residual
        --device cuda:0 --precision bfloat16
        --output-path "artifacts/$Y1_RUN"
        --storage-env
    )
    "$Y1_PYTHON" scripts/step02_behavior.py "${RUN_ARGS[@]}" --print-config \
        > "reports/readiness/$Y1_RUN-config.yaml"
    echo '[3/4] Exact single-model preflight and logged capacity estimate'
    "$Y1_PYTHON" -u scripts/step02_behavior.py "${RUN_ARGS[@]}" --preflight

    echo '[4/4] Collection and periodic filesystem transfers'
    echo 'Require JOB_HANDOFF_COMMITTED in the final result before relying on the completed archive.'
    exec "$Y1_PYTHON" -u scripts/run_interruptible.py \
        scripts/step02_behavior.py "${RUN_ARGS[@]}"
}

if [[ ${1:-} == --worker ]]; then
    [[ $# == 1 && -n ${Y1_OPERATOR_ENV:-} ]] || die 'Internal worker arguments are missing.'
    worker
    exit
fi
[[ $# == 0 ]] || die 'Unexpected arguments; use --help.'
[[ $(uname -s) == Linux ]] || die 'Run this launcher on the allocated Linux/NVIDIA Lambda instance.'
export PATH="$HOME/.local/bin:$PATH"

script_path=$(realpath -- "${BASH_SOURCE[0]}")
export Y1_ROOT
Y1_ROOT=$(realpath -e -- "${Y1_ROOT:-$HOME/mech-interp-econ-rational-prob-coherence}")
export Y1_RUN=${Y1_RUN:-qwen15b-residual-fs-01}
[[ "$Y1_RUN" =~ ^[A-Za-z0-9_-]+$ ]] || die 'Y1_RUN must contain only letters, digits, underscores and hyphens.'
requested_root=$Y1_ROOT
requested_run=$Y1_RUN
export Y1_OPERATOR_ENV="${Y1_OPERATOR_ENV:-$HOME/.config/y1-lambda/$Y1_RUN.env}"

if [[ -f "$Y1_OPERATOR_ENV" ]]; then
    echo "Reusing saved settings: $Y1_OPERATOR_ENV"
    source "$Y1_OPERATOR_ENV"
    [[ "$Y1_ROOT" == "$requested_root" && "$Y1_RUN" == "$requested_run" ]] || die 'Saved settings belong to a different package/run; use a fresh Y1_RUN.'
else
    export Y1_VENV="$Y1_ROOT/.venv"
    export Y1_PYTHON="$Y1_VENV/bin/python"
    export Y1_STORAGE_BACKEND=filesystem
    export Y1_STORAGE_FILESYSTEM_ROOT=/lambda/nfs/thesis-y1
    export Y1_STORAGE_PREFIX="y1/$Y1_RUN"
    export Y1_STORAGE_TRANSFER_INTERVAL_SECONDS=60
    export Y1_STORAGE_CHUNK_TOKENS=64
    export Y1_STORAGE_MAX_OBJECT_BYTES=67108864
    export Y1_STORAGE_SPOOL_BYTES=68719476736
    export Y1_STORAGE_RESERVE_BYTES=34359738368
    export Y1_STORAGE_READER_CACHE_BYTES=536870912
    export Y1_STORAGE_WORKERS=2
    export Y1_STORAGE_QUEUE_OBJECTS=4
    export Y1_STORAGE_ATTEMPTS=5
    export Y1_STORAGE_RETRY_SECONDS=2
    export Y1_STORAGE_TIMEOUT_SECONDS=300
fi
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export Y1_CAPTURE=residual
unset Y1_CHECKPOINT_CONFIG Y1_FLEET_ENDPOINT

for name in scripts/bootstrap_h100.sh scripts/step01a_build.py scripts/step02_behavior.py \
            scripts/run_interruptible.py src/econ_interp/shared/storage_filesystem.py src/econ_interp/shared/storage_runtime.py; do
    [[ -f "$Y1_ROOT/$name" ]] || die "Missing $name; update the checkout before launching."
done
mountpoint -q "$Y1_STORAGE_FILESYSTEM_ROOT" || die "Filesystem is not mounted: $Y1_STORAGE_FILESYSTEM_ROOT"
mount_root=$(realpath -e -- "$Y1_STORAGE_FILESYSTEM_ROOT")
[[ "$Y1_ROOT/" != "$mount_root/"* ]] || die 'Keep the package and live databases on local disk, outside thesis-y1.'
case $(findmnt -n -o FSTYPE -T "$Y1_ROOT") in
    virtiofs|nfs|nfs4|cifs|9p) die 'The package is on a shared filesystem; stage it on local disk first.' ;;
esac

mkdir -p "$Y1_ROOT/reports/readiness"
exec 9>"$Y1_ROOT/reports/readiness/.lambda-residual-launch.lock"
flock -n 9 || die 'Another Lambda residual launcher is active in this package.'

if [[ -z ${Y1_STORAGE_REMOTE_BUDGET_BYTES:-} ]]; then
    read -r -p 'Approved destination allowance in bytes (700 GB = 700000000000): ' \
        Y1_STORAGE_REMOTE_BUDGET_BYTES </dev/tty || die 'Export Y1_STORAGE_REMOTE_BUDGET_BYTES when launching without a terminal.'
fi
[[ "$Y1_STORAGE_REMOTE_BUDGET_BYTES" =~ ^[1-9][0-9]*$ ]] || die 'The destination allowance must be a positive integer byte count.'
export Y1_STORAGE_REMOTE_BUDGET_BYTES

if [[ ! -f "$Y1_OPERATOR_ENV" ]]; then
    mkdir -p "$(dirname -- "$Y1_OPERATOR_ENV")"
    # Explicit allowlist: never serialize credentials or unrelated environment.
    (
        umask 077
        for name in Y1_ROOT Y1_RUN Y1_VENV Y1_PYTHON Y1_STORAGE_BACKEND \
            Y1_STORAGE_FILESYSTEM_ROOT Y1_STORAGE_PREFIX Y1_STORAGE_TRANSFER_INTERVAL_SECONDS \
            Y1_STORAGE_CHUNK_TOKENS Y1_STORAGE_MAX_OBJECT_BYTES Y1_STORAGE_SPOOL_BYTES \
            Y1_STORAGE_RESERVE_BYTES Y1_STORAGE_READER_CACHE_BYTES Y1_STORAGE_WORKERS \
            Y1_STORAGE_QUEUE_OBJECTS Y1_STORAGE_ATTEMPTS Y1_STORAGE_RETRY_SECONDS \
            Y1_STORAGE_TIMEOUT_SECONDS Y1_STORAGE_REMOTE_BUDGET_BYTES; do
            printf 'export %s=%q\n' "$name" "${!name}"
        done > "$Y1_OPERATOR_ENV"
    )
fi

log="$Y1_ROOT/reports/readiness/$Y1_RUN-collection.log"
nohup bash "$script_path" --worker >> "$log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$Y1_ROOT/reports/readiness/$Y1_RUN.pid"
echo "Started PID $pid. You can log off; keep the Lambda instance running."
printf 'Monitor: tail -f %q\n' "$log"
echo "Settings: $Y1_OPERATOR_ENV"
