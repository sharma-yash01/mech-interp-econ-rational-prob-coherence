#!/usr/bin/env bash
# Operator-run on the deployed B300 checkout. Exploratory Job 2 before the cohort freeze (D75).
set -euo pipefail
cd -P "$(dirname "$0")/.."
export Y1_PYTHON="${Y1_PYTHON:-$HOME/y1-yash-me/exp-venv/bin/python}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
commit=$(git rev-parse HEAD)
logs="${Y1_LOG_DIR:-$HOME/y1-yash-me/job1-logs}/job2-pre-freeze-$commit"
models=(exploratory-qwen2.5-72b-instruct exploratory-qwen3-32b gemma-2-9b-it)

die() { printf '%s\n' "$*" >&2; exit 2; }

idle_gpu() {
  local info used
  [[ "$1" =~ ^(0|[1-9][0-9]*)$ ]] || die "Invalid GPU index: $1"
  info=$(nvidia-smi -i "$1" --query-gpu=uuid,name --format=csv,noheader) || exit 2
  [[ "$info" = GPU-*,*B300* ]] || die "GPU $1 requires a B300."
  used=$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader) || exit 2
  [ -z "$used" ] || die "GPU $1 has an active compute process."
  printf '%s\n' "${info%%,*}"
}

parity_passed() {
  "$Y1_PYTHON" - "job2-config/$1.yaml" "$commit" <<'PY'
import json, sys
from pathlib import Path
import yaml
receipt = Path(yaml.safe_load(Path(sys.argv[1]).read_text())['target_receipt'])
value = json.loads(receipt.read_text()) if receipt.is_file() else {}
sys.exit((value.get('git_commit'), value.get('decision')) != (sys.argv[2], 'PASS'))
PY
}

submit() {
  local action="$1" model="$2" device
  [[ "$model" != *[[:space:]]* && " ${models[*]} " = *" $model "* ]] || die "Unknown cohort model: $model"
  [ -x "$Y1_PYTHON" ] || die "Missing environment: $Y1_PYTHON"
  [ -z "$(git status --porcelain --untracked-files=no)" ] || die 'Deploy a clean checkout through Git.'
  parity_passed "$model" || die "No passing B300 parity receipt at $commit. Run: bash scripts/launch_job2_prep.sh refresh-technical GPU"
  if [ "$action" = archive ]; then
    [ "${Y1_STORAGE_BACKEND:-}" = s3 ] || die 'Source the private S3 settings and start the Step 6 uploader first.'
  fi
  mkdir -p "$logs"
  exec 9>"$logs/$model.lock"
  flock -n 9 || die "A pre-freeze lane is already running for $model."
  device=$(idle_gpu "$3")
  printf 'running\n' >"$logs/$model.$action.exit"
  CUDA_VISIBLE_DEVICES="$device" nohup bash scripts/launch_job2_pre_freeze.sh worker "$action" "$model" \
    >>"$logs/$model.$action.log" 2>&1 </dev/null &
  printf '%s %s submitted as PID %s. Log: %s\n' "$model" "$action" "$!" "$logs/$model.$action.log"
}

step() {
  printf '== %s Step %s\n' "$(date -u +%FT%TZ)" "$1"
  "$Y1_PYTHON" "scripts/$2.py" --pre-freeze --config "job2-config/$model.yaml" --output "$out"
}

worker() {
  local action="$1" config="job1-config/$2/probe.yaml"
  model="$2" out="artifacts/job2/$2/exploratory-pre-freeze"
  if [ "$action" = archive ]; then
    [ -f "$out/step06.json" ] || step 6 step06_probe
    return
  fi
  # Only Step 6 needs these, so a failure here is reported and Steps 4 and 5 continue.
  if [ ! -f "artifacts/job1/$model/probe-inputs/probe-design.json" ]; then
    printf '== %s Step 6 inputs\n' "$(date -u +%FT%TZ)"
    { "$Y1_PYTHON" scripts/prepare_job2_probe.py --config "$config" >/dev/null &&
      "$Y1_PYTHON" scripts/prepare_job2_probe.py --config "$config" --action plan-archive \
        --operator "job2-config/operator/$model.yaml"; } || printf 'WARNING: Step 6 inputs failed. Step 6 stays blocked.\n' >&2
  fi
  if [ -f decisions/USER-2026-12-29-job2-continuation-and-job3-build.yaml ]; then
    step 4 step04_localize
    step 5 step05_route
  else
    [ -f "$out/step04.json" ] || step 4 step04_localize
    [ -f "$out/exploratory-sites.json" ] || step 5 step05_route
  fi
  printf '== %s Steps 4 and 5 finished\n' "$(date -u +%FT%TZ)"
}

case "${1:-}" in
  run|archive)
    [ "$#" = 3 ] || die 'Specify a cohort model and an idle B300 GPU index.'
    submit "$@"
    ;;
  status)
    for path in "$logs"/*.log; do
      [ -f "$path" ] || die "No pre-freeze logs for $commit."
      name=$(basename "$path" .log)
      printf '\n%s: %s\n' "$name" "$(cat "$logs/$name.exit")"
      tail -n 3 "$path" | cut -c1-300
    done
    ;;
  worker)
    [ "$#" = 3 ] || die 'Internal use only.'
    # errexit can fire while a nested function's positional arguments are active.
    receipt="$logs/$3.$2.exit"
    trap 'rc=$?; printf "%s\n" "$rc" >"$receipt.partial" && mv "$receipt.partial" "$receipt"' EXIT
    worker "$2" "$3"
    ;;
  *) die 'Usage: bash scripts/launch_job2_pre_freeze.sh {run|archive} MODEL GPU | status' ;;
esac
