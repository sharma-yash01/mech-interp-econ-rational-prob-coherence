#!/usr/bin/env bash
# Operator-run Job 2 workflow. Dispatch Steps 4–5 and packed Step 6 to their pinned checkouts.
set -euo pipefail
cd -P "$(dirname "$0")/.."
export Y1_ROOT="$PWD" OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export Y1_BASE="${Y1_BASE:-$HOME/y1-yash-me}"
export Y1_STEPS45_ROOT="${Y1_STEPS45_ROOT:-$Y1_BASE/mech-interp-econ-rational-prob-coherence}"
export Y1_LOG_DIR="${Y1_LOG_DIR:-$Y1_BASE/job1-logs}"
launcher="$Y1_ROOT/scripts/launch_job2_packed.sh"
settings="$Y1_BASE/job2-storage-v28.env"
export Y1_PYTHON="${Y1_PYTHON:-$Y1_BASE/exp-venv/bin/python}"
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

check_workflow_deployment() {
  local model=$1 upstream_commit
  upstream_commit=$(git -C "$Y1_STEPS45_ROOT" rev-parse HEAD)
  [ "$(cd -P "$Y1_STEPS45_ROOT" && pwd)" != "$Y1_ROOT" ] ||
    die 'Use the packed checkout to launch the successive workflow.'
  [ -f "$Y1_STEPS45_ROOT/scripts/launch_job2_pre_freeze.sh" ] ||
    die 'Deploy the Steps 4–5 checkout before launching Job 2.'
  [ -z "$(git -C "$Y1_STEPS45_ROOT" status --porcelain --untracked-files=no)" ] ||
    die 'Steps 4–5 needs a clean pinned checkout.'
  if [ -f decisions/USER-2026-12-29-job2-continuation-and-job3-build.yaml ]; then
    [ "$upstream_commit" = "$(git rev-parse HEAD)" ] || die 'O29 requires the same deployed commit in both checkouts.'
  else
    [ "$(cat "$Y1_LOG_DIR/job2-prep-$upstream_commit/parity.exit" 2>/dev/null)" = 0 ] ||
      die 'Complete Steps 4–5 parity before launching Job 2.'
  fi
  PYTHONPATH="$Y1_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$Y1_PYTHON" - "$model" <<'PY_PARITY'
from pathlib import Path
import sys

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.study_job2 import check_receipt

root = Path.cwd()
try:
    config = parse_data(safe_path(root, f'job2-config/{sys.argv[1]}.yaml').read_bytes())
    spec = load(safe_path(root, config['model_config']), ModelConfig)
    check_receipt(root, read_json(safe_path(root, config['target_receipt'])), spec)
except Blocked as exc:
    sys.exit(f'Packed Step 6 parity is required before launching Job 2. {exc}')
PY_PARITY
}

uploader_active() {
  [ -f "$1/upload-service.lock" ] && ! flock -n "$1/upload-service.lock" true
}

wait_job2_exit() {
  local receipt=$1 state
  while :; do
    state=$(cat "$receipt" 2>/dev/null || true)
    case "$state" in
      0) return 0 ;;
      ''|running) sleep 10 ;;
      *)
        printf '%s exited with %s\n' "$receipt" "$state" >&2
        if [[ "$state" =~ ^[1-9][0-9]{0,2}$ ]] && [ "$state" -le 255 ]; then
          return "$state"
        fi
        return 1
        ;;
    esac
  done
}

wait_job2_uploader() {
  local out=$1 state
  while :; do
    state=$(cat "$out/exploratory-upload.exit" 2>/dev/null || true)
    case "$state" in
      ''|running) ;;
      *) printf '%s uploader exited with %s\n' "$out" "$state" >&2; return 1 ;;
    esac
    if [ -s "$out/exploratory-upload-status.json" ] && uploader_active "$out"; then
      return 0
    fi
    sleep 2
  done
}

job2_lane() (
  set -euo pipefail
  model=$1
  gpu=$2
  steps45_commit=$(git -C "$Y1_STEPS45_ROOT" rev-parse HEAD)
  steps45_logs="$Y1_LOG_DIR/job2-pre-freeze-$steps45_commit"
  earlier="$Y1_STEPS45_ROOT/artifacts/job2/$model/exploratory-pre-freeze"
  smoke="artifacts/job2/$model/exploratory-packed-smoke"
  full="artifacts/job2/$model/exploratory-packed"

  cd -P "$Y1_STEPS45_ROOT"
  [ "$PWD" != "$Y1_ROOT" ] || die 'Packed Step 6 needs its own checkout.'
  test "$(git rev-parse HEAD)" = "$steps45_commit"
  printf '[%s] Steps 4–5 starting. Worker log: %s/%s.run.log\n' "$model" "$steps45_logs" "$model"
  bash scripts/launch_job2_pre_freeze.sh run "$model" "$gpu"
  steps45_rc=0
  wait_job2_exit "$steps45_logs/$model.run.exit" || steps45_rc=$?
  backup_rc=0
  bash "$Y1_ROOT/scripts/job2_storage.sh" stage-model "$model" || backup_rc=$?
  if [ "$backup_rc" != 0 ]; then
    printf '[%s] Steps 4–5 backup staging failed. Check this log and rerun job2_storage.sh stage-model.\n' "$model" >&2
  fi
  "$Y1_PYTHON" - "$model" <<'PY_GATE_SUMMARY'
import json
from pathlib import Path
import sys

model, = sys.argv[1:]
for gate, directory in (('C7', 'reports/gates'), ('C2.localization', 'reports/exploratory-pre-freeze/gates'),
                        ('C2.routing', 'reports/exploratory-pre-freeze/gates')):
    report = Path(f'{directory}/{model}.{gate}.json')
    if not report.is_file():
        print(f'{gate}: report missing; see the Steps 4–5 worker log', flush=True)
        continue
    record = json.loads(report.read_text())
    fields = {key: record.get(key) for key in ('decision', 'branch_taken', 'statistic', 'ci95', 'threshold')}
    print(f'{gate}: {json.dumps(fields, sort_keys=True)} | {report}', flush=True)
PY_GATE_SUMMARY
  if [ "$steps45_rc" != 0 ]; then
    if [ -f decisions/USER-2026-12-29-job2-continuation-and-job3-build.yaml ] &&
       [ -s "$earlier/step04.json" ] && [ ! -e "$earlier/step05.json" ]; then
      route=blocked_missing_routing
    else
      return "$steps45_rc"
    fi
  elif [ -f decisions/USER-2026-12-29-job2-continuation-and-job3-build.yaml ]; then
    route=$(PYTHONPATH=src "$Y1_PYTHON" - "$earlier" "$model" <<'PY_CONTINUATION'
from pathlib import Path
import sys
from econ_mechanistic.shared.pre_freeze import verify_continuation

_, record = verify_continuation(Path.cwd(), Path(sys.argv[1]), sys.argv[2])
print(record['probe'])
PY_CONTINUATION
)
  else
    route=$("$Y1_PYTHON" -c 'import json, sys; print(json.load(open(sys.argv[1]))["evaluation"]["branch"])' "$earlier/exploratory-sites.json")
  fi
  case "$route" in
    eligible|blocked_missing_site|blocked_missing_routing|sites_frozen|behavioral_only) ;;
    *) die "Invalid exploratory handoff for $model" ;;
  esac

  printf '[%s] Step 5 branch: %s. Starting packed Step 6.\n' "$model" "$route"
  cd "$Y1_ROOT"
  if [ ! -f "$smoke/exploratory-restore-check.json" ]; then
    if ! uploader_active "$smoke"; then
      bash "$launcher" serve-smoke "$model"
    fi
    wait_job2_uploader "$smoke"
    bash "$launcher" smoke "$model" "$gpu"
    wait_job2_exit "$smoke/exploratory-capture.exit"
  fi
  "$Y1_PYTHON" -c 'import json, sys; r=json.load(open(sys.argv[1])); assert (r["status"],r["prompts"]) == ("RESTORE_MATCH",20), r' "$smoke/exploratory-restore-check.json"

  printf '[%s] 20-prompt restore verified. Starting full capture.\n' "$model"
  if ! uploader_active "$full"; then
    bash "$launcher" serve "$model"
  fi
  wait_job2_uploader "$full"
  bash "$launcher" capture "$model" "$gpu"
  wait_job2_exit "$full/exploratory-capture.exit"

  printf '[%s] Capture verified.\n' "$model"
  if [[ "$route" = eligible || "$route" = sites_frozen ]]; then
    bash "$launcher" probe "$model"
    wait_job2_exit "$full/exploratory-probe.exit"
  else
    printf '[%s] No routed probe site. Closing the verified capture.\n' "$model"
  fi
  bash "$launcher" close "$model"
  wait_job2_exit "$full/exploratory-close.exit"
  cat "$full/exploratory-upload-complete.json"
  [ "$steps45_rc" = 0 ] || return "$steps45_rc"
  return "$backup_rc"
)

launch_workflow() {
  local model=$1 gpu=$2 log lock
  mkdir -p "$Y1_LOG_DIR/job2-workflows"
  lock="$Y1_LOG_DIR/job2-workflows/$model.workflow.lock"
  flock -n "$lock" true || die "Workflow already running for $model."
  log=$(mktemp "$Y1_LOG_DIR/job2-workflows/$model.XXXXXXXX")
  printf 'running\n' >"$log.exit"
  nohup bash -c '
    log=$1; storage=$2; model=$3; shift 3
    if flock -n -o "$@"; then rc=0; else rc=$?; fi
    printf "%s\n" "$rc" >"$log.run.exit"
    if ! bash "$storage" stage-workflow "$model" "$log"; then
      printf "%s diagnostics backup staging failed. Review the workflow log.\n" "$model" >&2
      [ "$rc" != 0 ] || rc=2
    fi
    printf "%s\n" "$rc" >"$log.exit.partial"
    mv "$log.exit.partial" "$log.exit"
    exit "$rc"
  ' bash "$log" "$Y1_ROOT/scripts/job2_storage.sh" "$model" "$lock" bash "$launcher" workflow-worker "$model" "$gpu" >>"$log" 2>&1 </dev/null &
  printf '%s submitted as PID %s. Log: %s\n' "$model" "$!" "$log"
}

audit_c7() (
  cd "$Y1_STEPS45_ROOT"
  "$Y1_PYTHON" - "${models[@]}" <<'PY_AUDIT'
from hashlib import sha256
from pathlib import Path
import json
import sys

for model in sys.argv[1:]:
    scores = Path(f'artifacts/job1/{model}/pilot-swap-scores')
    receipt = scores / 'complete.json'
    gate = Path(f'reports/gates/{model}.C7.json')
    status = 'MISSING'
    if receipt.is_file():
        data = json.loads(receipt.read_text())
        status = 'VERIFIED' if data.get('status') == 'PASS' and data.get('model', {}).get('name') == model and data.get('results_sha256') else 'INVALID'
        if status == 'VERIFIED':
            for name, expected in data['results_sha256'].items():
                payload = (scores/name).resolve()
                if not payload.is_relative_to(scores.resolve()) or not payload.is_file():
                    status = 'INVALID'
                    break
                checksum = sha256()
                with payload.open('rb') as stream:
                    for chunk in iter(lambda: stream.read(1024*1024), b''):
                        checksum.update(chunk)
                if checksum.hexdigest() != expected:
                    status = 'INVALID'
                    break
    print(model, 'pilot-swap:', status, 'C7:', json.loads(gate.read_text())['decision'] if gate.is_file() else 'MISSING')
PY_AUDIT
)

pilot_swap() (
  set -euo pipefail
  cd "$Y1_STEPS45_ROOT"
  m=$1
  gpu=$2
  job="artifacts/job1/$m"
  if [ -f "$job/pilot-swap-scores/complete.json" ]; then
    printf '%s already has a pilot-swap receipt\n' "$m"
    exit 0
  fi
  export CUDA_VISIBLE_DEVICES
  CUDA_VISIBLE_DEVICES=$(idle_gpu "$gpu") || exit
  printf 'Collecting approved pilot swaps for %s\n' "$m"
  mkdir -p "$Y1_LOG_DIR"
  exec 9>"$Y1_LOG_DIR/$m-c7-pilot-swap.lock"
  flock -n 9
  "$Y1_PYTHON" scripts/step01b_pairs.py --action swap-design --config "job1-config/$m/pilot-swap-design.yaml"
  "$Y1_PYTHON" scripts/step02_behavior.py --config config/experiment/stage0.yaml \
    --runtime-profile config/runtime/h100.yaml --phase pilot-inference --context-mode independent \
    --capture off --model-config-path "config/models/$m.yaml" \
    --stimuli-path "$job/pilot-swap-stimuli" --output-path "$job/pilot-swap-scores"
)

finish_c7() (
  set -euo pipefail
  cd "$Y1_STEPS45_ROOT"
  m=$1
  cfg="job1-config/$m"
  report="reports/gates/$m.C7.json"
  test ! -f "$report" || exit 0
  test -s "artifacts/job1/$m/pilot-swap-scores/complete.json"
  test -s "artifacts/job1/$m/pairs/pairs.parquet"
  "$Y1_PYTHON" scripts/step01b_pairs.py --action power-inputs --config "$cfg/power-inputs.yaml"
  rc=0
  "$Y1_PYTHON" scripts/step03_freeze.py --action power --config "$cfg/power.yaml" || rc=$?
  if [ "$rc" = 2 ]; then
    "$Y1_PYTHON" -c 'import json,sys; r=json.load(open(sys.argv[1])); assert (r["decision"],r["branch_taken"]) == ("FAIL","causal_headline_unresolved"), r' "$report"
  else
    test "$rc" = 0
  fi
)

model="${2:-}"
action="${1:-}"
if [ "$action" = help ] || [ -z "$action" ]; then
  cat <<'USAGE'
Usage: launch_job2_packed.sh COMMAND
  parity GPU                   verify all packed Step 6 architectures
  run MODEL GPU                launch Steps 4–6 in one workflow
  status                       report workflows and packed uploads
  c7-audit                     verify saved pilot-swap receipts and C7 reports
  c7-collect MODEL GPU          collect approved pilot swaps for a missing receipt
  c7-finish MODEL               publish C7 if its report is missing
  serve|serve-smoke MODEL       start a scoped upload worker
  capture|smoke|restart|restart-smoke MODEL GPU
  probe|close MODEL
USAGE
  exit
fi
[ -x "$Y1_PYTHON" ] || die "Missing Python environment: $Y1_PYTHON"
case "$action" in
  c7-audit)
    [ "$#" = 1 ] || die 'Usage: c7-audit'
    audit_c7
    exit
    ;;
  parity)
    [ "$#" = 2 ] || die 'Specify an idle B300 GPU index.'
    device=$(idle_gpu "$2")
    rc=0
    for arch in qwen2 qwen3 gemma2; do
      CUDA_VISIBLE_DEVICES="$device" "$Y1_PYTHON" scripts/accept_job2_target.py \
        --config "job2-config/target-acceptance/$arch.yaml" || rc=$?
    done
    exit "$rc"
    ;;
esac

if [ "$action" = status ]; then
  [ "$#" = 1 ] || die 'Usage: status'
  for receipt in "$Y1_LOG_DIR"/job2-workflows/*.exit; do
    [ ! -f "$receipt" ] || printf '%s: %s\n' "$(basename "$receipt")" "$(cat "$receipt")"
  done
  for model in "${models[@]}"; do
    printf '%s\n' "$model"
    "$Y1_PYTHON" scripts/step06_packed.py status --model "$model" --steps45-root "$Y1_STEPS45_ROOT"
    "$Y1_PYTHON" scripts/step06_packed.py status --model "$model" --steps45-root "$Y1_STEPS45_ROOT" --smoke-scope
  done
  exit
fi

[[ "$model" != *[[:space:]]* && " ${models[*]} " = *" $model "* ]] || die "Unknown cohort model: $model"
case "$action" in
  c7-collect)
    [ "$#" = 3 ] || die 'Specify a model and an idle B300 GPU index.'
    pilot_swap "$model" "$3"
    exit
    ;;
  c7-finish)
    [ "$#" = 2 ] || die 'Specify a model.'
    finish_c7 "$model"
    exit
    ;;
esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || die 'Deploy a clean Step 6 checkout through Git.'
if [ -f "$settings" ]; then
  source "$settings"
fi
[ "${Y1_STORAGE_BACKEND:-}" = s3 ] || die 'Configure private S3 with job2_storage.sh configure.'
case "$action" in
  run|workflow-worker)
    [ "$#" = 3 ] || die 'Specify a model and an idle B300 GPU index.'
    if [ "$action" = run ]; then
      check_workflow_deployment "$model"
      idle_gpu "$3" >/dev/null
      launch_workflow "$model" "$3"
    else
      job2_lane "$model" "$3"
    fi
    exit
    ;;
esac

scope=exploratory-packed log_action="$action" device=
flags=(--model "$model" --steps45-root "$Y1_STEPS45_ROOT")
case "$action" in
  serve|serve-smoke)
    [ "$#" = 2 ] || die 'Specify the model.'
    if [ "$action" = serve-smoke ]; then scope=exploratory-packed-smoke; flags+=(--smoke-scope); fi
    action=serve
    log_action=upload
    ;;
  capture|smoke|restart|restart-smoke)
    [ "$#" = 3 ] || die 'Specify the model and an idle B300 GPU index.'
    device=$(idle_gpu "$3")
    if [[ "$action" = *smoke ]]; then scope=exploratory-packed-smoke; fi
    if [[ "$action" = restart* ]]; then flags+=(--restart); fi
    action=capture
    if [ "$scope" = exploratory-packed-smoke ]; then action=smoke; fi
    log_action=capture
    ;;
  probe|close)
    [ "$#" = 2 ] || die 'Specify the model.'
    ;;
  *) die 'Usage: launch_job2_packed.sh {serve|serve-smoke|probe|close} MODEL | {capture|smoke|restart|restart-smoke} MODEL GPU | status' ;;
esac

out="artifacts/job2/$model/$scope"
mkdir -p "$out"
exec 9>"$out/exploratory-$log_action.submit.lock"
flock -n 9 || die "An exploratory $log_action process is already running."
printf 'running\n' >"$out/exploratory-$log_action.exit"
CUDA_VISIBLE_DEVICES="$device" nohup bash -c '
  receipt=$1; shift
  if "$@"; then rc=0; else rc=$?; fi
  printf "%s\n" "$rc" >"$receipt"
  exit "$rc"
' bash "$out/exploratory-$log_action.exit" "$Y1_PYTHON" scripts/step06_packed.py "$action" \
  "${flags[@]}" \
  >>"$out/exploratory-$log_action.log" 2>&1 </dev/null &
printf '%s submitted as PID %s. Log: %s\n' "$action" "$!" "$out/exploratory-$log_action.log"
