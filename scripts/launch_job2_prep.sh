#!/usr/bin/env bash
# Operator-run on the deployed B300 checkout.
set -euo pipefail
cd -P "$(dirname "$0")/.."
ROOT="$PWD"
export Y1_PYTHON="${Y1_PYTHON:-$HOME/y1-yash-me/exp-venv/bin/python}"
export OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
commit=$(git rev-parse HEAD)
logs="${Y1_LOG_DIR:-$HOME/y1-yash-me/job1-logs}/job2-prep-$commit"
models=(exploratory-qwen2.5-72b-instruct exploratory-qwen3-32b gemma-2-9b-it)

die() { printf '%s\n' "$*" >&2; exit 2; }
step() { "$Y1_PYTHON" "scripts/$1.py" --action "$2" --config "$3"; }
shared_step() { step "$1" "$2" "job1-config/shared/$3.yaml"; }

preflight() {
  [ -x "$Y1_PYTHON" ] || die "Missing environment: $Y1_PYTHON"
  [ ! -e prereg/frozen.json ] || die 'This checkout has a final cohort freeze.'
  [ -z "$(git status --porcelain --untracked-files=no)" ] || die 'Deploy a clean checkout through Git.'
  "$Y1_PYTHON" scripts/prepare_job2_configs.py --check
}

idle_gpu() {
  local index="$1" info used
  [[ "$index" =~ ^(0|[1-9][0-9]*)$ ]] || die "Invalid GPU index: $index"
  info=$(nvidia-smi -i "$index" --query-gpu=uuid,name --format=csv,noheader) || exit 2
  [[ "$info" = GPU-*,*B300* ]] || die "GPU $index requires a B300."
  used=$(nvidia-smi -i "$index" --query-compute-apps=pid --format=csv,noheader) || exit 2
  [ -z "$used" ] || die "GPU $index has an active compute process."
  printf '%s\n' "${info%%,*}"
}

restore_qwen_inputs() {
  local source="${Y1_QWEN_INPUT_ROOT:-$HOME/y1-yash-me/y1-cpu2}" model gate path
  local -a inputs missing=()
  for model in "${models[@]:0:2}"; do
    inputs=("artifacts/job1/$model/pilot-fit" "artifacts/job1/$model/pilot-clusters"
      "artifacts/job1-profile/$model/independent" "artifacts/job1-profile/$model/evaluation"
      "artifacts/exploratory-expansion/$model/pilot-independent" "artifacts/label-swap/$model/pilot-independent"
      "artifacts/label-swap/$model/train-validation-independent" "artifacts/job1-train-validation/$model/independent"
      "artifacts/full-sweep-grid-v2/$model/pairs/splits.json")
    for gate in C2.valid_mass C2.family C2.coherence; do
      inputs+=("reports/gates/$model.$gate.json" "reports/$model./$gate.evidence.json")
    done
    for path in "${inputs[@]}"; do
      if [ ! -e "$path" ]; then
        [ -e "$source/$path" ] || die "Missing Qwen input in both checkouts: $path"
        missing+=("$path")
      fi
    done
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    local archive="$logs/qwen-inputs-$(date -u +%Y%m%dT%H%M%S).tar.gz"
    tar --dereference -C "$source" -czf "$archive.part" "${missing[@]}"
    mv "$archive.part" "$archive"
    (cd "$logs"; sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256"
     sha256sum -c "$(basename "$archive").sha256")
    tar -xkf "$archive" -C "$ROOT"
  fi
}

keep_prior() {
  local path="$1" previous="$logs/prior/$1"
  if [ -e "$path" ]; then
    if [ -e "$previous" ]; then
      previous="$(mktemp -d "$logs/prior-attempt.XXXXXXXX")/$path"
    fi
    mkdir -p "$(dirname "$previous")"
    mv "$path" "$previous"
  fi
}

shared_job1() {
  local model directory gate path
  restore_qwen_inputs
  if [ ! -e "$logs/prior-preserved" ]; then
    for path in artifacts/job1-profile/shared-acceptance/synthetic.json \
      reports/gates/profile.power.*.json reports/profile.power.*.evidence.json; do
      keep_prior "$path"
    done
    for model in "${models[@]}"; do
      for directory in certainty-measurements close-call-repair pair-inputs pairs analysis-clusters train-fit evaluation \
        mixture confounds power-inputs power fit-recovery.json probe-selections probe-inputs; do
        keep_prior "artifacts/job1/$model/$directory"
      done
      keep_prior "reports/validation/$model.close-call-repair.json"
      for gate in C2.certainty C3 C2.utility_gate C2.mixture C3.confounds C7; do
        keep_prior "reports/gates/$model.$gate.json"
        keep_prior "reports/$model./$gate.evidence.json"
      done
    done
    touch "$logs/prior-preserved"
  fi
  shared_step step02b_profile synthetic profile-acceptance
  accepted_job1
}

accepted_job1() {
  local model
  "$Y1_PYTHON" - <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "src")
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import read_json
from econ_interp.stage0.profile.power import require_afriat

require_afriat(
    [read_json(Path("reports/gates/profile.power.afriat.json"))],
    parse_data(Path("config/scientific-spec.yaml").read_bytes()),
    [read_json(Path(name)) for name in (
        "reports/profile.power.afriat.evidence.json",
        "artifacts/job1-profile/shared-acceptance/synthetic.json",
    )],
    parse_data(Path("config/gates.yaml").read_bytes()),
)
PY
  for model in "${models[@]:0:2}"; do
    step step02_behavior re-emit-roster-gates "job1-config/$model/re-emit-roster-gates.yaml"
  done
}

job1() {
  local model="$1" config="job1-config/$1" job="artifacts/job1/$1"
  pairs() { step step01b_pairs "$1" "$config/$2.yaml"; }
  behavior() { step step02_behavior "$1" "$config/$2.yaml"; }
  # Run a step whose recorded FAIL has a prescribed continuation. Only a report written by this run counts.
  or_branch() {
    local report="reports/gates/$model.$1.json" branch="$2" previous code
    shift 2
    previous=$("$Y1_PYTHON" -c 'import os, sys; p=sys.argv[1]; print(os.stat(p).st_mtime_ns if os.path.isfile(p) else "")' "$report")
    "$@" || {
      code="$?"
      [ "$code" -eq 2 ] && "$Y1_PYTHON" - "$report" "$previous" "$branch" <<'PY' || exit "$code"
import json, os, sys
path, previous, branch = sys.argv[1:]
with open(path) as handle:
    report = json.load(handle)
sys.exit(str(os.stat(path).st_mtime_ns) == previous or
         (report.get("decision"), report.get("branch_taken")) != ("FAIL", branch))
PY
    }
  }
  score() {
    if [ -f "$job/$2/complete.json" ]; then return; fi
    "$Y1_PYTHON" scripts/step02_behavior.py --config config/experiment/stage0.yaml \
      --runtime-profile config/runtime/h100.yaml --phase pilot-inference --context-mode independent \
      --capture off --model-config-path "config/models/$model.yaml" \
      --stimuli-path "$job/$1" --output-path "$job/$2"
  }
  if [ "${2:-}" = pair-inputs ]; then
    keep_prior "$job/pair-inputs/primary-recipient-supply.json"
  else
    pairs certainty-design certainty-design
    score certainty-stimuli certainty-scores
    pairs evaluation-inputs certainty-evaluation-inputs
    behavior certainty certainty
    behavior build-cluster-manifest close-call-clusters
    pairs close-call-repair close-call-repair
  fi
  pairs inputs pair-inputs
  pairs build pairs
  behavior build-cluster-manifest analysis-clusters
  pairs swap-design pilot-swap-design
  score pilot-swap-stimuli pilot-swap-scores
  behavior train-fit train-fit
  or_branch C2.utility_gate ev behavior evaluate evaluate
  behavior mixture mixture
  pairs confounds confounds
  pairs power-inputs power-inputs
  # D73: a C7 failure is recorded and the lane continues with the causal headline unresolved.
  or_branch C7 causal_headline_unresolved step step03_freeze power "$config/power.yaml"
  behavior recovery fit-recovery
  "$Y1_PYTHON" scripts/prepare_job2_probe.py --config "$config/probe.yaml"
  "$Y1_PYTHON" scripts/prepare_job2_probe.py --config "$config/probe.yaml" --action plan-archive \
    --operator "job2-config/operator/$model.yaml"
}

parity() {
  local arch receipt rc=0
  for arch in qwen2 qwen3 gemma2; do
    receipt="reports/validation/job2-target-$arch.json"
    if current_receipt "$receipt"; then
      if ! current_receipt "$receipt" decision PASS; then rc=1; fi
      printf 'Using recorded parity result: %s\n' "$receipt"
    else
      keep_prior "$receipt"
      "$Y1_PYTHON" scripts/accept_job2_target.py --config "job2-config/target-acceptance/$arch.yaml" || rc=1
    fi
  done
  return "$rc"
}

current_receipt() {
  [ -f "$1" ] || return 1
  "$Y1_PYTHON" - "$1" "$commit" "${2:-}" "${3:-}" <<'PY'
import json, sys
from pathlib import Path
path, commit, field, expected = sys.argv[1:]
value = json.loads(Path(path).read_text())
sys.exit(value.get('git_commit') != commit or (bool(field) and value.get(field) != expected))
PY
}

benchmark_estimate() {
  local receipt=artifacts/job1-benchmark/qwen2.5-72b-estimate.json
  if ! current_receipt "$receipt" status TIMING_SAMPLE; then
    keep_prior "$receipt"
    shared_step step00_benchmark prepare benchmark-prepare
    shared_step step00_benchmark estimate benchmark-qwen-72b-estimate
  fi
  cat "$receipt"
}

full_model_timing() {
  local receipt="artifacts/job1-benchmark/$2.json"
  if ! current_receipt "$receipt" status TIMED; then
    keep_prior "$receipt"
    shared_step step00_benchmark run "$1"
  fi
}

benchmark() {
  logged human1-qwen72 full_model_timing benchmark-qwen-72b qwen2.5-72b
  logged human1-gemma9 full_model_timing benchmark-gemma-9b gemma-2-9b-it
  if ! current_receipt reports/gates/technical_benchmark.json; then
    keep_prior reports/gates/technical_benchmark.json
    keep_prior reports/technical-benchmark.evidence.json
    keep_prior decisions/HUMAN-1.json
  fi
  "$Y1_PYTHON" scripts/step00_benchmark.py --action certify --config job1-config/shared/benchmark-certify.yaml \
    --run-directory "reports/analytical-runs/benchmark-certify-$commit"
}

logged() {
  local label="$1" rc=0
  shift
  if [ -f "$logs/$label.exit" ] && [ "$(cat "$logs/$label.exit")" = 0 ]; then return 0; fi
  # The child keeps errexit even while the supervisor records failures.
  bash scripts/launch_job2_prep.sh worker "$@" >>"$logs/$label.log" 2>&1 || rc=$?
  printf '%s\n' "$rc" >"$logs/$label.exit"
  return "$rc"
}

completed() {
  [ -f "$logs/$1.exit" ] && [ "$(cat "$logs/$1.exit")" = 0 ]
}

prepare_freeze() {
  [ -f reports/environment_lock/linux-nvidia.json ] || die 'Missing Linux/NVIDIA environment lock.'
  PYTHONPATH=src "$Y1_PYTHON" -c 'from pathlib import Path; from econ_interp.shared.guards import decision; decision(Path.cwd(), "HUMAN-1")'
  if ! current_receipt prereg/frozen_candidate.json; then
    keep_prior prereg/frozen_candidate.json
  fi
  shared_step step03_freeze selections freeze-selections
  step step03_freeze prepare job1-config/cohort-freeze.yaml
}

prepare_if_ready() {
  (
    flock 8 || exit 2
    if [ -f "$logs/job1-state" ] && [ "$(cat "$logs/job1-state")" = JOINED ] && completed human1; then
      logged freeze-candidate prepare_freeze
    fi
  ) 8>"$logs/freeze-candidate.lock"
}

supervise() {
  local index=0 technical_pid model pid shared_worker="$5"
  local -a pids=()
  (
    export CUDA_VISIBLE_DEVICES="$4"
    logged parity parity || true
    logged human1-estimate benchmark_estimate
  ) &
  technical_pid="$!"
  if ! logged shared "$shared_worker"; then
    (
      flock 8
      printf 'BLOCKED_SHARED\n' >"$logs/job1-state"
    ) 8>"$logs/freeze-candidate.lock"
    wait "$technical_pid" || true
    printf 'Shared acceptance did not clear. Review %s/shared.log\n' "$logs" >&2
    return 2
  fi
  while [ "$index" -lt 3 ]; do
    model="${models[$index]}"
    CUDA_VISIBLE_DEVICES="$1" logged "$model" job1 "$model" &
    pids+=("$!")
    shift
    index=$((index+1))
  done
  for pid in "${pids[@]}"; do wait "$pid" || true; done
  logged gate-table gate_table || true
  (
    flock 8
    printf 'JOINED\n' >"$logs/job1-state"
  ) 8>"$logs/freeze-candidate.lock"
  prepare_if_ready || true
  wait "$technical_pid" || true
  printf 'Job 1, parity and estimate lanes have returned. Review %s/*.exit and %s/*.log\n' "$logs" "$logs"
}

case "${1:-}" in
  start|resume-after-acceptance)
    shared_worker=shared_job1
    if [ "$1" = resume-after-acceptance ]; then shared_worker=accepted_job1; fi
    shift
    [ "$#" = 4 ] || die 'Specify four idle B300 GPU indices.'
    [ "$(printf '%s\n' "$@" | sort -u | wc -l)" -eq 4 ] || die 'Assign distinct GPUs.'
    preflight
    if [ "$shared_worker" = accepted_job1 ]; then
      for path in artifacts/job1-profile/shared-acceptance/synthetic.json \
        reports/gates/profile.power.afriat.json reports/profile.power.afriat.evidence.json; do
        [ -f "$path" ] || die "Missing shared acceptance checkpoint: $path"
      done
    fi
    mkdir -p "$logs"
    exec 9>"$logs/launch.lock"
    flock -n 9 || die 'The preparation launcher already owns this checkout.'
    devices=()
    for index in "$@"; do
      device=$(idle_gpu "$index")
      devices+=("$device")
    done
    (
      flock 8
      printf 'RUNNING\n' >"$logs/job1-state"
    ) 8>"$logs/freeze-candidate.lock"
    nohup bash scripts/launch_job2_prep.sh supervise "${devices[@]}" "$shared_worker" \
      >>"$logs/supervisor.log" 2>&1 </dev/null &
    printf 'Preparation submitted as PID %s. Logs: %s\n' "$!" "$logs"
    ;;
  finish-timing)
    [ "$#" = 2 ] || die 'Specify one idle B300 GPU index for the full timings.'
    preflight
    mkdir -p "$logs"
    exec 9>"$logs/timing.lock"
    flock -n 9 || die 'A technical lane is already running.'
    if completed human1; then
      printf 'HUMAN-1 timing already completed. Logs: %s\n' "$logs"
      exit 0
    fi
    completed human1-estimate && current_receipt artifacts/job1-benchmark/qwen2.5-72b-estimate.json status TIMING_SAMPLE \
      || die 'Review the completed 72B timing estimate for this commit before starting the full timings.'
    device=$(idle_gpu "$2")
    nohup bash scripts/launch_job2_prep.sh supervise-timing "$device" \
      >>"$logs/supervisor-timing.log" 2>&1 </dev/null &
    printf 'Full HUMAN-1 timings submitted as PID %s. Logs: %s\n' "$!" "$logs"
    ;;
  refresh-technical)
    [ "$#" = 2 ] || die 'Specify one idle B300 GPU index for parity and the timing estimate.'
    preflight
    mkdir -p "$logs"
    exec 8>"$logs/launch.lock" 9>"$logs/timing.lock"
    flock -sn 8 && flock -n 9 || die 'A preparation or technical lane is already running.'
    if completed parity && completed human1-estimate; then
      printf 'Parity and timing estimate already completed. Logs: %s\n' "$logs"
      exit 0
    fi
    device=$(idle_gpu "$2")
    nohup bash scripts/launch_job2_prep.sh supervise-technical "$device" \
      >>"$logs/supervisor-technical.log" 2>&1 </dev/null &
    printf 'Technical refresh submitted as PID %s. Logs: %s\n' "$!" "$logs"
    ;;
  resume-pair-inputs)
    [ "$#" = 3 ] || die 'Specify a cohort model and an idle B300 GPU index.'
    model="$2"
    [[ "$model" != *[[:space:]]* && " ${models[*]} " = *" $model "* ]] || die "Unknown cohort model: $model"
    preflight
    mkdir -p "$logs"
    exec 8>"$logs/launch.lock" 9>"$logs/$model.lock"
    flock -sn 8 && flock -n 9 || die 'A preparation or model lane is already running.'
    if completed "$model"; then
      printf 'Model lane already completed. Logs: %s\n' "$logs"
      exit 0
    fi
    job="artifacts/job1/$model"
    [ -f "$job/close-call-repair/repair.json" ] || die "Missing saved close-call repair for $model."
    [ ! -e "$job/pair-inputs/inputs.json" ] || die "Pair inputs already completed for $model. Review its current checkpoint."
    device=$(idle_gpu "$3")
    nohup bash scripts/launch_job2_prep.sh supervise-pair-inputs "$device" "$model" \
      >>"$logs/supervisor-$model.log" 2>&1 </dev/null &
    printf 'Pair-input continuation submitted as PID %s. Logs: %s\n' "$!" "$logs"
    ;;
  prepare-freeze)
    [ "$#" = 1 ] || die 'prepare-freeze takes no arguments.'
    preflight
    mkdir -p "$logs"
    exec 8>"$logs/freeze-candidate.lock" 9>"$logs/launch.lock" 7>"$logs/timing.lock"
    flock -n 9 && flock -n 7 && flock -n 8 || die 'A preparation, timing or freeze lane is already running.'
    [ -f decisions/HUMAN-1.json ] && current_receipt reports/gates/technical_benchmark.json decision PASS \
      || die 'Prepare a validated HUMAN-1 receipt for this commit first.'
    logged freeze-candidate prepare_freeze
    ;;
  supervise)
    shift
    supervise "$@"
    ;;
  supervise-timing)
    export CUDA_VISIBLE_DEVICES="$2"
    logged human1 benchmark
    prepare_if_ready
    ;;
  supervise-technical)
    export CUDA_VISIBLE_DEVICES="$2"
    status=0
    logged parity parity || status=$?
    logged human1-estimate benchmark_estimate || status=$?
    exit "$status"
    ;;
  supervise-pair-inputs)
    export CUDA_VISIBLE_DEVICES="$2"
    logged "$3" job1 "$3" pair-inputs
    ;;
  worker)
    shift
    case "$1" in
      shared_job1|accepted_job1|parity|benchmark_estimate|benchmark|job1|full_model_timing|prepare_freeze) "$@" ;;
      gate_table) shared_step step02_behavior gate-table gate-table ;;
      *) die 'Unknown preparation task.' ;;
    esac
    ;;
  *) die 'Usage: bash scripts/launch_job2_prep.sh {start|resume-after-acceptance} GPU_72B GPU_QWEN3 GPU_GEMMA GPU_TECHNICAL | resume-pair-inputs MODEL GPU | refresh-technical GPU | finish-timing GPU | prepare-freeze' ;;
esac
