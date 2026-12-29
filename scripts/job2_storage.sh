#!/usr/bin/env bash
# Job 2 private S3 setup and checksummed batch backup. Operator-run.
set -euo pipefail
ROOT=$(cd -P "$(dirname "$0")/.." && pwd)
Y1_BASE="${Y1_BASE:-$HOME/y1-yash-me}"
Y1_STEPS45_ROOT="${Y1_STEPS45_ROOT:-$Y1_BASE/mech-interp-econ-rational-prob-coherence}"
Y1_PYTHON="${Y1_PYTHON:-$Y1_BASE/exp-venv/bin/python}"
Y1_LOG_DIR="${Y1_LOG_DIR:-$Y1_BASE/job1-logs}"
settings="$Y1_BASE/job2-storage-v28.env"
models=(exploratory-qwen2.5-72b-instruct exploratory-qwen3-32b gemma-2-9b-it)
die() { printf '%s\n' "$*" >&2; exit 2; }

bootstrap_y1_s3() (
  aws --version
  aws configure list
  aws s3api list-buckets --query 'Buckets[].Name'
  region=us-west-2
  suffix=$(openssl rand -hex 5)
  bucket="y1-act-$suffix"
  writer="y1-hydra-writer-$suffix"
  owner=$(aws sts get-caller-identity --query Account --output text)
  topic=''
  read -r -p 'SNS alert email (blank to disable): ' email

  aws s3api create-bucket --bucket "$bucket" --region "$region" \
    --create-bucket-configuration "LocationConstraint=$region"
  aws s3api put-public-access-block --bucket "$bucket" --region "$region" \
    --public-access-block-configuration \
    BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
  aws s3api put-bucket-versioning --bucket "$bucket" --region "$region" \
    --versioning-configuration Status=Enabled
  aws s3api put-bucket-encryption --bucket "$bucket" --region "$region" \
    --server-side-encryption-configuration \
    '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
  aws s3api put-bucket-lifecycle-configuration --bucket "$bucket" --region "$region" \
    --lifecycle-configuration '{"Rules":[
      {"ID":"setup","Status":"Enabled","Filter":{"Prefix":"y1/setup/"},"Expiration":{"Days":1},"NoncurrentVersionExpiration":{"NoncurrentDays":1}},
      {"ID":"parts","Status":"Enabled","Filter":{"Prefix":""},"AbortIncompleteMultipartUpload":{"DaysAfterInitiation":2}}
    ]}'
  sns_statement=''
  if [ -n "$email" ]; then
    topic=$(aws sns create-topic --name "y1-alerts-$suffix" --region "$region" \
      --query TopicArn --output text)
    aws sns subscribe --region "$region" --topic-arn "$topic" \
      --protocol email --notification-endpoint "$email"
    sns_statement=',{"Effect":"Allow","Action":"sns:Publish","Resource":"'"$topic"'"}'
  fi
  policy=$(cat <<EOF
{"Version":"2012-10-17","Statement":[
 {"Effect":"Allow","Action":["s3:GetBucketLocation","s3:GetBucketPublicAccessBlock","s3:GetBucketVersioning"],"Resource":"arn:aws:s3:::$bucket"},
 {"Effect":"Allow","Action":"s3:ListBucket","Resource":"arn:aws:s3:::$bucket","Condition":{"StringLike":{"s3:prefix":["y1/*"]}}},
 {"Effect":"Allow","Action":["s3:PutObject","s3:GetObject","s3:GetObjectVersion","s3:AbortMultipartUpload"],"Resource":"arn:aws:s3:::$bucket/y1/*"}
 $sns_statement
]}
EOF
)
  aws iam create-user --user-name "$writer"
  aws iam put-user-policy --user-name "$writer" --policy-name y1-s3 --policy-document "$policy"
  printf 'Bucket: %s\nOwner: %s\nRegion: %s\nSNS topic: %s\n' "$bucket" "$owner" "$region" "$topic"
  aws iam create-access-key --user-name "$writer" \
    --query 'AccessKey.[AccessKeyId,SecretAccessKey]' --output text
)

configure_storage() (
  mkdir -p "$Y1_BASE"
  aws --version
  aws configure --profile y1-s3
  read -r -p 'Bucket name: ' bucket
  read -r -p 'Bucket owner account ID: ' owner
  read -r -p 'SNS topic ARN (blank to disable): ' topic
  [[ "$bucket" =~ ^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$ && "$owner" =~ ^[0-9]{12}$ ]] ||
    die 'Invalid S3 bucket name or account ID.'
  [[ -z "$topic" || "$topic" =~ ^arn:aws:sns:us-west-2:[0-9]{12}:[a-zA-Z0-9_-]+$ ]] ||
    die 'Invalid SNS topic ARN.'
  (
    umask 077
    cat > "$settings" <<EOF
export AWS_PROFILE=y1-s3
export Y1_STORAGE_BACKEND=s3
export Y1_STORAGE_CHUNK_TOKENS=128
export Y1_STORAGE_MAX_OBJECT_BYTES=1050000000
export Y1_STORAGE_SPOOL_BYTES=24000000000
export Y1_STORAGE_RESERVE_BYTES=10000000000
export Y1_STORAGE_READER_CACHE_BYTES=1050000000
export Y1_STORAGE_WORKERS=4
export Y1_STORAGE_QUEUE_OBJECTS=16
export Y1_STORAGE_ATTEMPTS=5
export Y1_STORAGE_RETRY_SECONDS=1.0
export Y1_STORAGE_TIMEOUT_SECONDS=60
export Y1_STORAGE_REMOTE_BUDGET_BYTES=1500000000000
export Y1_S3_BUCKET='$bucket'
export Y1_S3_OWNER='$owner'
export Y1_S3_PARTITION=aws
export Y1_S3_REGION=us-west-2
export Y1_S3_PREFIX=y1/step6-v28
export Y1_S3_ENCRYPTION=AES256
export Y1_STEP6_SNS_TOPIC='$topic'
EOF
  )
  chmod 600 "$settings"
  source "$settings"
  aws s3api get-public-access-block --bucket "$Y1_S3_BUCKET" --expected-bucket-owner "$Y1_S3_OWNER"
  aws s3api get-bucket-versioning --bucket "$Y1_S3_BUCKET" --expected-bucket-owner "$Y1_S3_OWNER"
  aws s3 ls "s3://$Y1_S3_BUCKET/y1/"
  df -h "$Y1_BASE"
)

start_sync() (
  mkdir -p "$Y1_SYNC_DIR/artifacts" "$Y1_SYNC_DIR/reports"
  flock -n "$Y1_SYNC_DIR/sync.lock" true || die 'The tarball syncer is already running.'
  (
    umask 077
    cat > "$Y1_SYNC_DIR/sync.json" <<EOF
{"artifacts":"$Y1_SYNC_DIR/artifacts","reports":"$Y1_SYNC_DIR/reports",
 "destination":"$Y1_BATCH_DEST","interval_seconds":300}
EOF
  )
  nohup flock -n -F "$Y1_SYNC_DIR/sync.lock" \
    "$Y1_PYTHON" "$ROOT/scripts/job_s3_sync.py" --config "$Y1_SYNC_DIR/sync.json" \
    >>"$Y1_SYNC_DIR/sync.log" 2>&1 </dev/null &
  echo $! > "$Y1_SYNC_DIR/sync.pid"
  printf 'Sync log: %s/sync.log\n' "$Y1_SYNC_DIR"
)

speed_check() (
  set -euo pipefail
  speed=$(mktemp "$Y1_SYNC_DIR/speed.XXXXXXXX")
  trap 'rm -f "$speed"' EXIT
  head -c 1073741824 /dev/urandom > "$speed"
  time (
    pids=()
    for i in {1..8}; do
      aws s3 cp --only-show-errors "$speed" "s3://$Y1_S3_BUCKET/y1/setup/$(basename "$speed")-$i" &
      pids+=("$!")
    done
    result=0
    for pid in "${pids[@]}"; do wait "$pid" || result=1; done
    exit "$result"
  )
)

seal_batch() (
  local name=$1 stage=$2 sha
  shift 2
  cd "$stage"
  # Keep the lock outside the syncer's staging directories.
  exec 9>"$Y1_SYNC_DIR/$name.lock"
  flock 9
  if [ -f "$name.sha256" ]; then
    sha256sum -c "$name.sha256"
    return
  fi
  tar -czf "$name.partial" "$@"
  tar -tzf "$name.partial" >/dev/null
  PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$Y1_PYTHON" - "$name.partial" <<'PY_SCAN'
import os
import sys
import tarfile
from econ_mechanistic.stage1.packed_archive import scan

forbidden = tuple(os.environ.get(key) for key in ('Y1_S3_BUCKET', 'Y1_S3_OWNER', 'Y1_STEP6_SNS_TOPIC',
                                                 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'))
with tarfile.open(sys.argv[1]) as archive:
    for member in archive:
        scan(member.name.encode(), forbidden)
        if member.isfile():
            try:
                scan(archive.extractfile(member).read(), forbidden, binary=member.name.endswith('.parquet'))
            except RuntimeError:
                sys.exit(f'Private value in backup member {member.name}; archive kept local.')
PY_SCAN
  sha=$(sha256sum "$name.partial" | cut -d' ' -f1)
  printf '%s  %s\n' "$sha" "$name" > "$name.sha256.partial"
  mv "$name.partial" "$name"
  mv "$name.sha256.partial" "$name.sha256"
  sha256sum -c "$name.sha256"
)

publish_steps45() (
  set -euo pipefail
  m=$1
  phase=exploratory-pre-freeze
  run="artifacts/job2/$m/$phase"
  reports="reports/$phase"
  logs="$Y1_LOG_DIR/job2-pre-freeze-$steps45_commit"
  stage="$Y1_SYNC_DIR/artifacts"
  name="$m-steps45-$steps45_commit.tar.gz"
  cd "$Y1_STEPS45_ROOT"
  state=$(cat "$logs/$m.run.exit")
  [[ "$state" =~ ^[0-9]+$ ]]
  # Keep a partial/failed checkpoint distinct from a later successful run.
  if [ "$state" != 0 ] || [ ! -s "$run/step05.json" ]; then
    event=$(sha256sum "$logs/$m.run.log" | cut -c1-16)
    name="$m-steps45-$steps45_commit-incomplete-$event.tar.gz"
  fi
  members=(-C "$logs" "$m.run.log" "$m.run.exit" -C "$Y1_STEPS45_ROOT")
  for f in "$run"/*.json "$reports/gates/$m."*.json "$reports/$m." \
           "$reports/stops/"*".$m.yaml" "prereg/$phase/$m.json" "prereg/$phase/$m.probe.json" \
           "reports/gates/$m.C7.json" "reports/$m./C7.evidence.json" \
           "artifacts/job1/$m/pilot-swap-scores/complete.json" \
           "artifacts/job1/$m/power/power.json"; do
    [ ! -e "$f" ] || members+=("$f")
  done
  seal_batch "$name" "$stage" "${members[@]}"
)

publish_workflow() (
  m=$1
  log=$2
  log_dir="$Y1_LOG_DIR/job2-workflows"
  log_name=$(basename "$log")
  [[ "$log" = "$log_dir/$log_name" && "$log_name" = "$m."* && -f "$log" && -f "$log.run.exit" ]] ||
    die 'Expected a finished model workflow log.'
  # Snapshot only small records and operator logs; the normal uploader owns tensor packs.
  work=$(mktemp -d "$Y1_SYNC_DIR/diagnostics.XXXXXXXX")
  trap 'rm -r "$work"' EXIT
  mkdir -p "$work/workflow"
  cp "$log.run.exit" "$work/workflow/"
  cp "$log" "$work/workflow/"
  for scope in exploratory-packed-smoke exploratory-packed; do
    mkdir -p "$work/$scope"
    for name in upload-status capture-error nonfinite packing-estimate attention-timing attention-timing-estimate \
                restore-check capture-complete step06 step06-binding upload-complete; do
      item="$ROOT/artifacts/job2/$m/$scope/exploratory-$name.json"
      [ ! -f "$item" ] || cp "$item" "$work/$scope/"
    done
    for action in upload capture probe close; do
      for ext in exit log; do
        item="$ROOT/artifacts/job2/$m/$scope/exploratory-$action.$ext"
        [ ! -f "$item" ] || cp "$item" "$work/$scope/"
      done
    done
  done
  # Keep sensitive log lines local, even when an AWS exception prints request metadata.
  PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$Y1_PYTHON" - "$work" <<'PY_LOGS'
import os
import sys
from pathlib import Path
from econ_interp.shared.guards import Blocked
from econ_mechanistic.stage1.packed_archive import scan

forbidden = tuple(os.environ.get(key) for key in ('Y1_S3_BUCKET', 'Y1_S3_OWNER', 'Y1_STEP6_SNS_TOPIC',
                                                 'AWS_ACCESS_KEY_ID', 'AWS_SECRET_ACCESS_KEY', 'AWS_SESSION_TOKEN'))
for path in Path(sys.argv[1]).rglob('*'):
    if path.suffix != '.log' and path.parent.name != 'workflow':
        continue
    lines = []
    for line in path.read_bytes().splitlines(keepends=True):
        try:
            scan(line, forbidden)
        except Blocked:
            line = b'[Private log line retained on Hydra]\n'
        lines.append(line)
    path.write_bytes(b''.join(lines))
PY_LOGS
  seal_batch "$log_name-diagnostics.tar.gz" "$Y1_SYNC_DIR/artifacts" -C "$work" workflow \
    exploratory-packed-smoke exploratory-packed
)

publish_c7_scores() (
  set -euo pipefail
  m=$1
  job="artifacts/job1/$m"
  stage="$Y1_SYNC_DIR/artifacts"
  name="$m-c7-pilot-swaps-$steps45_commit.tar.gz"
  cd "$Y1_STEPS45_ROOT"
  test -s "$job/pilot-swap-scores/complete.json"
  seal_batch "$name" "$stage" --exclude='*.partial' --exclude='*.partial-*' \
    -C "$Y1_STEPS45_ROOT" "$job/pilot-swap-stimuli" "$job/pilot-swap-scores"
)

restore_batches() (
  read -r -p 'S3 bucket: ' bucket
  read -r -p 'Steps 4–5 commit ID: ' commit
  restore=$(mktemp -d "$HOME/y1-job2-restore.XXXXXXXX")
  cd "$restore"
  aws s3 cp --recursive --exclude '*' --include '*.tar.gz' --include '*.tar.gz.sha256' \
    "s3://$bucket/y1/job2-batches-v28/$commit/artifacts/" .
  for archive in ./*.tar.gz; do shasum -a 256 -c "$archive.sha256"; done
  for archive in ./*.tar.gz; do
    mkdir "${archive%.tar.gz}"
    tar -xzf "$archive" -C "${archive%.tar.gz}"
  done
  printf 'Verified archives and extracted results: %s\n' "$restore"
)


case "${1:-}" in
  bootstrap) bootstrap_y1_s3; exit ;;
  configure) configure_storage; exit ;;
  restore) restore_batches; exit ;;
esac
source "$settings"
steps45_commit=$(git -C "$Y1_STEPS45_ROOT" rev-parse HEAD)
Y1_SYNC_DIR="${Y1_SYNC_DIR:-$Y1_BASE/s3-batches-v28/$steps45_commit}"
Y1_BATCH_DEST="s3://$Y1_S3_BUCKET/y1/job2-batches-v28/$steps45_commit"

case "${1:-}" in
  start) start_sync ;;
  status) tail -n 10 "$Y1_SYNC_DIR/sync.log"; aws s3 ls "$Y1_BATCH_DEST/artifacts/" ;;
  speed) speed_check ;;
  stage)
    mkdir -p "$Y1_SYNC_DIR/artifacts"
    for m in "${models[@]}"; do
      receipt="$Y1_LOG_DIR/job2-pre-freeze-$steps45_commit/$m.run.exit"
      state=$(cat "$receipt" 2>/dev/null || true)
      if [[ "$state" =~ ^[0-9]+$ ]]; then
        publish_steps45 "$m"
      else
        printf 'Batch pending for %s\n' "$m"
      fi
    done
    ;;
  stage-model|stage-workflow|stage-c7)
    m="${2:-}"
    [[ " ${models[*]} " = *" $m "* ]] || die 'Specify a cohort model.'
    mkdir -p "$Y1_SYNC_DIR/artifacts"
    case "$1" in
      stage-model) publish_steps45 "$m" ;;
      stage-workflow) publish_workflow "$m" "${3:?Specify the workflow log path.}" ;;
      stage-c7) publish_c7_scores "$m" ;;
    esac
    ;;
  verify)
    shopt -s nullglob
    archives=("$Y1_SYNC_DIR"/artifacts/*.tar.gz)
    [ "${#archives[@]}" -gt 0 ] || die 'No local backup archives to compare.'
    check_tmp=$(mktemp "$Y1_SYNC_DIR/remote-check.XXXXXXXX")
    trap 'rm -f "$check_tmp"' EXIT
    for archive in "${archives[@]}"; do
      name=$(basename "$archive")
      [ -s "$archive.sha256" ] || die "Local checksum sidecar missing for $name."
      remote_bytes=$(aws s3api head-object --bucket "$Y1_S3_BUCKET" \
        --key "${Y1_BATCH_DEST#s3://$Y1_S3_BUCKET/}/artifacts/$name" --query ContentLength --output text)
      [ "$remote_bytes" = "$(wc -c < "$archive" | tr -d '[:space:]')" ] ||
        die "S3 length differs for $name."
      aws s3 cp --only-show-errors --checksum-mode ENABLED "$Y1_BATCH_DEST/artifacts/$name.sha256" "$check_tmp"
      cmp -s "$archive.sha256" "$check_tmp" || die "S3 checksum sidecar differs for $name."
      printf 'S3 archive and checksum sidecar present: %s\n' "$name"
    done
    ;;
  stop)
    pid=$(cat "$Y1_SYNC_DIR/sync.pid")
    [[ "$pid" =~ ^[1-9][0-9]*$ ]] && ps -p "$pid" -o command= | grep -Fq "$Y1_SYNC_DIR/sync.json" ||
      die 'No matching tarball syncer process.'
    kill -TERM "$pid"
    printf 'Final sync log: %s/sync.log\n' "$Y1_SYNC_DIR"
    ;;
  *) die 'Usage: job2_storage.sh {bootstrap|configure|start|status|speed|stage|stage-model MODEL|stage-c7 MODEL|verify|stop|restore}' ;;
esac
