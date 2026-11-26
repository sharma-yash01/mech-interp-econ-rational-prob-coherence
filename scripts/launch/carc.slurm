#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@120
# Set account, partition, GPUs, CPUs, RAM, time and log paths at sbatch submission.
# The selected site/account allocation is not inferred by this template.
set -euo pipefail
: "${Y1_ROOT:?Set Y1_ROOT}"
child=''
interrupt() { if [[ -n "$child" ]]; then kill -TERM "$child" 2>/dev/null || true; fi; }
trap interrupt USR1 TERM INT
bash "$Y1_ROOT/scripts/launch/run.sh" "$@" &
child=$!
set +e
wait "$child"
status=$?
# A signal interrupts wait before the child has finished flushing its last record.
if kill -0 "$child" 2>/dev/null; then wait "$child"; status=$?; fi
exit "$status"
