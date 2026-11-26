#!/usr/bin/env bash
# Run on an already allocated CUDA instance; does not provision resources.
set -euo pipefail
: "${Y1_ROOT:?Set Y1_ROOT on persistent storage}"
exec bash "$Y1_ROOT/scripts/launch/run.sh" "$@"
