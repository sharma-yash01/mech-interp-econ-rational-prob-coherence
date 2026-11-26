#!/usr/bin/env bash
# Source/outputs must already be staged on a persistent filesystem.
set -euo pipefail
: "${Y1_ROOT:?Set Y1_ROOT to the staged experimentation package}"
: "${Y1_PYTHON:?Set Y1_PYTHON to the isolated target interpreter}"
: "${Y1_PHASE:?Set Y1_PHASE to the eligible production sweep phase}"
export Y1_ROOT Y1_PYTHON
exec bash "$Y1_ROOT/scripts/run_experiment.sh" "$Y1_PHASE" "$@"
