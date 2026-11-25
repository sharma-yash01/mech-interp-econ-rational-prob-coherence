#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ ${1:-} == --help ]]; then exec bash "$script_dir/run_experiment.sh" --help; fi
[[ $# == 0 ]] || { echo 'This launcher accepts no arguments; phase is train-validation-inference.' >&2; exit 2; }
exec bash "$script_dir/run_experiment.sh" train-validation-inference

