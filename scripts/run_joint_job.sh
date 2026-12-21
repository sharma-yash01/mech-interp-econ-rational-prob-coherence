#!/usr/bin/env bash
# Runs on an existing host; provisioning and host termination are operator-owned.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${Y1_PYTHON:-python3}" -u "$script_dir/supervise_joint_job.py" "$@"
