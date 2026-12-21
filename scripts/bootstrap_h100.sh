#!/usr/bin/env bash
# Install on an already allocated Linux/NVIDIA host. Never provisions resources.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    cat <<'USAGE'
Usage: bash scripts/bootstrap_h100.sh
Environment: Y1_ROOT (package), Y1_VENV (isolated environment),
             Y1_BOOTSTRAP_PYTHON (default python3.11).
Run from the standalone package. Release bundles include collection stimuli.
Installs dependencies; creates a target lock only if absent. No model inference.
USAGE
    exit 0
fi
[[ $# == 0 ]] || { echo 'Unexpected arguments; use --help.' >&2; exit 2; }
trap 'echo "Bootstrap failed at line $LINENO; collection has not started." >&2' ERR
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
Y1_ROOT=$(cd -- "${Y1_ROOT:-$script_dir/..}" && pwd)
cd "$Y1_ROOT"
[[ $(uname -s) == Linux ]] || { echo 'Bootstrap requires the allocated Linux/NVIDIA host.' >&2; exit 2; }
[[ -f src/econ_mechanistic/shared/path_patching.py && -f config/contracts/proposal.md && -f PLAN.md ]] || {
    echo 'Incomplete standalone package: missing bundled code or contract snapshots.' >&2; exit 2;
}
Y1_VENV=${Y1_VENV:-$Y1_ROOT/.venv}
if [[ -e "$Y1_VENV" && ! -f "$Y1_VENV/pyvenv.cfg" ]]; then
    echo 'Y1_VENV exists but is not a virtual environment; refusing to overwrite it.' >&2
    exit 2
fi
if [[ ! -f "$Y1_VENV/pyvenv.cfg" ]]; then
    "${Y1_BOOTSTRAP_PYTHON:-python3.11}" -m venv "$Y1_VENV"
fi
Y1_VENV=$(cd -- "$Y1_VENV" && pwd)
py="$Y1_VENV/bin/python"
"$py" - <<'PY'
from pathlib import Path
import sys
if sys.version_info < (3, 11) or sys.prefix == sys.base_prefix:
    raise SystemExit('An isolated Python >=3.11 environment is required')
if 'include-system-site-packages = true' in (Path(sys.prefix)/'pyvenv.cfg').read_text().lower():
    raise SystemExit('System site packages must be disabled')
PY
lock=requirements/linux-nvidia.lock
direct=requirements.in
if [[ -f requirements/linux-nvidia.in ]]; then direct=requirements/linux-nvidia.in; fi
if [[ -f "$lock" ]]; then
    # Local code comes from this package, never from PyPI or sibling checkouts.
    install_file=$(mktemp)
    trap 'rm -f -- "$install_file"' EXIT
    "$py" - "$lock" "$install_file" <<'PY'
from pathlib import Path
import sys
local = {'mech-interp-econ-rational-prob-coherence', 'y1-mechanistic-analysis'}
lines = Path(sys.argv[1]).read_text().splitlines()
Path(sys.argv[2]).write_text('\n'.join(line for line in lines
    if line.split('==')[0].strip().lower().replace('_', '-') not in local)+'\n')
PY
    "$py" -m pip install -r "$install_file"
else
    "$py" -m pip install -r "$direct"
fi
"$py" -m pip install --no-deps -e "$Y1_ROOT"
"$py" - <<'PY'
import subprocess,sys
from econ_interp.shared.config import PARALLEL_DEPENDENCIES
subprocess.check_call([sys.executable,'-m','pip','install',*[f'{k}=={v}' for k,v in PARALLEL_DEPENDENCIES.items()]])
PY
"$py" -m pip check
if [[ -f release-manifest.json ]]; then
    "$py" scripts/release.py verify-bundle --root .
fi
"$py" - <<'PY'
from econ_interp.shared.guards import verify_sources
verify_sources('.')
PY
"$py" - <<'PY'
from econ_interp.shared.runtime import inspect_runtime
print(inspect_runtime('cuda:0', 'bfloat16'))
PY
if [[ ! -f "$lock" ]]; then
    "$py" scripts/lock_environment.py --action lock --platform linux-nvidia --requirements "$direct"
fi
# Also verifies existing lock pins; never rewrites an existing lock on resume.
Y1_PYTHON="$py" bash scripts/preflight_h100.sh pilot-inference --environment-only
printf 'Bootstrap complete. Interpreter: %s\nNext: bash scripts/preflight_h100.sh pilot-inference\n' "$py"

