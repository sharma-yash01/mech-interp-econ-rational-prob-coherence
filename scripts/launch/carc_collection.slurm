#!/bin/bash -l
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
#SBATCH --signal=B:USR1@120
#SBATCH --output=slurm-%j.out
# Supply account, GPU type, CPUs, RAM and wall time with sbatch.
set -euo pipefail
if [[ ${1:-} == --help ]]; then
    cat <<'USAGE'
Usage: sbatch [resources] scripts/launch/carc_collection.slurm [--phase PHASE ... | --all] [--capture MODE]
Default: pilot-inference, every configured model, independent then joint.
PHASE: pilot-inference | profile-inference | train-validation-inference
Bootstraps once; checks ALL requested phases before collection. Missing inputs block.
Stage the standalone release with local validation evidence and stimuli first.
Y1_ROOT defaults to the submission directory (submit from the package root).
Y1_CARC_MODULES defaults to "gcc/13.3.0 python/3.11.9"; empty uses loaded modules.
Y1_VENV, Y1_BOOTSTRAP_PYTHON, Y1_SWEEP_CONFIG, Y1_CAPTURE and HF_HOME may be exported.
Logs: slurm-JOBID.out. Resubmit unchanged inputs to resume atomic records.
USAGE
    exit 0
fi
: "${SLURM_JOB_ID:?Submit with sbatch; do not run collection on a login node}"
export Y1_ROOT=${Y1_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the package root or set Y1_ROOT}}
cd "$Y1_ROOT"
[[ -f scripts/run_carc_collection.py ]] || { echo 'Y1_ROOT must be the experiment package.' >&2; exit 2; }
read -r -a carc_modules <<< "${Y1_CARC_MODULES-gcc/13.3.0 python/3.11.9}"
if (( ${#carc_modules[@]} )); then
    module load "${carc_modules[@]}"
fi
export Y1_BOOTSTRAP_PYTHON=${Y1_BOOTSTRAP_PYTHON:-python3.11}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# exec keeps the supervisor at the Slurm batch PID for B:USR1 delivery.
exec "$Y1_BOOTSTRAP_PYTHON" -u scripts/run_carc_collection.py "$@"
