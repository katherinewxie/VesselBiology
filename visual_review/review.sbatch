#!/bin/bash -l
#SBATCH --account=XHX_LAB
#SBATCH --partition=standard
#SBATCH --job-name=arbor-view
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=9G
#SBATCH --output=runs/logs/%x-%A_%a.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
set -u
export PATH="$HOME/.local/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PYTHONPATH"
echo "Job $SLURM_JOB_ID task $(printenv SLURM_ARRAY_TASK_ID || echo none) on $(hostname), $(date -u)"
echo "Python $(command -v python) $(python -V) | $*"
python -B -u "$@"

