#!/bin/bash -l
#SBATCH --job-name=mou-A
#SBATCH --account=XHX_LAB
#SBATCH --partition=standard
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=10G
#SBATCH --output=runs/cache/yummer/logs/%x-%A_%a.log
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source scripts/env.sh
set -u
export PYTHONPATH="$PWD:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
echo "Job $SLURM_JOB_ID task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname), $(date -u)"
python -B -u -m "$@"
