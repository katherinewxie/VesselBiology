#!/bin/bash -l
#SBATCH --account=XHX_LAB
#SBATCH --partition=standard
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=30G
#SBATCH --output=runs/logs/%x-%A_%a.log
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source gtpase_skin_tumor/env.sh
set -u
if [[ "$1" == analysis ]]; then
    stages=(stats robustness states pathways)
    set -- "${stages[SLURM_ARRAY_TASK_ID]}"
fi
for stage in "$@"; do
    echo "Job $SLURM_JOB_ID $stage $(hostname) $(date -u)"
    python -u -B "gtpase_skin_tumor/$stage.py"
    echo "Completed $stage $(date -u)"
done
