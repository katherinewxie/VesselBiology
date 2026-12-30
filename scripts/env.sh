# Source from the project root. Use the cluster interpreter with the locked
# scientific dependencies for which no compatible module collection is present.
module load miniconda3/25.11.1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${TMPDIR:-/tmp}/arborst-mpl-${UID}"
export PYTHONPATH="$PWD/src:$PWD/.venv/lib/python3.13/site-packages"
