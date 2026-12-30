# Source from the repository root. Isolated environment for vascular/ on hosts without Slurm modules.
export VPY="$PWD/runs/cache/vascular/env/bin/python"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="$PWD/src:$PWD"
