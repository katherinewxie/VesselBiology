#!/bin/bash
# File handling of the fresh cohort up to the audit pictures. Restartable. Computes no result.   vessel_ensembles/fresh.sh <gpu>
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD:$PWD/src" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:-0}"
PY=runs/cache/vascular/env/bin/python
set -e
$PY -m vessel_ensembles.fresh download
$PY -m vessel_ensembles.fresh unpack
$PY -m vessel_ensembles.fresh prepare
/srv/disk01/xhx/envs/frid/bin/python -m vessel_ensembles.fresh maps
CUDA_VISIBLE_DEVICES= $PY -m vessel_ensembles.fresh measure
$PY -m vessel_ensembles.audit
