#!/bin/bash
# Maps on the given GPUs, then measurements and the discovery cohort. Safe to restart. The replication cohort is never opened here.
# usage: vessel_biology/run.sh 0 1 3 4 5
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD:$PWD/src" CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
L=runs/cache/vessel_biology/logs; mkdir -p $L
TORCH=${TORCH:-/srv/disk01/xhx/envs/frid/bin/python}; PY=runs/cache/vascular/env/bin/python
$PY -m vessel_biology.freeze check amendment2 || exit 1
i=0; pids=()
for g in "$@"; do CUDA_VISIBLE_DEVICES=$g $TORCH -m vessel_biology.maps $i $# > $L/maps_$i.log 2>&1 & pids+=($!); i=$((i+1)); done
for p in "${pids[@]}"; do wait $p || { echo "maps failed"; exit 1; }; done
[ -f outputs/vessel_biology/frozen_maps.json ] || $PY -m vessel_biology.freeze write maps || exit 1
$PY -m vessel_biology.measure 8 && $PY -m vessel_biology.analyze atlas > $L/analyze.log 2>&1 && $PY -m vessel_biology.screens atlas > $L/screens.log 2>&1 && $PY -m vessel_biology.controls atlas > $L/controls.log 2>&1
