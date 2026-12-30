#!/bin/bash
# The replication cohort, after `freeze write discovery`. Unchanged code, run once.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH="$PWD:$PWD/src" OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY="runs/cache/vascular/env/bin/python -W ignore"; L=runs/cache/vessel_biology/logs
set -e
$PY -m vessel_biology.freeze check discovery
$PY -m vessel_biology.measure 8 all
$PY -m vessel_biology.analyze ssc > $L/analyze_ssc.log 2>&1
$PY -m vessel_biology.controls ssc 6 > $L/controls_ssc.log 2>&1
$PY -m vessel_biology.programs ssc 6 > $L/programs_ssc.log 2>&1
