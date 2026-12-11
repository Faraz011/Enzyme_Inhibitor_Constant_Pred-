#!/usr/bin/env bash
# CA IX N-curve on Ki: how many rows a new enzyme needs before the offset pays.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
mkdir -p results
.venv/Scripts/python.exe experiments/ca9_ki_curve.py \
  --epochs 10 --repeats 30 --seed 0 \
  2>&1 | tee results/ca9_ki_curve.log
