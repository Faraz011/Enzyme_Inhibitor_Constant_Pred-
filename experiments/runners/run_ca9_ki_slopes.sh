#!/usr/bin/env bash
# Per-enzyme SLOPE on Ki: the one shape section 10's bound does not rule out.
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
mkdir -p results
.venv/Scripts/python.exe experiments/ca9_ki_slopes.py \
  --epochs 10 --repeats 30 --big-repeats 8 --seed 0 \
  2>&1 | tee results/ca9_ki_slopes.log
