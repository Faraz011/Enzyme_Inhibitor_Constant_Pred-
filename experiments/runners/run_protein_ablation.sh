#!/usr/bin/env bash
# Is the 423-dim handcrafted protein descriptor worth anything on pan-enzyme Ki?
set -u
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
mkdir -p results
.venv/Scripts/python.exe experiments/protein_ablation.py \
  --rows 120000 --epochs 20 --seed 0 \
  2>&1 | tee results/protein_ablation.log
