#!/usr/bin/env bash
# The two ladder columns stage2-ki-bindingdb-plan.md calls the central and
# secondary claims, and which results/ has never held: temperature holdout
# (train 20-30 C, test outside) and pH holdout (train 6.5-7.5, test outside).
#
# --warmup 4 is not optional. Without it model D (Tobit) diverged on the
# random split: RMSE 1.624, coverage_90 = 1.000, ECE 0.379. results/
# ladder_random_warmup.json shows the same cell at 1.083 once the sigma head
# gets a warm-up. ladder_random.json predates the flag.
#
# Threads pinned to 3: section 5.8 measured that the stopping epoch, and so
# the model, moves with BLAS thread count. Every table in results/ was made
# at 3.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY=.venv/Scripts/python.exe
DATA=data/processed/ki_splits.parquet

for split in split_temperature split_pH; do
  out="results/ladder_${split#split_}.json"
  echo "=== $split -> $out"
  "$PY" -I src/train.py "$DATA" \
      --split "$split" --models A,B,C,D,E \
      --epochs 10 --warmup 4 --seed 0 \
      --out "$out" 2>&1 | tee "results/ladder_${split#split_}.log"
done
echo "done"
