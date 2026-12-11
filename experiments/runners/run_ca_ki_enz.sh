#!/usr/bin/env bash
# Does component 3 close the cold-isozyme gap? Rung A only: it was the best
# rung in every CA column, so the comparison is against the strongest baseline
# rather than a flattering one.
#
# lam_enz is chosen on the VALIDATION isozyme (CA XII), never on CA IX. Each
# run records val_loss for exactly that purpose.
#
# split_cold_iso     CA IX contributes 0 training rows -> the offset must be
#                    exactly 0 and the enzyme effect can only help through the
#                    other isozymes' offsets sharpening the trunk.
# split_fewshot_iso  CA IX contributes 2,883 rows over a compound-grouped 40%
#                    of its ligands -> the offset is fitted, which is where
#                    the PLBD work found +0.35 R2.
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY=.venv/Scripts/python.exe
DATA=data/processed/ca_ki_splits.parquet

for split in split_cold_iso split_fewshot_iso; do
  tag=${split#split_}
  echo "=== $split : baseline, no enzyme effect"
  "$PY" -I src/train.py "$DATA" --split "$split" --models A \
      --epochs 10 --warmup 4 --seed 0 \
      --out "results/enz_${tag}_off.json" > "results/enz_${tag}_off.log" 2>&1
  for lam in 10 30 100; do
    echo "=== $split : enzyme effect, lam_enz=$lam"
    "$PY" -I src/train.py "$DATA" --split "$split" --models A \
        --epochs 10 --warmup 4 --seed 0 \
        --enz-effect --lam-enz "$lam" --warmup-enz 3 \
        --out "results/enz_${tag}_lam${lam}.json" \
        > "results/enz_${tag}_lam${lam}.log" 2>&1
  done
done
echo "all done"
