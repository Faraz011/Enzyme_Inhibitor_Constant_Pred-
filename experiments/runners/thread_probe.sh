#!/bin/sh
# The two fits behind section 5.8's headline, saved rather than typed.
# One donor cell, one penalty, one rung, one seed -- run at 3 BLAS threads
# and at 4. Everything else is identical, including the torch seed, which
# train_one sets on entry.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/Scripts/python.exe"
OUT="$ROOT/results/thread_probe.log"
cd "$ROOT" || exit 1
: > "$OUT"
for T in 3 4; do
  echo "=== OMP/MKL/OPENBLAS_NUM_THREADS=$T ===" >> "$OUT"
  OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T OPENBLAS_NUM_THREADS=$T \
  "$PY" -E -P -u experiments/loeo_select.py \
      --data data/processed/plbd_merged.parquet \
      --family enzyme_holdout --donor "CA VII" \
      --lams 10 --rungs A_direct --val-enzyme cyclic \
      --seed 0 --epochs 1500 \
      --out "$ROOT/results/thread_probe_t$T.json" 2>&1 \
    | grep -E "donor|lam " >> "$OUT"
done
echo "=== recorded in the section 5.7 carved arm (3 threads) ===" >> "$OUT"
"$PY" -E -P -c "
import json
d = json.load(open('results/parts_loeo_ve/enzyme_holdout.CA_VII.json'))
for r in d['runs']:
    if r['rung'] == 'A_direct' and r['lam'] == 10.0:
        print(f\"  rmse {r['rmse']:.3f} / const {r['rmse_const']:.3f} \"
              f\"= {r['rmse'] / r['rmse_const']:.4f}  epoch {r['best_epoch']}\")
" >> "$OUT"
cat "$OUT"
