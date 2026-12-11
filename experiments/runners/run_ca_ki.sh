#!/usr/bin/env bash
# The carbonic-anhydrase-only Ki ladder: 48,484 rows, one family, the family
# where pKa_Zn / dHa_Zn are at least meaningful.
#
# Three splits, built by experiments/build_ca_ki.py, all pair-grouped with
# zero straddling pairs:
#   split_random    38,710 / 4,748 / 5,026
#   split_scaffold  40,229 / 3,869 / 4,386   (Murcko, cold-drug)
#   split_cold_iso  29,891 / 5,702 / 7,413   CA IX held out whole, CA XII
#                                            carved as validation. 5,478
#                                            unmapped CA rows dropped, not
#                                            parked in train, so a non-human
#                                            CA IX cannot leak.
#
# Settings match results/ladder_temperature.json and ladder_pH.json exactly so
# the columns are comparable: epochs 10, warmup 4, seed 0, 3 BLAS threads
# (section 5.8 -- the stopping epoch moves with thread count).
set -euo pipefail
cd "$(dirname "$0")/../.."
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
PY=.venv/Scripts/python.exe
DATA=data/processed/ca_ki_splits.parquet

for split in split_random split_cold_iso split_scaffold; do
  out="results/ladder_ca_${split#split_}.json"
  echo "=== $split -> $out"
  "$PY" -I src/train.py "$DATA" \
      --split "$split" --models A,B,C,D,E \
      --epochs 10 --warmup 4 --seed 0 \
      --out "$out" 2>&1 | tee "results/ladder_ca_${split#split_}.log"
done
echo "all done"
