#!/bin/sh
# The recommended enzyme-split run of section 5.7: $1 = split.
# GRID[0] fixed (--no-tune, because tuning the configuration makes every
# zero-shot rung worse), the carved split (selection in the right regime),
# and lam_enz chosen by carved leave-one-enzyme-out over five donors.
# 15 selection fits per rung plus 3 seeds of final fits: 54 per split.
SPLIT="$1"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/Scripts/python.exe"
PARTS="$ROOT/results/parts_enzyme_loeo"
RUNLOG="$ROOT/results/enzyme_loeo_run.log"

# THREE threads, not four, and this is not a performance choice. Every
# reference table in results/ was produced at three, and a fit's test score
# is not stable to this number: the same cell, seed and code at four threads
# scored 0.913 where three scored 0.482, with the stopping epoch moving from
# 450 to 680. Float reductions reorder, the validation curve is noisy enough
# that a different epoch wins, and the two models are then genuinely
# different. A run at another thread count is not comparable to the tables
# it is read against.
OMP_NUM_THREADS=3
MKL_NUM_THREADS=3
OPENBLAS_NUM_THREADS=3
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS

mkdir -p "$PARTS"
cd "$ROOT" || exit 1
echo "### START $SPLIT $(date +%H:%M:%S)" >> "$RUNLOG"
"$PY" -E -P -u src/train_itc.py \
    --data data/processed/plbd_merged.parquet \
    --splits "$SPLIT" \
    --rungs A_direct B_direct_linkage E_physics_dCp \
    --seeds 0 1 2 --epochs 1500 --no-tune \
    --enz-effect --select-lam-loeo 10 30 100 \
    --out "$PARTS/loeo_$SPLIT.json" \
    > "$PARTS/loeo_$SPLIT.log" 2>&1
echo "### DONE  $SPLIT exit=$? $(date +%H:%M:%S)" >> "$RUNLOG"
