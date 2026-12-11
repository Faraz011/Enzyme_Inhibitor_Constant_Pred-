#!/bin/sh
# One tuned cell: $1 = split, $2 = arm (offT | on30T | onLT).
#
#   offT   effect off,  6 candidates (GRID)
#   on30T  effect on,   6 candidates (GRID, lam_enz fixed at 30) -- the
#          budget-matched arm, so the off/on comparison is a fair one
#   onLT   effect on,  18 candidates (GRID x lam_enz in {10,30,100}), with
#          lam_enz chosen on validation loss rather than read off a test table
#
# These runners live in the repo rather than a temp directory because a
# scratchpad cleanup once killed six cells of a two-hour run at launch.
SPLIT="$1"; ARM="$2"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/Scripts/python.exe"
PARTS="$ROOT/results/parts_tuned"
RUNLOG="$ROOT/results/tuned_run.log"

OMP_NUM_THREADS=3
MKL_NUM_THREADS=3
OPENBLAS_NUM_THREADS=3
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS

case "$ARM" in
  offT)  EXTRA="" ;;
  on30T) EXTRA="--enz-effect --lam-enz 30" ;;
  onLT)  EXTRA="--enz-effect --tune-lam-enz 10 30 100" ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

mkdir -p "$PARTS"
cd "$ROOT" || exit 1
echo "### START $ARM $SPLIT $(date +%H:%M:%S)" >> "$RUNLOG"
"$PY" -E -P -u src/train_itc.py \
    --data data/processed/plbd_merged.parquet \
    --splits "$SPLIT" \
    --rungs A_direct B_direct_linkage E_physics_dCp \
    --seeds 0 1 2 --epochs 1500 $EXTRA \
    --out "$PARTS/${ARM}_${SPLIT}.json" \
    > "$PARTS/${ARM}_${SPLIT}.log" 2>&1
echo "### DONE  $ARM $SPLIT exit=$? $(date +%H:%M:%S)" >> "$RUNLOG"
