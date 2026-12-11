#!/bin/sh
# One untuned reference cell: $1 = split, $2 = arm.
#   offU                 effect off, GRID[0]
#   on10U/on30U/on100U   effect on,  GRID[0], lam_enz fixed
#
# GRID[0] plus the current defaults (warmup 300, trunk-only selection)
# reproduces section 5.4's `w300 zero` arm shape exactly, so these cells are
# the reference the tuned arms are read against: they give both the untuned
# baseline and the test-preferred lam_enz on a split the lam sweep never ran.
SPLIT="$1"; ARM="$2"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/Scripts/python.exe"
PARTS="$ROOT/results/parts_ve_ref"
RUNLOG="$ROOT/results/ve_ref_run.log"

OMP_NUM_THREADS=3
MKL_NUM_THREADS=3
OPENBLAS_NUM_THREADS=3
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS

case "$ARM" in
  offU)   EXTRA="" ;;
  on10U)  EXTRA="--enz-effect --lam-enz 10" ;;
  on30U)  EXTRA="--enz-effect --lam-enz 30" ;;
  on100U) EXTRA="--enz-effect --lam-enz 100" ;;
  *) echo "bad arm $ARM" >&2; exit 2 ;;
esac

mkdir -p "$PARTS"
cd "$ROOT" || exit 1
echo "### START $ARM $SPLIT $(date +%H:%M:%S)" >> "$RUNLOG"
"$PY" -E -P -u src/train_itc.py \
    --data data/processed/plbd_merged.parquet \
    --splits "$SPLIT" \
    --rungs A_direct B_direct_linkage E_physics_dCp \
    --seeds 0 1 2 --epochs 1500 --no-tune $EXTRA \
    --out "$PARTS/${ARM}_${SPLIT}.json" \
    > "$PARTS/${ARM}_${SPLIT}.log" 2>&1
echo "### DONE  $ARM $SPLIT exit=$? $(date +%H:%M:%S)" >> "$RUNLOG"
