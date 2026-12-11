#!/bin/sh
# One leave-one-enzyme-out cell: $1 = family, $2 = donor,
# $3 = optional validation enzyme ("cyclic" rotates through the donors).
# Nine fits per cell (3 lam_enz x 3 rungs) at seed 0, GRID[0] and the
# current defaults -- the same configuration results/parts_ve_ref ran, so
# whatever penalty this picks already has a test score to check it against.
FAM="$1"; DONOR="$2"; VE="$3"
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY="$ROOT/.venv/Scripts/python.exe"
if [ -n "$VE" ]; then
  PARTS="$ROOT/results/parts_loeo_ve"
  RUNLOG="$ROOT/results/loeo_ve_run.log"
  VEARG="--val-enzyme $VE"
else
  PARTS="$ROOT/results/parts_loeo"
  RUNLOG="$ROOT/results/loeo_run.log"
  VEARG=""
fi
TAG=$(echo "$FAM.$DONOR" | tr ' ' '_')

OMP_NUM_THREADS=3
MKL_NUM_THREADS=3
OPENBLAS_NUM_THREADS=3
export OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS

mkdir -p "$PARTS"
cd "$ROOT" || exit 1
echo "### START $TAG $(date +%H:%M:%S)" >> "$RUNLOG"
"$PY" -E -P -u experiments/loeo_select.py \
    --data data/processed/plbd_merged.parquet \
    --family "$FAM" --donor "$DONOR" \
    --lams 10 30 100 \
    --rungs A_direct B_direct_linkage E_physics_dCp \
    --seed 0 --epochs 1500 $VEARG \
    --out "$PARTS/$TAG.json" \
    > "$PARTS/$TAG.log" 2>&1
echo "### DONE  $TAG exit=$? $(date +%H:%M:%S)" >> "$RUNLOG"
