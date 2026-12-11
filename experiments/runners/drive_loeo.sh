#!/bin/sh
# All ten LOEO cells, four at a time: 2 families x 5 donors x 9 fits = 90.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RUN="$ROOT/experiments/runners/run_loeo.sh"
for FAM in enzyme_holdout enzyme_fewshot; do
  for DONOR in "CA II" "CA XIII" "CA XII" "CA VII" "CA I"; do
    echo "$FAM|$DONOR"
  done
done | xargs -P 4 -I{} sh -c 'f=${1%%|*}; d=${1#*|}; exec "$2" "$f" "$d"' _ {} "$RUN"
echo "### ALL DONE $(date +%H:%M:%S)" >> "$ROOT/results/loeo_run.log"
