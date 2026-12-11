#!/bin/sh
# The same ten LOEO cells, but with a third enzyme carved into validation.
# Together with drive_loeo.sh this measures both selection regimes at 30
# cells each: without a validation enzyme, and with one.
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
RUN="$ROOT/experiments/runners/run_loeo.sh"
for FAM in enzyme_holdout enzyme_fewshot; do
  for DONOR in "CA II" "CA XIII" "CA XII" "CA VII" "CA I"; do
    echo "$FAM|$DONOR"
  done
done | xargs -P 4 -I{} sh -c 'f=${1%%|*}; d=${1#*|}; exec "$2" "$f" "$d" cyclic' _ {} "$RUN"
echo "### ALL DONE $(date +%H:%M:%S)" >> "$ROOT/results/loeo_ve_run.log"
