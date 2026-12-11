#!/bin/sh
# Drive the three tuned arms over the splits named as arguments, four cells at
# a time. Heaviest arm first so the long poles start in the first wave.
#   sh experiments/runners/drive_tuned.sh enzyme_holdout_ve enzyme_fewshot_ve
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
[ $# -gt 0 ] || { echo "usage: $0 <split> [split ...]" >&2; exit 2; }
{
for arm in onLT offT on30T; do
  for sp in "$@"; do printf '%s %s\n' "$sp" "$arm"; done
done
} | xargs -P 4 -n 2 sh "$HERE/run_tune.sh"
echo "### ALL CELLS DONE exit=$? $(date +%H:%M:%S)" >> "$ROOT/results/tuned_run.log"
