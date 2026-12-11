#!/bin/sh
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
[ $# -gt 0 ] || { echo "usage: $0 <split> [split ...]" >&2; exit 2; }
{
for arm in offU on10U on30U on100U; do
  for sp in "$@"; do printf '%s %s\n' "$sp" "$arm"; done
done
} | xargs -P 4 -n 2 sh "$HERE/run_ref.sh"
echo "### ALL CELLS DONE exit=$? $(date +%H:%M:%S)" >> "$ROOT/results/ve_ref_run.log"
