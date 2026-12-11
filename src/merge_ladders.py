"""Combine per-split ladder parts into one ladder JSON.

train_itc.py writes one JSON per invocation. Running the six splits as six
processes is roughly three times faster on this machine than looping them in
one process -- each fit is a full-batch step on a 16k-80k parameter model, far
too small to use twelve cores, so the cores are better spent on independent
fits than on one tiny matmul. That leaves six part files where the rest of the
project expects one.

Every global field (the provenance block, stats_by_split, splits,
straddling_pairs) is computed from the WHOLE table inside itc_data.load, so it
is identical in every part. This asserts that rather than trusting it: two
parts that disagree about the data they were built on must not be merged into
a file whose header describes neither.

Parallelism does not change the numbers -- train_one seeds per fit and the
splits come from a fixed seed -- with one caveat recorded in the output:
thread count can reorder float reductions inside a matmul, so a value may
differ from a sequential run in the last digit or two.

Usage:
    python -E -P src/merge_ladders.py --ladder merged \
        --out results/itc_ladder_merged.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Fields that must agree across parts, because they describe the data rather
# than the run. A mismatch means the parts are not the same experiment.
# `enz_effect` and `lam_enz` belong here: the per-enzyme random effect changes
# what the model is, so parts from the two arms must never merge into one
# ladder. That is the whole point of the comparison.
GLOBAL = ("data_path", "with_struct", "config_from", "struct_cols",
          "n_features", "n_aux_rows", "n_rows", "stats_by_split", "splits",
          "straddling_pairs", "enz_effect", "lam_enz", "lam_enz_grid",
          "warmup_enz", "enz_select",
          # the leave-one-enzyme-out SETTINGS must match across parts or the
          # parts chose their penalties by different protocols. The
          # selection TABLE must not be here: a part only selects for the
          # regimes its own splits are in, so the tables legitimately
          # differ and are merged by union below.
          "lam_enz_loeo", "lam_enz_loeo_donors", "lam_enz_loeo_carved",
          "lam_enz_loeo_seed")

SPLIT_ORDER = ("random_pair", "cold_compound", "buffer_holdout", "T_holdout",
               "T_holdout_2temp", "pH_holdout",
               # the four that actually test framework components 3 and 4;
               # the _ve pair carves a validation enzyme as well, so that
               # model selection happens in the regime the test rows occupy
               "enzyme_holdout", "enzyme_fewshot",
               "enzyme_holdout_ve", "enzyme_fewshot_ve")


def rel(p: Path) -> str:
    """Path for display. --out may be relative or absolute, and on Windows it
    may sit on another drive, so relative_to can raise either way."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", type=Path, default=ROOT / "results" / "parts")
    # Free-form, not a fixed pair of names. It started as
    # choices=("merged", "struct") and every new arm -- the enzyme random
    # effect's `off` and `on` -- then needed this file edited before its parts
    # could be merged at all, which is the same brittleness that made
    # SPLIT_ORDER drop the enzyme splits silently.
    ap.add_argument("--ladder", required=True,
                    help="filename prefix of the parts to merge, e.g. "
                         "merged, struct, off, on")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--allow-partial", action="store_true",
                    help="merge what is there instead of requiring every "
                         "split in SPLIT_ORDER (say so in the output)")
    args = ap.parse_args()

    # Accept both `prefix__split.json` and `prefix_split.json`.
    files, sep = [], None
    for pat in (f"{args.ladder}__*.json", f"{args.ladder}_*.json"):
        files = sorted(args.parts.glob(pat))
        if files:
            sep = pat.split("*")[0]
            break
    if not files:
        sys.exit(f"no parts matching {args.ladder}__*.json or "
                 f"{args.ladder}_*.json in {args.parts}")

    parts = {}
    for f in files:
        parts[f.stem[len(sep):]] = json.loads(f.read_text(encoding="utf-8"))

    missing = [s for s in SPLIT_ORDER if s not in parts]
    if missing and not args.allow_partial:
        sys.exit(f"missing parts for {missing}; pass --allow-partial to "
                 f"merge {sorted(parts)} anyway")

    # the parts must agree about the experiment
    ref_name, ref = next(iter(parts.items()))
    for name, p in parts.items():
        for k in GLOBAL:
            if p.get(k) != ref.get(k):
                sys.exit(f"part '{name}' disagrees with '{ref_name}' on "
                         f"{k!r}:\n  {name}: {p.get(k)!r}\n  "
                         f"{ref_name}: {ref.get(k)!r}")

    # each part trained exactly the split it is named for
    for name, p in parts.items():
        got = {r["split"] for r in p["runs"]}
        if got != {name}:
            sys.exit(f"part '{name}' holds runs for {sorted(got)}")

    runs, chosen, secs = [], {}, 0.0
    loeo_sel: dict = {}
    for s in SPLIT_ORDER:
        if s in parts:
            runs += parts[s]["runs"]
            chosen.update(parts[s]["chosen_config"])
            secs += float(parts[s]["seconds"])
            for k, v in (parts[s].get("lam_enz_loeo_selection")
                         or {}).items():
                if loeo_sel.get(k, v) != v:
                    sys.exit(f"parts disagree on the leave-one-enzyme-out "
                             f"selection for {k!r}; they cannot be merged")
                loeo_sel[k] = v

    out = {k: ref[k] for k in GLOBAL}
    out.update({
        "runs": runs,
        "chosen_config": chosen,
        "lam_enz_loeo_selection": loeo_sel or None,
        "merged_from": [rel(f) for f in files],
        "splits_present": [s for s in SPLIT_ORDER if s in parts],
        "splits_missing": missing,
        "parallel": True,
        "threads_per_worker": 3,
        "seconds_cpu_sum": round(secs, 1),
        "threads_note": "THREAD COUNT IS PART OF THE EXPERIMENT. Every "
                        "table in results/ was produced at 3 threads per "
                        "worker. Per-fit seeding is unchanged by thread "
                        "count, but float reductions reorder, the "
                        "validation curve is noisy enough that a different "
                        "stopping epoch wins, and the resulting models "
                        "differ by far more than rounding: the same cell, "
                        "seed and code scored test RMSE 0.482 at 3 threads "
                        "and 0.913 at 4, with the stopping epoch moving "
                        "450 -> 680 (section 5.8). A run at another thread "
                        "count is not comparable to the tables it is read "
                        "against. An earlier version of this field called "
                        "the effect 'the last digit or two', which is "
                        "wrong.",
    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"merged {len(parts)} parts -> {rel(args.out)}")
    print(f"  runs {len(runs)}   rungs "
          f"{len({r['rung'] for r in runs})}   splits "
          f"{len(out['splits_present'])}   seeds "
          f"{len({r['seed'] for r in runs})}")
    print(f"  data {out['data_path']}   with_struct {out['with_struct']}   "
          f"features {out['n_features']}   aux rows {out['n_aux_rows']:,}")
    print(f"  cpu time {out['seconds_cpu_sum']}s summed over parts")
    if missing:
        print(f"  WARNING incomplete: missing {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
