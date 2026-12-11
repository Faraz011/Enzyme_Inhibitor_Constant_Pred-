"""Condition-coverage analysis on the cached Ki table.

The decision gate in stage2 §3 divides `pairs_ge2_distinct_T` by *all* unique
pairs. With ~5% temperature coverage that ratio is guaranteed to land under 5%
and send the project to Branch C, which is the right call for a model trained
on everything. But it answers the wrong question for the thermodynamic layer,
which only ever sees records that have a temperature.

The question that decides whether the layer is buildable at all is:

    among pairs that have ANY temperature, how many have two or more?

and then: is that subset big enough to train on? This script reports both
denominators, plus the same for pH, plus the replicate structure, straight from
the parquet `audit.py` cached - no need to re-read the 567 MB archive.

Usage:
    python -I experiments/analyse_conditions.py data/processed/ki_raw.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def pct(a, b):
    return f"{100.0 * a / b:.2f}%" if b else "n/a"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?",
                    default=ROOT / "data" / "processed" / "ki_raw.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "condition_coverage.json")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/audit.py first.",
              file=sys.stderr)
        return 2

    ki = pd.read_parquet(args.path)
    ki = ki[ki["Ki_nM"].notna() & (ki["Ki_nM"] > 0)].copy()
    ki["pKi"] = 9.0 - np.log10(ki["Ki_nM"])
    ki["pair"] = ki.groupby(["smiles", "sequence"], dropna=False).ngroup()

    n_rows, n_pairs = len(ki), ki["pair"].nunique()
    r: dict = {"rows": int(n_rows), "pairs": int(n_pairs)}

    print("=" * 72)
    print("CONDITION COVERAGE")
    print("=" * 72)
    print(f"  Ki rows {n_rows:,}   unique pairs {n_pairs:,}")

    for name, col in [("temperature", "T_C"), ("pH", "pH")]:
        has = ki[col].notna()
        sub = ki[has]
        pairs_any = sub["pair"].nunique()
        g = sub.groupby("pair")[col].nunique()
        ge2 = int((g >= 2).sum())
        ge3 = int((g >= 3).sum())
        # records living in those multi-condition pairs
        multi_pairs = set(g[g >= 2].index)
        rows_in_multi = int(sub["pair"].isin(multi_pairs).sum())

        print(f"\n  --- {name} ---")
        print(f"    rows with {name:11s} {int(has.sum()):>9,}  "
              f"({pct(has.sum(), n_rows)} of all rows)")
        print(f"    pairs with any       {pairs_any:>9,}  "
              f"({pct(pairs_any, n_pairs)} of all pairs)")
        print(f"    pairs with >=2 distinct {ge2:>6,}  "
              f"({pct(ge2, n_pairs)} of ALL pairs, "
              f"{pct(ge2, pairs_any)} of {name}-bearing pairs)")
        print(f"    pairs with >=3 distinct {ge3:>6,}  "
              f"({pct(ge3, pairs_any)} of {name}-bearing pairs)")
        print(f"    rows inside >=2 pairs  {rows_in_multi:>7,}")
        if has.sum():
            d = sub[col].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99])
            print(f"    distribution: min {d['min']:.2f}  p1 {d['1%']:.2f}  "
                  f"median {d['50%']:.2f}  p99 {d['99%']:.2f}  max {d['max']:.2f}")
            print(f"    distinct values: {sub[col].nunique()}  "
                  f"most common: "
                  f"{sub[col].value_counts().head(5).to_dict()}")

        r[name] = {
            "rows_with": int(has.sum()),
            "frac_rows": float(has.mean()),
            "pairs_with_any": int(pairs_any),
            "pairs_ge2_distinct": ge2,
            "pairs_ge3_distinct": ge3,
            "frac_of_all_pairs_ge2": float(ge2 / n_pairs) if n_pairs else 0.0,
            "frac_of_bearing_pairs_ge2": float(ge2 / pairs_any) if pairs_any else 0.0,
            "rows_in_multi_condition_pairs": rows_in_multi,
            "distinct_values": int(sub[col].nunique()) if has.sum() else 0,
        }

    # --- the trainable subset ---------------------------------------------
    hasT = ki["T_C"].notna()
    subT = ki[hasT]
    gT = subT.groupby("pair")["T_C"].nunique()
    multiT_pairs = set(gT[gT >= 2].index)
    train_rows = subT[subT["pair"].isin(multiT_pairs)]

    print("\n" + "=" * 72)
    print("TRAINABLE SUBSET FOR THE THERMODYNAMIC LAYER")
    print("=" * 72)
    print(f"  multi-T pairs                {len(multiT_pairs):>9,}")
    print(f"  records in them              {len(train_rows):>9,}")
    if len(train_rows):
        print(f"  unique sequences in them     "
              f"{train_rows['sequence'].nunique():>9,}")
        print(f"  unique ligands in them       "
              f"{train_rows['smiles'].nunique():>9,}")
        print(f"  temperature span             "
              f"{train_rows['T_C'].min():.1f} to {train_rows['T_C'].max():.1f} C")
        print(f"  records per multi-T pair     "
              f"{len(train_rows) / len(multiT_pairs):.2f}")
    r["trainable_subset"] = {
        "multiT_pairs": len(multiT_pairs),
        "records": int(len(train_rows)),
        "unique_sequences": int(train_rows["sequence"].nunique()) if len(train_rows) else 0,
        "unique_ligands": int(train_rows["smiles"].nunique()) if len(train_rows) else 0,
    }

    # --- replicate structure (what L_multi actually eats) -----------------
    print("\n" + "=" * 72)
    print("REPLICATE STRUCTURE")
    print("=" * 72)
    sizes = ki.groupby("pair").size()
    for k in (2, 3, 5, 10):
        n = int((sizes >= k).sum())
        print(f"  pairs with >={k:<3} records      {n:>9,}  ({pct(n, n_pairs)})")
    print(f"  max records for one pair     {int(sizes.max()):>9,}")
    r["replicates"] = {f"pairs_ge{k}_records": int((sizes >= k).sum())
                       for k in (2, 3, 5, 10)}
    r["replicates"]["max_records_per_pair"] = int(sizes.max())

    # distinct publications per pair - the honest replicate count
    if "doi" in ki:
        pubs = ki.groupby("pair")["doi"].nunique()
        for k in (2, 3):
            n = int((pubs >= k).sum())
            print(f"  pairs from >={k} publications  {n:>9,}  ({pct(n, n_pairs)})")
        r["replicates"]["pairs_ge2_publications"] = int((pubs >= 2).sum())

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
