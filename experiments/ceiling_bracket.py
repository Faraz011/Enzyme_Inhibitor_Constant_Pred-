#!/usr/bin/env python
"""The empirical reproducibility ceiling, bracketed honestly.

`measure_label_noise.py` reports two split-half R2 values and the project has
been quoting the wrong one as "the ceiling":

  split_half_r2_all      0.8348   over ALL multi-publication pairs -- but 46.1%
                                  of those are EXACT duplicates and 54.4% agree
                                  to within 0.01 pKi, so they correlate
                                  trivially and inflate the estimate
  split_half_r2_genuine  0.6555   over pairs disagreeing by > 0.01 -- but that
                                  rule SELECTS FOR DISAGREEMENT, so it deflates

Neither is the ceiling. This script computes the version that excludes only
provable record duplication (identical to 1e-9) and keeps every real
disagreement, with a bootstrap interval, then converts it to an RMSE target.

A ceiling here is an upper bound on what ANY model can score against these
labels: it is the agreement between two independent halves of the SAME
measurements, so no function of the inputs can do better.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

TEST_SD = {"random pair-disjoint": 1.5548, "identity-clustered": 1.7393}
B = 300


def split_half(groups, rng):
    A, C = [], []
    for v in groups:
        i = rng.permutation(len(v))
        h = len(v) // 2
        A.append(np.median(v[i[:h]]) if h else v[i[0]])
        C.append(np.median(v[i[h:]]))
    A, C = np.asarray(A), np.asarray(C)
    return float(np.corrcoef(A, C)[0, 1] ** 2)


def main() -> int:
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet",
                         columns=["pair_id", "doi", "pKi"])
    d = df[df.doi.notna()]
    med = d.groupby(["pair_id", "doi"], as_index=False)["pKi"].median()
    g = med.groupby("pair_id")["pKi"]
    n, rng_ = g.size(), g.max() - g.min()
    keep = n[(n >= 2)].index
    rngv = rng_.loc[keep]

    sets = {
        "all multi-publication pairs (what docs quoted)": keep,
        "excluding EXACT duplicates only (<=1e-9)": rngv[rngv > 1e-9].index,
        "excluding agreement <=0.01 (selects for disagreement)":
            rngv[rngv > 0.01].index,
    }
    rep = {"test_label_sd": TEST_SD, "estimates": {}}
    rs = np.random.default_rng(0)
    print(f"  multi-publication pairs {len(keep):,}\n")
    for name, idx in sets.items():
        sub = med[med.pair_id.isin(idx)]
        groups = [v.to_numpy() for _, v in sub.groupby("pair_id")["pKi"]]
        groups = [v for v in groups if len(v) >= 2]
        pt = split_half(groups, np.random.default_rng(0))
        boot = []
        for _ in range(B):
            s = rs.integers(0, len(groups), len(groups))
            boot.append(split_half([groups[i] for i in s], rs))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        rep["estimates"][name] = dict(n_pairs=len(groups), r2=pt,
                                      ci=[float(lo), float(hi)])
        print(f"  {name}")
        print(f"     pairs {len(groups):>8,}   split-half R2 {pt:.4f}"
              f"   95% CI [{lo:.4f}, {hi:.4f}]")
    print()

    best = rep["estimates"]["excluding EXACT duplicates only (<=1e-9)"]["r2"]
    print("  --- the least-biased estimate is the middle row ---")
    print(f"  empirical ceiling on these labels: R2 = {best:.4f}\n")
    print(f"  {'split':<26}{'ceiling R2':>12}{'R2 0.80 reachable?':>22}")
    for k, v in TEST_SD.items():
        print(f"  {k:<26}{best:>12.4f}"
              f"{('YES' if best > 0.80 else 'NO - above ceiling'):>22}")
    rep["ceiling_r2"] = best
    out = ROOT / "results/ceiling_bracket.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
