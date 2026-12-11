#!/usr/bin/env python
"""Is our R2 ceiling a fact of nature, or a curation choice?

R2 = 1 - (sigma_noise / sigma_label)^2, so the ceiling is set entirely by how
noisy the TEST labels are. §12 measured our cross-publication replicate sd at
0.52-0.63, which caps R2 near 0.84-0.89 at our label spreads. The published
claim that matters is that same-lab measurements are far tighter than
cross-publication ones (pIC50 sd ~0.20 vs ~0.68). If that holds in OUR data,
curating to within-assay labels raises the ceiling a long way and an R2 target
of 0.80 stops being heroic.

`measure_label_noise.py` cannot answer this: it collapses each
(pair, publication) group to its MEDIAN before measuring, so within-publication
spread is averaged away by construction. This script measures the strata it
discards.

Two guards carried over from that script:
  - a group whose values are identical to 1e-9 is one measurement recorded
    twice, not two measurements, so it is excluded from the noise estimate
  - the sd is the within-group sample sd (ddof=1), which already IS the
    per-measurement sigma for a group of two (|d|/sqrt(2)); no sqrt(2)
    correction applies on top of it
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

TOL = 1e-9
TEST_SD = {"random pair-disjoint": 1.5548, "identity-clustered": 1.7393}


def pooled(sds: pd.Series) -> float:
    x = sds.to_numpy(float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def stratum(df, keys, label, rep):
    """Pooled within-group sd for groups defined by `keys`."""
    g = df.groupby(keys)["pKi"]
    n, rng, sd = g.size(), g.max() - g.min(), g.std(ddof=1)
    multi = n >= 2
    real = multi & (rng > TOL)
    s = pooled(sd[real])
    rep[label] = dict(groups_ge2=int(multi.sum()),
                      identical_excluded=int((multi & (rng <= TOL)).sum()),
                      groups_used=int(real.sum()),
                      rows_in_used=int(n[real].sum()), sigma=s,
                      median_sd=float(np.nanmedian(sd[real])) if real.any() else None,
                      frac_gt_1p0=float((rng[real] > 1.0).mean()) if real.any() else None)
    r = rep[label]
    print(f"  {label:<40}")
    print(f"     groups with >=2 rows        {r['groups_ge2']:>9,}")
    print(f"     identical to 1e-9 (dropped) {r['identical_excluded']:>9,}"
          f"   <- one measurement, recorded twice")
    print(f"     groups used                 {r['groups_used']:>9,}"
          f"  ({r['rows_in_used']:,} rows)")
    print(f"     pooled sigma                {s:>9.4f} pKi")
    if r["frac_gt_1p0"] is not None:
        print(f"     groups disagreeing > 1 log  {100*r['frac_gt_1p0']:>8.1f}%")
    print()
    return s


def main() -> int:
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet",
                         columns=["pair_id", "doi", "source", "pKi"])
    print(f"  rows {len(df):,}   distinct pairs {df.pair_id.nunique():,}\n")
    rep: dict = {"test_label_sd": TEST_SD}

    # within one publication: the tightest stratum we can observe
    d = df[df.doi.notna()]
    s_pub = stratum(d, ["pair_id", "doi"],
                    "WITHIN one publication", rep)
    s_src = stratum(df[df.source.notna()], ["pair_id", "source"],
                    "WITHIN one curation source", rep)

    # across publications: the number §12 reported, recomputed the same way
    med = d.groupby(["pair_id", "doi"], as_index=False)["pKi"].median()
    s_x = stratum(med, ["pair_id"], "ACROSS publications", rep)

    print("  --- implied R2 ceiling, 1 - (sigma/sigma_label)^2 ---")
    print(f"  {'stratum':<34}{'sigma':>8}" +
          "".join(f"{k:>24}" for k in TEST_SD))
    rep["ceilings"] = {}
    for name, s in (("within one publication", s_pub),
                    ("within one curation source", s_src),
                    ("across publications", s_x)):
        if not np.isfinite(s):
            continue
        row = {k: 1 - (s / v) ** 2 for k, v in TEST_SD.items()}
        rep["ceilings"][name] = row
        print(f"  {name:<34}{s:>8.4f}" +
              "".join(f"{row[k]:>+24.4f}" for k in TEST_SD))

    print("\n  --- RMSE needed for R2 0.80, and whether each ceiling allows it ---")
    for k, v in TEST_SD.items():
        need = v * np.sqrt(0.2)
        ok = [n for n, c in rep["ceilings"].items() if c[k] > 0.80]
        print(f"  {k:<24} needs RMSE {need:.4f}"
              f"   allowed by: {', '.join(ok) if ok else 'NO stratum'}")

    out = ROOT / "results/noise_by_stratum.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
