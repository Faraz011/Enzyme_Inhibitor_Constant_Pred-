#!/usr/bin/env python
"""Is there an enzyme-level shift for component 3 to estimate at all?

The N-curve showed the offset buying ~0.003 log units even with 2,757 CA IX
rows. That could mean the shrinkage estimator is poor, or it could mean there
is no per-enzyme shift left once the trunk has the sequence descriptors. Those
have opposite implications, so measure the difference.

For each isozyme this reports the ORACLE constant shift -- the single b that
minimises RMSE on that isozyme's own held-out rows, computed from those rows'
labels. No estimator can do better than that, so the RMSE it buys is a hard
upper bound on component 3 for this dataset, independent of lambda, of how the
offset is pooled, and of how many rows the enzyme has.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables                      # noqa: E402
from ca9_ki_curve import TARGET, VAL_ISO, rmse, train_trunk   # noqa: E402


def main() -> int:
    df = pd.read_parquet(ROOT / "data/processed/ca_ki_splits.parquet")
    df, _ = T.collapse_propagated(df)
    df = df[df.isozyme.notna()].reset_index(drop=True)
    fs, iso = df.split_fewshot_iso, df.isozyme
    is_tgt = iso.eq(TARGET).to_numpy()

    tr = np.flatnonzero((~is_tgt) & fs.eq("train").to_numpy())
    va = np.flatnonzero((~is_tgt) & fs.eq("val").to_numpy())
    pool = np.flatnonzero(is_tgt & fs.eq("train").to_numpy())
    test = np.flatnonzero(is_tgt & fs.eq("test").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    m, val = train_trunk(b, tr, va, False, 10, 2e-3, 0)

    out, lines = {}, []
    w = lines.append
    w("Headroom for an enzyme-level constant shift (cold trunk, CA IX absent)")
    w("")
    w("  'oracle b' is fitted ON the evaluated rows' own labels, so it is")
    w("  unattainable in practice -- it bounds component 3 from above.")
    w("")

    # CA IX: the held-out enzyme. pool = its labelled rows, test = evaluated.
    mu_t, _ = T.predict(m, b, test)
    y_t = b.y[test]
    r_pool = b.y[pool] - T.predict(m, b, pool)[0]
    b_pool = float(r_pool.mean())
    b_star = float((y_t - mu_t).mean())
    w(f"  {TARGET} (never in training): {len(pool):,} labelled rows, "
      f"{len(test):,} evaluated")
    w(f"    mean residual on its labelled rows   {b_pool:+.4f}"
      f"   (what any estimator can see)")
    w(f"    oracle b on the evaluated rows       {b_star:+.4f}")
    w(f"    RMSE  b=0 {rmse(mu_t, y_t):.4f}"
      f"   b=pool mean {rmse(mu_t + b_pool, y_t):.4f}"
      f"   b=oracle {rmse(mu_t + b_star, y_t):.4f}")
    w(f"    best any constant shift can buy: "
      f"{rmse(mu_t, y_t) - rmse(mu_t + b_star, y_t):+.4f} log units")
    out[TARGET] = dict(n_labelled=len(pool), n_eval=len(test),
                       b_pool=b_pool, b_oracle=b_star,
                       rmse0=rmse(mu_t, y_t),
                       rmse_pool=rmse(mu_t + b_pool, y_t),
                       rmse_oracle=rmse(mu_t + b_star, y_t))

    # every other isozyme, on whatever rows the trunk did not train on
    heldout = np.concatenate([va, test])
    w("")
    w("  per isozyme, on rows the trunk did not train on:")
    w("")
    w("    isozyme        rows   oracle b   RMSE b=0   b=oracle     buys")
    w("    " + "-" * 60)
    rows = []
    for name, grp in df.iloc[heldout].groupby(iso.iloc[heldout]):
        idx = grp.index.to_numpy()
        mu, _ = T.predict(m, b, idx)
        y = b.y[idx]
        bs = float((y - mu).mean())
        r0, r1 = rmse(mu, y), rmse(mu + bs, y)
        rows.append((name, len(idx), bs, r0, r1))
    for name, n, bs, r0, r1 in sorted(rows, key=lambda x: -abs(x[2])):
        w(f"    {name:<12} {n:>6}   {bs:+8.4f}   {r0:8.4f}   {r1:8.4f}"
          f"   {r0 - r1:+7.4f}")
        out[name] = dict(n_eval=n, b_oracle=bs, rmse0=r0, rmse_oracle=r1)
    w("")
    w(f"  Only {TARGET} and {VAL_ISO} have meaningful held-out blocks here;")
    w("  the trunk trained on the other isozymes' remaining rows.")

    txt = "\n".join(lines) + "\n"
    (ROOT / "results/ca9_offset_headroom.log").write_text(txt, encoding="utf-8")
    (ROOT / "results/ca9_offset_headroom.json").write_text(
        json.dumps(out, indent=1), encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
