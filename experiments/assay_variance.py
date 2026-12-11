"""Decompose TSA-vs-ITC disagreement into replicate noise and systematic bias.

The project carries sigma_ITC = 0.162 and sigma_TSA = 0.567, and sets the TSA
loss weight to (0.162/0.567)^2 = 0.082 from them. Those two numbers were not
measured directly: they were deconvolved from the 0.591 spread of paired
TSA-minus-ITC differences, under the assumption that the whole spread is the
two assays' independent noise.

Direct within-cell replicates say otherwise -- 0.277 for ITC and 0.321 for TSA
-- so the assumption is worth testing. If replicate noise accounts for the
paired spread, the deconvolution was merely imprecise. If it does not, the
leftover is systematic, compound-dependent disagreement, which a uniform
weight cannot fix and a uniform offset cannot either.

    var(TSA - ITC)  =  sigma_TSA^2/n_TSA + sigma_ITC^2/n_ITC  +  var(bias)

Everything is estimated on cells matched for compound, protein batch, buffer,
temperature and pH, so no condition difference is being charged to the assay.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL = ["cmpd_id", "pbatch_id", "buffer_id", "T_C", "pH"]


def pooled_within_sd(df: pd.DataFrame, col: str = "pKd_obs") -> tuple[float, int]:
    num = den = 0.0
    cells = 0
    for _, g in df.groupby(CELL, dropna=True):
        v = g[col].dropna().to_numpy(float)
        if len(v) < 2:
            continue
        num += (len(v) - 1) * v.var(ddof=1)
        den += len(v) - 1
        cells += 1
    return (float(np.sqrt(num / den)) if den else float("nan")), cells


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")
    d = d[d.pKd_obs.notna()].copy()

    s_itc, c_itc = pooled_within_sd(d[d.technique == "ITC"])
    s_tsa, c_tsa = pooled_within_sd(d[d.technique == "TSA"])
    print("directly measured within-cell replicate sd")
    print(f"  ITC  {s_itc:.3f} pKd   ({c_itc} cells)")
    print(f"  TSA  {s_tsa:.3f} pKd   ({c_tsa} cells)")
    print("project constants, deconvolved from the paired spread")
    print("  ITC  0.162      TSA  0.567")

    # ---- paired cells, averaging repeats within each assay ----------------
    g = (d.groupby(CELL + ["technique"], dropna=True)
          .agg(pKd=("pKd_obs", "mean"), n=("pKd_obs", "size"))
          .reset_index())
    w = g.pivot_table(index=CELL, columns="technique",
                      values=["pKd", "n"]).dropna()
    itc, tsa = w[("pKd", "ITC")].to_numpy(), w[("pKd", "TSA")].to_numpy()
    n_i, n_t = w[("n", "ITC")].to_numpy(), w[("n", "TSA")].to_numpy()
    diff = tsa - itc

    print(f"\npaired cells (same compound, batch, buffer, T, pH): {len(diff)}")
    print(f"  mean TSA - ITC   {diff.mean():+.3f} pKd  "
          f"(SE {diff.std(ddof=1) / np.sqrt(len(diff)):.3f})")
    print(f"  sd of difference {diff.std(ddof=1):.3f} pKd")
    print(f"  Pearson r        {np.corrcoef(itc, tsa)[0, 1]:.3f}")

    # ---- variance accounting ---------------------------------------------
    expected = (s_tsa ** 2 / n_t + s_itc ** 2 / n_i).mean()
    observed = diff.var(ddof=1)
    excess = observed - expected
    print("\nvariance of the paired difference")
    print(f"  observed                      {observed:.4f}")
    print(f"  predicted by replicate noise  {expected:.4f}")
    print(f"  excess (systematic)           {excess:+.4f}"
          f"   -> {np.sqrt(max(excess, 0)):.3f} pKd")
    share = max(excess, 0) / observed
    print(f"  systematic share of the spread: {share:.1%}")

    # is the excess compound-dependent, or a single global offset?
    cmpd = w.index.get_level_values("cmpd_id").to_numpy()
    uniq = np.unique(cmpd)
    multi = [c for c in uniq if (cmpd == c).sum() >= 2]
    if multi:
        means = np.array([diff[cmpd == c].mean() for c in multi])
        withins = [diff[cmpd == c] for c in multi]
        num = sum((len(v) - 1) * v.var(ddof=1) for v in withins if len(v) > 1)
        den = sum(len(v) - 1 for v in withins if len(v) > 1)
        w_sd = np.sqrt(num / den) if den else float("nan")
        print(f"\n  compounds with >=2 paired cells: {len(multi)}")
        print(f"  sd of the per-compound mean offset : {means.std(ddof=1):.3f}")
        print(f"  sd within a compound               : {w_sd:.3f}")
        print("  -> the offset is compound-DEPENDENT; a single global offset"
              if means.std(ddof=1) > w_sd else
              "  -> consistent with one global offset")

    print("\n" + "=" * 62)
    print("CONSEQUENCE FOR THE LOSS WEIGHT")
    print("=" * 62)
    w_old = (0.162 / 0.567) ** 2
    w_noise = (s_itc / s_tsa) ** 2
    # the weight that matters uses TSA's total error against the ITC scale,
    # systematic part included, since that is what a TSA label costs you
    s_tsa_eff = np.sqrt(s_tsa ** 2 + max(excess, 0))
    w_eff = (s_itc / s_tsa_eff) ** 2
    print(f"  in the code now, from deconvolved sigmas      {w_old:.3f}")
    print(f"  from replicate noise alone                    {w_noise:.3f}")
    print(f"  from TSA's TOTAL error vs the ITC scale        {w_eff:.3f}"
          f"   (sigma_eff {s_tsa_eff:.3f})")
    print(f"\n  the code under-weights TSA by about "
          f"{w_eff / w_old:.1f}x")


if __name__ == "__main__":
    main()
