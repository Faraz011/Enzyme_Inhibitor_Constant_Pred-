"""What is the best RMSE any model could reach on this data?

Not a modelling question. If two runs of the same experiment disagree by s,
then a model that predicts the truth perfectly still scores RMSE = s against
either run's label. So the replicate spread is a hard floor, and it also caps
the R-squared any model can report.

Replicates here are rows sharing (compound, protein batch, buffer, T, pH) and
technique -- the same measurement repeated, with every condition the physics
cares about held fixed. Within such a cell the only thing varying is the
experiment itself.

Reported two ways:
  sigma_repeat   sd of a single measurement about its cell mean, corrected
                 for the degrees of freedom spent estimating that mean. This
                 is the noise ON A LABEL, and so the RMSE floor.
  ceiling        the best R-squared and skill attainable for a given spread
                 of true values, which is what a target like "90%" has to be
                 checked against.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CELL = ["cmpd_id", "pbatch_id", "buffer_id", "T_C", "pH"]


def pooled_within_sd(df: pd.DataFrame, col: str) -> tuple[float, int, int]:
    """Pooled within-cell sd: sqrt( sum (n_i-1) s_i^2 / sum (n_i-1) )."""
    num = den = 0.0
    cells = reps = 0
    for _, g in df.groupby(CELL, dropna=True):
        v = g[col].dropna().to_numpy(float)
        if len(v) < 2:
            continue
        num += (len(v) - 1) * v.var(ddof=1)
        den += len(v) - 1
        cells += 1
        reps += len(v)
    return (float(np.sqrt(num / den)) if den else float("nan")), cells, reps


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])
    d.loc[d.target.str.startswith("Heat"), "target"] = "HSP90"

    print("=" * 66)
    print("REPLICATE SPREAD -- the RMSE floor")
    print("=" * 66)
    floors = {}
    for tech in ("ITC", "TSA"):
        s = d[d.technique == tech]
        sd, cells, reps = pooled_within_sd(s, "pKd_obs")
        floors[tech] = sd
        print(f"\n{tech}: {len(s):,} rows")
        print(f"  cells with >=2 repeats : {cells}  ({reps} rows)")
        print(f"  pooled within-cell sd  : {sd:.3f} pKd")
        print(f"  => a perfect model scores RMSE {sd:.3f} against one label")
        if tech == "ITC":
            sd_h, c_h, _ = pooled_within_sd(s, "dH_obs")
            print(f"  enthalpy within-cell sd: {sd_h:.2f} kJ/mol "
                  f"({c_h} cells)")

    f = floors["ITC"]
    print("\n" + "=" * 66)
    print(f"WHAT THAT CEILING MEANS  (ITC floor = {f:.3f} pKd)")
    print("=" * 66)
    print("\nA target of RMSE <= 0.1 pKd requires predicting the labels more")
    print("accurately than the instrument reproduces them. It is unreachable")
    print("in principle, not merely hard.\n")

    print("Best attainable R-squared and skill, by how much real spread a")
    print("target's affinities have (sd), if the model were PERFECT:\n")
    print(f"{'target':9s} {'label sd':>9s} {'max R2':>8s} {'max skill':>10s} "
          f"{'90% R2 needs':>14s}")
    print("-" * 56)
    itc = d[d.technique == "ITC"]
    for t, g in sorted(itc.groupby("target"),
                       key=lambda x: -len(x[1])):
        if len(g) < 50:
            continue
        sd = float(g.pKd_obs.std())
        # observed variance = true variance + noise; a perfect model explains
        # the true part only
        true_var = max(sd ** 2 - f ** 2, 0.0)
        max_r2 = true_var / sd ** 2
        max_skill = 1.0 - f / sd
        need = np.sqrt(0.10 * sd ** 2)   # RMSE that would give R2 = 0.90
        print(f"{t:9s} {sd:9.3f} {max_r2:8.3f} {max_skill:9.1%} "
              f"{need:14.3f}")

    print("\n" + "=" * 66)
    print("SO: R2 = 0.90 IS ATTAINABLE IN PRINCIPLE, RMSE = 0.1 IS NOT")
    print("=" * 66)
    print(f"""
R2 = 0.90 on CA II needs RMSE ~= {np.sqrt(0.10) * float(itc[itc.target == 'CA II'].pKd_obs.std()):.3f} pKd, which sits ABOVE the
{f:.3f} floor -- so it is not forbidden by the measurements. Reaching it
means cutting today's error roughly in half, not beating physics.

RMSE = 0.1 pKd is below the floor for every target. No amount of data,
architecture or compute gets there, because the labels themselves do not
agree to 0.1. The only routes to a smaller floor are: average many
replicates per cell (the floor falls as sigma/sqrt(k)), or switch to a
more reproducible assay.
""")

    # how much would averaging buy?
    print("If every label were the mean of k independent ITC runs:")
    for k in (1, 2, 3, 5, 10):
        print(f"  k = {k:2d}  floor = {f / np.sqrt(k):.3f} pKd")
    print(f"\n  k = {int(np.ceil((f / 0.1) ** 2)):d} runs per cell would be needed "
          "for a 0.1 floor.")


if __name__ == "__main__":
    main()
