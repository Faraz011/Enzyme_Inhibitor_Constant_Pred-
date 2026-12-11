"""Does the curated intrinsic enthalpy agree with the physics correction?

PLBD publishes a per-(compound, isozyme, temperature) intrinsic binding
enthalpy -- the answer key. Equation E4 says the observed enthalpy differs
from the intrinsic one by exactly the protonation terms:

    dH_obs - dH_int  =  n_H  * f_p(pH, pKa_cmpd) * (dHa_buf - dHa_cmpd)
                      + n_Zn * [1 - f_p(pH, pKa_Zn)] * dHa_Zn

On rows carrying BOTH a measured dH_obs and a curated dH_int, the left side is
known and the right side is predicted with zero free parameters except n_H and
n_Zn. So this is a direct test of E4 against published reference values, and a
much cleaner estimate of n_H than the cross-buffer comparison it was measured
with -- there, the intrinsic term had to be cancelled by differencing; here it
is simply supplied.

A correctly recovered n_H near the measured 0.510 would be corroboration. A
badly wrong one would mean the answer key is not the quantity E4 calls dH_int,
and that it must not be used as supervision for dH_0.

CAVEAT, and it is the important one: the answer key is PLBD's OWN
deconvolution of their observed enthalpies, so it was computed with some
protonation model of its own. Recovering n_H from it is therefore not fully
independent of E4 -- in the worst case it is circular. What keeps the test
informative is that the naive correction is strongly rejected: if PLBD had
simply subtracted one whole proton's worth, n_H = 1 would fit, and it does
not. So this measures agreement with whatever they actually did, which is a
weaker claim than independent validation and a stronger one than nothing.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

N_H_MEASURED = 0.510        # cross-buffer estimate, 95% CI [0.381, 0.635]


def f_prot(pH: np.ndarray, pKa: np.ndarray) -> np.ndarray:
    """Protonated fraction, as a sigmoid for the same reason the model uses one."""
    return 1.0 / (1.0 + np.power(10.0, pH - pKa))


def boot_ci(x: np.ndarray, g: np.ndarray, stat, n: int = 2000,
            seed: int = 0) -> tuple[float, float]:
    """Percentile CI, resampling GROUPS so repeated compounds do not inflate it."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(g)
    out = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([np.flatnonzero(g == u) for u in pick])
        try:
            out.append(stat(idx))
        except Exception:
            pass
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])

    m = (d.dH_obs.notna() & d.dH_int_key.notna() & d.pH.notna()
         & d.pKa_cmpd.notna() & d.dHa_cmpd.notna() & d.dHa_buf.notna())
    s = d[m].copy()
    print(f"rows with measured dH_obs AND curated dH_int AND the constants "
          f"E4 needs: {len(s)}")
    if len(s) < 30:
        raise SystemExit("too few rows to say anything")

    lhs = (s.dH_obs - s.dH_int_key).to_numpy(float)
    # the exchange basis: dH_obs - dH_int = n_H * basis  (+ the Zn term)
    basis = (f_prot(s.pH.to_numpy(float), s.pKa_cmpd.to_numpy(float))
             * (s.dHa_buf.to_numpy(float) - s.dHa_cmpd.to_numpy(float)))

    has_zn = s.pKa_Zn.notna() & s.dHa_Zn.notna()
    zn = np.zeros(len(s))
    zn[has_zn.to_numpy()] = (
        (1.0 - f_prot(s.loc[has_zn, "pH"].to_numpy(float),
                      s.loc[has_zn, "pKa_Zn"].to_numpy(float)))
        * s.loc[has_zn, "dHa_Zn"].to_numpy(float))

    print(f"  of those, {int(has_zn.sum())} also carry the zinc-site constants")
    print(f"\nobserved minus curated intrinsic: mean {lhs.mean():+.2f}, "
          f"sd {lhs.std():.2f} kJ/mol")
    print(f"exchange basis:                   mean {basis.mean():+.2f}, "
          f"sd {basis.std():.2f} kJ/mol")

    grp = s.cmpd_id.astype(str).to_numpy()

    def fit_nh(idx):
        b = basis[idx]
        return float(b @ lhs[idx] / (b @ b))

    n_h = fit_nh(np.arange(len(s)))
    lo, hi = boot_ci(lhs, grp, fit_nh)
    print(f"\nn_H recovered from the answer key: {n_h:.3f}  "
          f"95% CI [{lo:.3f}, {hi:.3f}]")
    print(f"n_H measured cross-buffer:         {N_H_MEASURED:.3f}  "
          f"95% CI [0.381, 0.635]")
    # Whether the two DIFFER is a test on their difference. Asking instead
    # whether one point estimate falls inside the other's interval is not that
    # test: it is asymmetric, and with one interval much tighter than the
    # other it reports a disagreement that the difference test does not.
    se_new = (hi - lo) / (2 * 1.96)
    se_old = (0.635 - 0.381) / (2 * 1.96)
    diff = n_h - N_H_MEASURED
    se_diff = float(np.hypot(se_new, se_old))
    z = diff / se_diff
    print(f"  difference {diff:+.3f} +- {se_diff:.3f}  (z = {z:+.2f})"
          f"  -> {'indistinguishable' if abs(z) < 1.96 else 'DIFFERENT'}")
    print(f"  the answer-key estimate is {se_old / se_new:.1f}x tighter, "
          "because the intrinsic term is supplied rather than differenced away")

    # how much of the gap does each form explain?
    def r2(pred):
        return 1.0 - np.sum((lhs - pred) ** 2) / np.sum((lhs - lhs.mean()) ** 2)

    print(f"\nvariance of (dH_obs - dH_int) explained:")
    print(f"  n_H = 0 (no correction at all)   {r2(np.zeros(len(s))):+.3f}")
    print(f"  n_H = 1 (whole proton)           {r2(basis):+.3f}")
    print(f"  n_H fitted = {n_h:.3f}              {r2(n_h * basis):+.3f}")

    # two free coefficients, to see whether the Zn term earns its place
    A = np.column_stack([basis, zn])
    coef, *_ = np.linalg.lstsq(A, lhs, rcond=None)
    print(f"  n_H and n_Zn both fitted         {r2(A @ coef):+.3f}"
          f"   (n_H={coef[0]:.3f}, n_Zn={coef[1]:.3f})")

    def fit_nzn(idx):
        c, *_ = np.linalg.lstsq(A[idx], lhs[idx], rcond=None)
        return float(c[1])

    zlo, zhi = boot_ci(lhs, grp, fit_nzn)
    straddles = zlo <= 0.0 <= zhi
    print(f"  n_Zn 95% CI [{zlo:.3f}, {zhi:.3f}] "
          f"-- {'straddles zero, no claim' if straddles else 'excludes zero'}")

    resid = lhs - n_h * basis
    print(f"\nresidual after the n_H correction: mean {resid.mean():+.2f}, "
          f"sd {resid.std():.2f} kJ/mol "
          f"({resid.std() / 5.71:.3f} pKd equivalent at T0)")

    print("\nper target:")
    s = s.assign(resid=resid)
    for t, g in s.groupby("target"):
        print(f"  {t:9s} n={len(g):4d}  residual mean {g.resid.mean():+7.2f}  "
              f"sd {g.resid.std():6.2f}")


if __name__ == "__main__":
    main()
