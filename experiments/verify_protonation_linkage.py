"""Verify the protonation-linkage physics against PLBD's own intrinsic values.

Before a physics layer is written, its equations have to be right. The sign
conventions for protonation-linked enthalpy are easy to get backwards and a
flipped sign would not crash anything - exactly the failure mode that produced
three silent bugs on the BindingDB side (findings §8, §9, §15).

PLBD gives an independent check. It publishes both the *observed* ITC enthalpy
and its own *intrinsic* enthalpy (protonation subtracted), plus the protonation
pKa and dHa of compound, protein and buffer. So the linkage coefficients can be
FITTED from the data instead of asserted:

    dH_obs - dH_int  =  a * n_cmpd * dHa_cmpd
                      + b * n_Zn   * dHa_Zn
                      + c * dHa_buf
                      + d

For sulfonamide binding to carbonic anhydrase, theory says the binding-competent
species are the DEPROTONATED sulfonamide and the protein with PROTONATED
Zn-bound water, so on binding the compound gives up a proton and the protein's
water site is already protonated. If the documented physics is right, the fitted
coefficients should land near +/-1 with a high R^2. If they do not, the data is
telling us the convention and we encode that instead.

Usage:
    python -I experiments/verify_protonation_linkage.py
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def frac_protonated(pH, pKa):
    """Fraction of a site in its PROTONATED form: 1 / (1 + 10^(pH - pKa))."""
    return 1.0 / (1.0 + np.power(10.0, pH - pKa))


def lstsq_report(y, X, names):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "coefficients": {n: float(c) for n, c in zip(names, coef)},
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "rmse": float(np.sqrt(ss_res / len(y))),
        "n": int(len(y)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", type=Path,
                    default=ROOT / "data" / "processed" / "plbd_itc.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "protonation_linkage.json")
    ap.add_argument("--max-T-gap", type=float, default=6.0,
                    help="discard rows whose protonation values were "
                         "borrowed from a temperature further than this")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/plbd_data.py first.",
              file=sys.stderr)
        return 2

    df = pd.read_parquet(args.path)
    need = ["dH_obs", "dH_int_key", "pH", "pKa_cmpd", "pKa_Zn",
            "dHa_cmpd", "dHa_Zn", "dHa_buf"]
    d = df.dropna(subset=need).copy()
    print(f"  rows with observed dH, intrinsic key and full protonation: {len(d):,}")

    gaps = [c for c in ("pKa_cmpd_T_gap", "dHa_cmpd_T_gap", "pKa_Zn_T_gap",
                        "dHa_Zn_T_gap", "buf_T_gap") if c in d]
    before = len(d)
    d = d[d[gaps].fillna(0).max(axis=1) <= args.max_T_gap]
    print(f"  after dropping T-gap > {args.max_T_gap} C: {len(d):,} "
          f"(-{before - len(d)})")
    if len(d) < 30:
        print("ERROR: too few rows to fit", file=sys.stderr)
        return 1

    # protonation state fractions at the experiment's pH
    d["n_cmpd_prot"] = frac_protonated(d["pH"], d["pKa_cmpd"])
    d["n_cmpd_deprot"] = 1.0 - d["n_cmpd_prot"]
    d["n_Zn_prot"] = frac_protonated(d["pH"], d["pKa_Zn"])
    d["n_Zn_deprot"] = 1.0 - d["n_Zn_prot"]

    y = (d["dH_obs"] - d["dH_int_key"]).to_numpy(float)
    print(f"  target dH_obs - dH_int:  mean {y.mean():+.2f}  sd {y.std():.2f}  "
          f"range [{y.min():+.1f}, {y.max():+.1f}] kJ/mol")

    report: dict = {"n_rows": int(len(d)), "max_T_gap": args.max_T_gap,
                    "target_mean": float(y.mean()), "target_sd": float(y.std())}

    # --- candidate term sets ------------------------------------------
    terms = {
        "n_cmpd_prot*dHa_cmpd": (d["n_cmpd_prot"] * d["dHa_cmpd"]).to_numpy(float),
        "n_cmpd_deprot*dHa_cmpd": (d["n_cmpd_deprot"] * d["dHa_cmpd"]).to_numpy(float),
        "n_Zn_prot*dHa_Zn": (d["n_Zn_prot"] * d["dHa_Zn"]).to_numpy(float),
        "n_Zn_deprot*dHa_Zn": (d["n_Zn_deprot"] * d["dHa_Zn"]).to_numpy(float),
        "dHa_buf": d["dHa_buf"].to_numpy(float),
        "n_cmpd_prot*dHa_buf": (d["n_cmpd_prot"] * d["dHa_buf"]).to_numpy(float),
        "intercept": np.ones(len(d)),
    }

    print("\n  --- single-term correlations with the target ---")
    for name, v in terms.items():
        if name == "intercept":
            continue
        if np.std(v) < 1e-12:
            continue
        r = float(np.corrcoef(v, y)[0, 1])
        print(f"    {name:26s} r = {r:+.4f}")

    # the physically motivated model
    candidates = {
        "theory (cmpd protonated releases H+, Zn site, buffer)": [
            "n_cmpd_prot*dHa_cmpd", "n_Zn_deprot*dHa_Zn", "dHa_buf", "intercept"],
        "cmpd + buffer only": [
            "n_cmpd_prot*dHa_cmpd", "dHa_buf", "intercept"],
        "cmpd protonated only": ["n_cmpd_prot*dHa_cmpd", "intercept"],
        "buffer only": ["dHa_buf", "intercept"],
        "all terms": [k for k in terms if k != "intercept"] + ["intercept"],
    }

    print("\n  --- fitted linkage models ---")
    for label, names in candidates.items():
        X = np.column_stack([terms[n] for n in names])
        r = lstsq_report(y, X, names)
        report[label] = r
        print(f"\n    {label}")
        print(f"      n={r['n']:,}  R^2={r['r2']:.4f}  RMSE={r['rmse']:.2f} kJ/mol")
        for n, c in r["coefficients"].items():
            print(f"        {n:28s} {c:+.4f}")

    # --- the constrained physical form -------------------------------
    # The unconstrained fit returned -1.025 on n_cmpd_prot*dHa_cmpd and +0.933
    # on n_cmpd_prot*dHa_buf: equal magnitude, opposite sign. That is proton
    # EXCHANGE - a protonated sulfonamide must deprotonate to bind, and the
    # released proton is taken up by the buffer - so the two terms collapse
    # into one with unit stoichiometry:
    #
    #     dH_obs - dH_int = n_cmpd_prot * (dHa_buf - dHa_cmpd)   [+ Zn term]
    #
    # Testing that constrained form is the real check. An unconstrained
    # 7-term fit reaching R^2 0.85 proves much less than a parameter-free
    # physical identity reaching the same.
    exch = (d["n_cmpd_prot"] * (d["dHa_buf"] - d["dHa_cmpd"])).to_numpy(float)
    znt = (d["n_Zn_deprot"] * d["dHa_Zn"]).to_numpy(float)

    def fixed_report(pred, label):
        resid = y - pred
        r = {"rmse": float(np.sqrt(np.mean(resid ** 2))),
             "mean_residual": float(resid.mean()),
             "r2": float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
             "free_parameters": 0}
        report[label] = r
        print(f"\n    {label}")
        print(f"      RMSE {r['rmse']:.2f} kJ/mol   mean residual "
              f"{r['mean_residual']:+.2f}   R^2 {r['r2']:.4f}   "
              f"(0 free parameters)")
        return r

    print("\n  --- constrained physical forms ---")
    fixed_report(exch, "proton exchange, unit stoichiometry, no free parameters")
    fixed_report((d["n_cmpd_prot"] * d["dHa_cmpd"]).to_numpy(float),
                 "compound deprotonation only, unit coefficient")

    # one free parameter: the Zn-site stoichiometry
    X = np.column_stack([znt, np.ones(len(d))])
    coef, *_ = np.linalg.lstsq(X, y - exch, rcond=None)
    pred = exch + X @ coef
    resid = y - pred
    report["proton exchange + fitted Zn term"] = {
        "zn_coefficient": float(coef[0]), "intercept": float(coef[1]),
        "rmse": float(np.sqrt(np.mean(resid ** 2))),
        "r2": float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
        "free_parameters": 2,
    }
    r = report["proton exchange + fitted Zn term"]
    print(f"\n    proton exchange + fitted Zn term")
    print(f"      RMSE {r['rmse']:.2f} kJ/mol   R^2 {r['r2']:.4f}   "
          f"Zn coeff {r['zn_coefficient']:+.4f}   intercept "
          f"{r['intercept']:+.2f}   (2 free parameters)")

    best = max((k for k in candidates), key=lambda k: report[k]["r2"])
    print(f"\n  best model by R^2: {best}  (R^2 {report[best]['r2']:.4f})")
    report["best_model"] = best

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
