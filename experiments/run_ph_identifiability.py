"""Phase 0b+ - is the pH layer an asset or a liability?

The Dixon-Webb layer (physics-loss-design §2) adds two heads, pKa1 and pKa2.
Those are only identifiable if the assay pH range actually brackets them. Real
BindingDB assay pH is clustered near 7.0-7.4, so this is not a hypothetical.

This sweeps the assay pH window against the pH layer being on or off, holding
temperature coverage and noise fixed. "Off" means f(pH) = 1 for every record,
which is misspecified against pH-dependent data but removes two heads.

Usage:
    python experiments/run_ph_identifiability.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recovery import fit_per_pair, metrics  # noqa: E402
from synthetic import generate  # noqa: E402

# true pKa1 is drawn from [4.0, 6.5] and pKa2 from [7.5, 10.0]
WINDOWS = {
    "narrow_6.5-8.0": (6.5, 8.0),   # realistic: BindingDB clusters near 7.4
    "plan_5.5-9.0": (5.5, 9.0),     # what run_synthetic_recovery.py uses
    "wide_4.0-10.0": (4.0, 10.0),   # brackets both pKa ranges
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--n-T", type=int, default=4)
    ap.add_argument("--n-pH", type=int, default=3)
    ap.add_argument("--noise", type=float, default=0.44)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    print(f"{'case':<34}{'dG err':>9}{'dG r':>8}{'dH0 r':>8}"
          f"{'pKa1 mae':>10}{'pKa2 mae':>10}")
    print("-" * 79)

    rows = []
    for wname, (lo, hi) in WINDOWS.items():
        for fit_pH in (True, False):
            ds = generate(
                n_pairs=args.n_pairs, noise_sigma=args.noise, seed=args.seed,
                n_T_fixed=args.n_T, n_pH_fixed=args.n_pH, pH_lo=lo, pH_hi=hi,
            )
            rec = fit_per_pair(ds, steps=args.steps, fit_pH=fit_pH)
            m = metrics(ds, rec)
            tag = "pH layer ON " if fit_pH else "pH layer OFF"
            # pKa errors are meaningless when the heads are not fitted; they
            # just report the distance from initialisation.
            k1 = f"{m['pKa1_median_abs_err']:>10.4f}" if fit_pH else f"{'n/a':>10}"
            k2 = f"{m['pKa2_median_abs_err']:>10.4f}" if fit_pH else f"{'n/a':>10}"
            print(f"{wname:<18}{tag:<16}{m['dG_median_err_log']:>9.4f}"
                  f"{m['dG_pearson_r']:>8.4f}{m['dH0_pearson_r']:>8.4f}{k1}{k2}")
            rows.append({"window": wname, "pH_lo": lo, "pH_hi": hi,
                         "fit_pH": fit_pH, **m})

    best = {}
    for wname in WINDOWS:
        on = next(r for r in rows if r["window"] == wname and r["fit_pH"])
        off = next(r for r in rows if r["window"] == wname and not r["fit_pH"])
        best[wname] = {
            "pH_layer_helps": bool(on["dG_median_err_log"] < off["dG_median_err_log"]),
            "dG_err_on": on["dG_median_err_log"],
            "dG_err_off": off["dG_median_err_log"],
            "pct_change_from_enabling": float(
                100 * (on["dG_median_err_log"] - off["dG_median_err_log"])
                / off["dG_median_err_log"]),
        }

    print("\nEffect of enabling the pH layer on dG recovery:")
    for w, b in best.items():
        verdict = "HELPS" if b["pH_layer_helps"] else "HURTS"
        print(f"  {w:<18}{verdict:<7}{b['pct_change_from_enabling']:+.1f}%")

    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / "ph_identifiability.json"
    out.write_text(json.dumps({"rows": rows, "verdict": best}, indent=2),
                   encoding="utf-8")
    print(f"\n  report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
