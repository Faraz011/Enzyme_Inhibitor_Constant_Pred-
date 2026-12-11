"""Phase 0b - synthetic parameter-recovery / identifiability experiment.

Implements the experiment exactly as specified in stage2-ki-bindingdb-plan.md §8
and experiment-plan.md §5 Phase 0: 2-4 temperatures and 2-3 pH values per pair,
Gaussian noise at sigma = 0.44 log units.

Pass criteria (from the plans, verbatim):
  - Recovers dG within 0.3 log units
  - Recovers dH0/dS0 within 20% *when multi-T data is present*
  - FAILS to recover dH0/dS0 when given single-T data   <- the negative
    result that validates the identifiability analysis

For *why* a given arm passes or fails, run experiments/run_identifiability_sweep.py,
which sweeps noise, temperature coverage and replicate count and includes the
sigma = 0 correctness control.

Usage:
    python experiments/run_synthetic_recovery.py [--n-pairs 5000] [--steps 4000]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from recovery import dG_at_T0, fit_per_pair, metrics, pearson  # noqa: E402
from synthetic import generate  # noqa: E402

REPORT_KEYS = [
    "records_per_pair", "fit_rmse_vs_obs", "fit_rmse_vs_true",
    "dG_median_err_log", "dG_frac_within_0p3_log", "dG_pearson_r",
    "dH0_median_rel_err", "dH0_frac_within_20pct", "dH0_pearson_r",
    "dS0_median_err_over_sd", "dS0_pearson_r",
    "dCp_pearson_r", "pKa1_median_abs_err", "pKa2_median_abs_err",
]


def stratify(ds, rec, m):
    """dH0/dCp recovery broken down by number of distinct temperatures."""
    dH_rel = np.abs(rec["dH0"] - ds.dH0) / np.abs(ds.dH0)
    out = {}
    for k in sorted(set(ds.n_T.tolist())):
        sel = ds.n_T == k
        if sel.sum() < 10:
            continue
        out[int(k)] = {
            "n_pairs": int(sel.sum()),
            "dH0_median_rel_err": float(np.median(dH_rel[sel])),
            "dH0_pearson_r": pearson(rec["dH0"][sel], ds.dH0[sel]),
            "dCp_pearson_r": pearson(rec["dCp"][sel], ds.dCp[sel]),
        }
    m["by_n_distinct_T"] = out
    return m


def make_figure(sets, recs, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.4))
    for row, arm in enumerate(["multi_T", "single_T"]):
        ds, rec = sets[arm], recs[arm]
        panels = [
            ("$\\Delta G$ (kJ/mol)", dG_at_T0(ds.dH0, ds.dS0),
             dG_at_T0(rec["dH0"], rec["dS0"])),
            ("$\\Delta H_0$ (kJ/mol)", ds.dH0, rec["dH0"]),
            ("$\\Delta S_0$ (J/mol/K)", ds.dS0, rec["dS0"]),
        ]
        for col, (name, tv, rv) in enumerate(panels):
            ax = axes[row, col]
            ax.scatter(tv, rv, s=3, alpha=0.18, lw=0, color="#1f77b4")
            lo = float(min(np.percentile(tv, 0.5), np.percentile(rv, 0.5)))
            hi = float(max(np.percentile(tv, 99.5), np.percentile(rv, 99.5)))
            ax.plot([lo, hi], [lo, hi], "k--", lw=1)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_xlabel(f"true {name}")
            ax.set_ylabel(f"recovered {name}")
            ax.set_title(f"{arm.replace('_', '-')}   r = {pearson(rv, tv):.3f}",
                         fontsize=10)
    fig.suptitle(
        "Phase 0b synthetic recovery (per-pair fit, sigma = 0.44 log units)",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"  figure -> {out_png}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=5000)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    sets, recs, report = {}, {}, {}
    for arm, multi in [("multi_T", True), ("single_T", False)]:
        print(f"\n[{arm}] generating {args.n_pairs} pairs ...")
        ds = generate(n_pairs=args.n_pairs, multi_T=multi, seed=args.seed)
        print(f"  {ds.n_records} records ({ds.records_per_pair:.2f} per pair), "
              f"distinct T per pair: {sorted(set(ds.n_T.tolist()))}")
        print(f"[{arm}] fitting {args.steps} steps ...")
        rec = fit_per_pair(ds, steps=args.steps, verbose=True)
        sets[arm], recs[arm] = ds, rec
        report[arm] = stratify(ds, rec, metrics(ds, rec))

    m, s = report["multi_T"], report["single_T"]
    criteria = {
        "dG_within_0p3_log_multiT": bool(m["dG_median_err_log"] < 0.3),
        "dH0_within_20pct_multiT": bool(m["dH0_median_rel_err"] < 0.20),
        "dH0_FAILS_on_singleT": bool(s["dH0_median_rel_err"] >= 0.20),
        "dG_still_recovered_on_singleT": bool(s["dG_median_err_log"] < 0.3),
    }
    report["pass_criteria"] = criteria
    report["all_criteria_met"] = bool(all(criteria.values()))
    report["config"] = {"n_pairs": args.n_pairs, "steps": args.steps,
                        "seed": args.seed}

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "synthetic_recovery.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("PHASE 0b RESULTS")
    print("=" * 68)
    print(f"{'metric':<32}{'multi-T':>16}{'single-T':>16}")
    print("-" * 68)
    for k in REPORT_KEYS:
        print(f"{k:<32}{m[k]:>16.4f}{s[k]:>16.4f}")
    print("-" * 68)
    print("\ndH0 recovery by number of distinct temperatures (multi-T arm):")
    for k, v in m["by_n_distinct_T"].items():
        print(f"  n_T={k}  pairs={v['n_pairs']:<6} "
              f"dH0 rel err={v['dH0_median_rel_err']:.3f}  "
              f"dH0 r={v['dH0_pearson_r']:.3f}  dCp r={v['dCp_pearson_r']:.3f}")
    print("\nPass criteria:")
    for k, v in criteria.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print(f"\nALL CRITERIA MET: {report['all_criteria_met']}")
    print(f"\n  report -> {out_json}")

    make_figure(sets, recs, args.out / "synthetic_recovery.png")
    return 0 if report["all_criteria_met"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
