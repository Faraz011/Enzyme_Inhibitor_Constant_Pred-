"""Phase 0b+ - identifiability sweep.

The plain Phase 0b experiment (run_synthetic_recovery.py) fails its own pass
criteria even in the multi-temperature arm. This script establishes *why*, by
sweeping the three quantities that control how much information each pair
carries:

  * noise sigma          0.0 -> 0.44 log units   (0.0 is the correctness control)
  * distinct temperatures 1 -> 8 per pair
  * replicate count      repeat measurements of the whole condition grid

The sigma = 0 row is the critical control. If parameters recover exactly at
zero noise, the forward model and optimiser are correct and any failure at
sigma = 0.44 is information-theoretic, not a bug.

It also fits a 2-parameter (dCp == 0) model to data generated *with* dCp, which
is exactly the Branch B decision in stage2 §3: does dropping dCp help or hurt?

Usage:
    python experiments/run_identifiability_sweep.py [--n-pairs 2000] [--steps 2500]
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

from recovery import fit_per_pair, metrics  # noqa: E402
from synthetic import generate  # noqa: E402

# pH window chosen to span the true pKa ranges (pKa1 in [4,6.5],
# pKa2 in [7.5,10]); a narrower window makes the pKa heads unidentifiable
# by construction rather than by information content.
PH_LO, PH_HI, N_PH = 4.0, 10.0, 4


def run_case(n_pairs, steps, noise, n_T, n_rep, fit_dCp, seed):
    ds = generate(
        n_pairs=n_pairs,
        noise_sigma=noise,
        seed=seed,
        n_T_fixed=n_T,
        n_pH_fixed=N_PH,
        pH_lo=PH_LO,
        pH_hi=PH_HI,
        n_replicates=n_rep,
    )
    rec = fit_per_pair(ds, steps=steps, fit_dCp=fit_dCp)
    m = metrics(ds, rec)
    m.update({"n_T": n_T, "n_replicates": n_rep, "fit_dCp": fit_dCp})
    return m


def fmt(rows, cols, title):
    print(f"\n{title}")
    head = "".join(f"{c:>13}" for c in cols)
    print(f"{'case':<26}{head}")
    print("-" * (26 + 13 * len(cols)))
    for label, m in rows:
        line = "".join(f"{m[c]:>13.4f}" if isinstance(m[c], float)
                       else f"{m[c]:>13}" for c in cols)
        print(f"{label:<26}{line}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    report = {"config": vars(args) | {"out": str(args.out)}, "cases": []}
    COLS = ["dG_median_err_log", "dH0_median_rel_err", "dH0_pearson_r",
            "dCp_pearson_r", "pKa1_median_abs_err", "fit_rmse_vs_true"]

    # --- A. noise x temperature coverage ----------------------------------
    gridA = []
    for noise in [0.0, 0.1, 0.2, 0.44]:
        for n_T in [1, 2, 4, 8]:
            label = f"sigma={noise:<4} n_T={n_T}"
            print(f"[A] {label} ...", flush=True)
            m = run_case(args.n_pairs, args.steps, noise, n_T, 1, True, args.seed)
            m["case"] = f"A|{label}"
            gridA.append((label, m))
            report["cases"].append(m)
    fmt(gridA, COLS, "A. noise x distinct temperatures (3-parameter fit, 1 replicate)")

    # --- B. replicates buy down the noise floor ---------------------------
    gridB = []
    for n_rep in [1, 3, 10]:
        label = f"sigma=0.44 n_T=4 rep={n_rep}"
        print(f"[B] {label} ...", flush=True)
        m = run_case(args.n_pairs, args.steps, 0.44, 4, n_rep, True, args.seed)
        m["case"] = f"B|{label}"
        gridB.append((label, m))
        report["cases"].append(m)
    fmt(gridB, COLS, "B. replicate measurements at the real noise floor")

    # --- C. 2-parameter model (Branch B) on data that has dCp -------------
    gridC = []
    for n_T in [2, 4, 8]:
        for fit_dCp in [True, False]:
            tag = "3-param" if fit_dCp else "2-param"
            label = f"n_T={n_T} {tag}"
            print(f"[C] {label} ...", flush=True)
            m = run_case(args.n_pairs, args.steps, 0.44, n_T, 1, fit_dCp, args.seed)
            m["case"] = f"C|{label}"
            gridC.append((label, m))
            report["cases"].append(m)
    fmt(gridC, COLS, "C. 3-parameter vs 2-parameter (dCp=0) fit, sigma=0.44")

    # --- verdicts ----------------------------------------------------------
    by = {m["case"]: m for m in report["cases"]}
    zero_noise_8T = by["A|sigma=0.0  n_T=8"]
    real_noise_8T = by["A|sigma=0.44 n_T=8"]
    verdict = {
        "implementation_correct_at_zero_noise": bool(
            zero_noise_8T["dH0_median_rel_err"] < 0.05
            and zero_noise_8T["dG_median_err_log"] < 0.05
        ),
        "dH0_recoverable_at_real_noise_8T": bool(
            real_noise_8T["dH0_median_rel_err"] < 0.20
        ),
        "dCp_recoverable_at_real_noise": bool(real_noise_8T["dCp_pearson_r"] > 0.5),
        "replicates_help": bool(
            by["B|sigma=0.44 n_T=4 rep=10"]["dH0_median_rel_err"]
            < by["B|sigma=0.44 n_T=4 rep=1"]["dH0_median_rel_err"]
        ),
    }
    report["verdict"] = verdict

    print("\n" + "=" * 70)
    print("VERDICT")
    print("=" * 70)
    for k, v in verdict.items():
        print(f"  [{'YES' if v else 'NO '}] {k}")

    print("\nMinimum conditions for dH0 recovery within 20% (median):")
    ok = [m for m in report["cases"]
          if m["dH0_median_rel_err"] < 0.20 and m["fit_dCp"]]
    if ok:
        for m in sorted(ok, key=lambda d: (d["noise_sigma"], d["n_T"]))[:12]:
            print(f"  sigma={m['noise_sigma']:<5} n_T={m['n_T']:<3} "
                  f"rep={m['n_replicates']:<3} "
                  f"records/pair={m['records_per_pair']:<6} "
                  f"dH0 rel err={m['dH0_median_rel_err']:.3f}")
    else:
        print("  none of the swept configurations reach it")

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "identifiability_sweep.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_json}")

    make_heatmap(report, args.out / "identifiability_sweep.png")
    return 0


def make_heatmap(report, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    A = [m for m in report["cases"] if m["case"].startswith("A|")]
    noises = sorted({m["noise_sigma"] for m in A})
    nTs = sorted({m["n_T"] for m in A})
    panels = [
        ("$\\Delta H_0$ median rel. err", "dH0_median_rel_err", 0, 1.0, "viridis_r"),
        ("$\\Delta G$ median err (log units)", "dG_median_err_log", 0, 0.6, "viridis_r"),
        ("$\\Delta C_p$ Pearson r", "dCp_pearson_r", 0, 1.0, "viridis"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (title, key, vlo, vhi, cmap) in zip(axes, panels):
        M = np.full((len(noises), len(nTs)), np.nan)
        for m in A:
            M[noises.index(m["noise_sigma"]), nTs.index(m["n_T"])] = m[key]
        im = ax.imshow(M, cmap=cmap, vmin=vlo, vmax=vhi, aspect="auto")
        ax.set_xticks(range(len(nTs)), [str(k) for k in nTs])
        ax.set_yticks(range(len(noises)), [str(s) for s in noises])
        ax.set_xlabel("distinct temperatures per pair")
        ax.set_ylabel("noise $\\sigma$ (log units)")
        ax.set_title(title, fontsize=10)
        for i in range(len(noises)):
            for j in range(len(nTs)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                            fontsize=8, color="white")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle("Per-pair identifiability of the thermodynamic decomposition",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    print(f"  figure -> {out_png}")


if __name__ == "__main__":
    raise SystemExit(main())
