"""Read the warm-up / selector run and print the 2x2x3 it measures.

This is the measurement for gap (g). Section 5.3 found that the per-enzyme
table starves the trunk: the closed form re-solves to its optimum at every
refresh while the trunk only takes gradient steps, so at a weak penalty the
offsets claim the per-enzyme signal and training stalls at epoch 20. Two
switches were added to break that coupling, and this script reads the run
that measures them separately and together:

    warmup_enz   hold the table at exactly zero for N epochs, and refuse to
                 select a stopping epoch inside that window
    enz_select   "table" scores validation with the intercepts (the 5.2/5.3
                 behaviour, measured in a regime the test rows are never in);
                 "zero" scores it with the offsets switched off, selecting the
                 trunk on its own

The (warmup=0, table) corner is the already-published arm, so it is read back
from results/parts_enz (lam 10) and results/parts_lam (lam 30, 100) rather
than re-run; `off` likewise comes from results/parts_enz. Every cell is
GRID[0], so the only variables across the whole table are the two switches
and lam_enz.

Deltas are seed-paired against the off arm. The SE is over three seeds, so it
describes initialisation spread and not spread over datasets; the test sets
are 29 and 16 pKd rows, which is the real limit on all of this.

Usage:  python experiments/warm_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("enzyme_holdout", "enzyme_fewshot")
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
SHORT = {"A_direct": "A", "B_direct_linkage": "B", "E_physics_dCp": "E"}
LAMS = (10, 30, 100)
SEEDS = (0, 1, 2)
# (label, warmup, selector)
ARMS = (("w0  table", 0, "table"), ("w0  zero", 0, "zero"),
        ("w300 table", 300, "table"), ("w300 zero", 300, "zero"))


def load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def payload(split: str, lam: int, warm: int, sel: str) -> dict | None:
    """The already-published corner lives in two other directories."""
    if warm == 0 and sel == "table":
        if lam == 10:
            return load(ROOT / "results" / "parts_enz" / f"on_{split}.json")
        return load(ROOT / "results" / "parts_lam" / f"lam{lam}_{split}.json")
    return load(ROOT / "results" / "parts_warm"
                / f"w{warm}_{sel}_lam{lam}_{split}.json")


def series(p: dict, rung: str, field: str = "rmse") -> dict[int, float]:
    if field == "best_epoch":
        return {r["seed"]: r["best_epoch"]
                for r in p["runs"] if r["rung"] == rung}
    return {r["seed"]: r["test"]["pkd"][field]
            for r in p["runs"] if r["rung"] == rung}


def main() -> None:
    print(__doc__.split("Usage:")[0].strip())
    for split in SPLITS:
        off = load(ROOT / "results" / "parts_enz" / f"off_{split}.json")
        print(f"\n{'=' * 86}\n{split}")
        c = np.mean([r["test"]["pkd"]["rmse_train_mean"] for r in off["runs"]])
        print(f"carried-over constant {c:.3f};  off arm "
              + ", ".join(f"{SHORT[r]} {np.mean(list(series(off, r).values())):.3f}"
                          for r in RUNGS))
        for rung in RUNGS:
            base = series(off, rung)
            print(f"\n  {rung}")
            print(f"    {'arm':<11}" + "".join(f"  lam={l:<4}       " for l in LAMS))
            for lab, warm, sel in ARMS:
                cells = []
                for lam in LAMS:
                    p = payload(split, lam, warm, sel)
                    if p is None:
                        cells.append("     --      ")
                        continue
                    s = series(p, rung)
                    if len(s) < len(SEEDS):
                        cells.append(f" {len(s)}/3 seeds  ")
                        continue
                    v = np.array([s[k] for k in SEEDS])
                    d = v - np.array([base[k] for k in SEEDS])
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    mark = "*" if abs(d.mean()) > 2 * se else " "
                    cells.append(f"{v.mean():5.3f} {d.mean():+5.3f}{mark}")
                print(f"    {lab:<11}" + "  ".join(cells))
            eps = []
            for lab, warm, sel in ARMS:
                row = []
                for lam in LAMS:
                    p = payload(split, lam, warm, sel)
                    row.append("--" if p is None else
                               f"{int(np.median(list(series(p, rung, 'best_epoch').values())))}")
                eps.append(f"{lab.strip()}: " + "/".join(row))
            print("    median best epoch (lam 10/30/100)   " + "   ".join(eps))
    print("\n* marks a seed-paired delta larger than twice its SE over three "
          "seeds.\nEach cell is: test pKd RMSE, then the delta against the "
          "off arm (negative = better).")


if __name__ == "__main__":
    main()
