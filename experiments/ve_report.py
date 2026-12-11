"""Did carving a validation enzyme fix selection? Gap (h), measured.

Section 5.5 found two things wrong with selection on the enzyme splits:
tuning the effect-OFF arm made every `enzyme_holdout` rung worse, and
validation picked the test-preferred `lam_enz` in 1 of 6 cells. Both traced to
the same cause -- the validation rows were all enzymes the offset table had
seen, while the test enzyme's intercept is zero or near it.

The `_ve` splits carve a second enzyme (CA VII) out of training and into
validation, mirroring the test enzyme's regime. This script reads four groups:

    results/parts_enz/off_*          GRID[0], effect off, uncarved
    results/parts_warm/w300_zero_*   GRID[0], effect on, uncarved, per lam
    results/parts_ve_ref/            GRID[0], carved, effect off and per lam
    results/parts_tuned/             tuned, both carved and uncarved

and answers three questions, in the order their answers depend on each other:

  1. How much did removing CA VII cost on its own? GRID[0] on both sides, so
     no selection is involved beyond the stopping epoch.
  2. Does tuning still hurt? GRID[0] against tuned, within each split family.
  3. Does validation now pick the test-preferred lam_enz? The `onLT` arm's
     choice against the argmin over the untuned lam reference.

Question 1 has to come first: the carved splits train on 8,280 rows instead of
9,187, so any raw comparison across the two families confounds selection with
10% of the training data.

Usage:  python experiments/ve_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
SHORT = {"A_direct": "A", "B_direct_linkage": "B", "E_physics_dCp": "E"}
LAMS = (10, 30, 100)
SEEDS = (0, 1, 2)
PAIRS = (("enzyme_holdout", "enzyme_holdout_ve"),
         ("enzyme_fewshot", "enzyme_fewshot_ve"))


def load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def off_untuned(split: str) -> dict | None:
    if split.endswith("_ve"):
        return load(ROOT / "results/parts_ve_ref" / f"offU_{split}.json")
    return load(ROOT / "results/parts_enz" / f"off_{split}.json")


def on_untuned(split: str, lam: int) -> dict | None:
    if split.endswith("_ve"):
        return load(ROOT / "results/parts_ve_ref" / f"on{lam}U_{split}.json")
    return load(ROOT / "results/parts_warm"
                / f"w300_zero_lam{lam}_{split}.json")


def tuned(split: str, arm: str) -> dict | None:
    return load(ROOT / "results/parts_tuned" / f"{arm}_{split}.json")


def series(p: dict, rung: str) -> dict[int, float]:
    return {r["seed"]: r["test"]["pkd"]["rmse"]
            for r in p["runs"] if r["rung"] == rung}


def mean(p: dict, rung: str, field: str = "rmse") -> float:
    v = [r["test"]["pkd"][field] for r in p["runs"] if r["rung"] == rung]
    return float(np.mean(v)) if v else float("nan")


def paired(a: dict, b: dict, rung: str) -> tuple[float, float]:
    """b minus a, seed by seed, with the SE over seeds."""
    sa, sb = series(a, rung), series(b, rung)
    ks = [k for k in SEEDS if k in sa and k in sb]
    d = np.array([sb[k] - sa[k] for k in ks])
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def budget_matched() -> None:
    """on30T against offT, rung by rung, on the carved splits.

    Section 5.6 quotes this range and nothing printed it, so the one figure
    in that section a reader could not trace to a log was -0.083. Both arms
    search 6 candidates, so the comparison is of the random effect and not
    of selection budget.
    """
    print()
    print("=" * 74)
    print("BUDGET-MATCHED: does the random effect help, rung by rung?")
    print("=" * 74)
    print("   on30T minus offT, 3-seed mean test pKd RMSE; "
          "negative means it helps")
    print()
    deltas = []
    for split in ("enzyme_holdout_ve", "enzyme_fewshot_ve"):
        off, on = tuned(split, "offT"), tuned(split, "on30T")
        if not off or not on:
            continue
        for rung in RUNGS:
            a, b = mean(off, rung), mean(on, rung)
            deltas.append(b - a)
            print(f"   {split:20s} {rung:18s} off {a:.3f}  on30 {b:.3f}  "
                  f"{b - a:+.3f}")
    helped = sorted(d for d in deltas if d < 0)
    if deltas:
        print()
        print(f"   helps in {len(helped)} of {len(deltas)} cells, "
              f"margins {helped[0]:+.3f} to {helped[-1]:+.3f}")


def main() -> None:
    print(__doc__.split("Usage:")[0].strip())

    print(f"\n{'=' * 78}\n1. What removing CA VII cost, GRID[0] both sides")
    print(f"   {'rung':5s} {'uncarved':>9s} {'carved':>8s} {'delta':>8s}   "
          f"(effect off, no tuning)")
    for a, b in PAIRS:
        pa, pb = off_untuned(a), off_untuned(b)
        print(f"   {a}")
        for rung in RUNGS:
            d, se = paired(pa, pb, rung)
            print(f"   {SHORT[rung]:5s} {mean(pa, rung):9.3f} "
                  f"{mean(pb, rung):8.3f} {d:+8.3f} +/-{se:5.3f}")

    print(f"\n{'=' * 78}\n2. Does tuning still hurt? GRID[0] -> tuned, "
          f"within each family")
    print(f"   {'split':20s} {'arm':6s} {'rung':5s} {'GRID[0]':>8s} "
          f"{'tuned':>7s} {'delta':>8s}")
    for fam in ("enzyme_holdout", "enzyme_holdout_ve",
                "enzyme_fewshot", "enzyme_fewshot_ve"):
        for arm, u in (("off", off_untuned(fam)),
                       ("on30", on_untuned(fam, 30))):
            t = tuned(fam, "offT" if arm == "off" else "on30T")
            if u is None or t is None:
                continue
            for rung in RUNGS:
                d, se = paired(u, t, rung)
                flag = " <<" if d > 2 * se else ("  >" if d < -2 * se else "")
                print(f"   {fam:20s} {arm:6s} {SHORT[rung]:5s} "
                      f"{mean(u, rung):8.3f} {mean(t, rung):7.3f} "
                      f"{d:+8.3f}{flag}")

    print(f"\n{'=' * 78}\n3. Does validation pick the test-preferred "
          f"lam_enz?")
    print(f"   {'split':20s} {'rung':5s} {'chose':>6s} {'test best':>10s} "
          f"{'cost':>7s}   verdict")
    tally = {}
    for fam in ("enzyme_holdout", "enzyme_fewshot",
                "enzyme_holdout_ve", "enzyme_fewshot_ve"):
        lt = tuned(fam, "onLT")
        for rung in RUNGS:
            grid = {lam: mean(p, rung)
                    for lam in LAMS if (p := on_untuned(fam, lam)) is not None}
            if not grid or lt is None:
                continue
            best = min(grid, key=grid.get)
            chose = lt["chosen_config"][f"{fam}|{rung}"].get("lam_enz")
            ok = chose == best
            key = "carved" if fam.endswith("_ve") else "uncarved"
            tally.setdefault(key, [0, 0])
            tally[key][0] += int(ok)
            tally[key][1] += 1
            cost = grid.get(int(chose), float("nan")) - grid[best]
            print(f"   {fam:20s} {SHORT[rung]:5s} {chose:6.0f} "
                  f"{best:10d} {cost:+7.3f}   "
                  f"{'agrees' if ok else 'disagrees'}")
    print()
    for k, (hit, n) in tally.items():
        print(f"   {k:9s}: validation agreed with the test grid in "
              f"{hit} of {n} cells")

    print(f"\n{'=' * 78}\n4. Best configuration per split, and skill")
    for fam in ("enzyme_holdout", "enzyme_holdout_ve",
                "enzyme_fewshot", "enzyme_fewshot_ve"):
        c = mean(off_untuned(fam), RUNGS[0], "rmse_train_mean")
        rows = []
        for lab, p in (("off GRID[0]", off_untuned(fam)),
                       ("off tuned", tuned(fam, "offT")),
                       ("on30 GRID[0]", on_untuned(fam, 30)),
                       ("on tuned l30", tuned(fam, "on30T")),
                       ("on tuned l*", tuned(fam, "onLT"))):
            if p is None:
                continue
            for rung in RUNGS:
                rows.append((mean(p, rung), f"{lab} {SHORT[rung]}",
                             mean(p, rung, "skill_vs_train_mean")))
        rows.sort()
        print(f"   {fam:20s} constant {c:.3f}   best three:")
        for v, lab, sk in rows[:3]:
            print(f"      {v:6.3f}  skill {sk:+.3f}   {lab}")
    budget_matched()


if __name__ == "__main__":
    main()
