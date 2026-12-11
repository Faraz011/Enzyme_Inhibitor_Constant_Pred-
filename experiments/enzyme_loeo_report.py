#!/usr/bin/env python
"""The recommended enzyme-split run, read against what was available.

`--select-lam-loeo` chose a penalty per (regime, rung) without reading a
test label. This asks three things of the result:

  reproduced?  §5.7 ran the identical selection at 3 threads per worker;
               this run used 4. Thread count reorders float reductions, so
               a penalty that flips here was marginal in §5.7 -- which is
               worth knowing, since the headline is a 5-of-6 count.
  shipped      the 3-seed test numbers the chosen penalty actually gives.
  cost         what the best available penalty would have given. This is
               the only number here that reads the test rows, and it is
               reported to audit the protocol, not to pick with.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                              encoding="utf-8",
                              errors="replace",
                              line_buffering=True)
sys.path.insert(0, str(ROOT / "src"))

LAMS = (10.0, 30.0, 100.0)
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
SPLITS = ("enzyme_holdout_ve", "enzyme_fewshot_ve")
# what §5.7 recorded for the carved arm, from results/loeo_report.log
SEC57 = {("holdout", "A_direct"): 10.0, ("holdout", "B_direct_linkage"): 30.0,
         ("holdout", "E_physics_dCp"): 30.0,
         ("fewshot", "A_direct"): 100.0,
         ("fewshot", "B_direct_linkage"): 30.0,
         ("fewshot", "E_physics_dCp"): 30.0}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def reference() -> dict:
    """{(split, rung, lam): (rmse, skill)} from the §5.6 reference runs."""
    out = {}
    for split in SPLITS:
        for lam in LAMS:
            d = _load(ROOT / "results" / "parts_ve_ref"
                      / f"on{lam:g}U_{split}.json")
            if d is None:
                continue
            for rung in RUNGS:
                rs = [r for r in d["runs"] if r["rung"] == rung]
                if rs:
                    out[(split, rung, lam)] = (
                        mean(r["test"]["pkd"]["rmse"] for r in rs),
                        mean(r["test"]["pkd"]["skill_vs_train_mean"]
                             for r in rs))
    return out


def main() -> int:
    merged = _load(ROOT / "results" / "enzyme_loeo.json")
    if merged is None:
        parts = {s: _load(ROOT / "results" / "parts_enzyme_loeo"
                          / f"{s}.json") for s in SPLITS}
        parts = {k: v for k, v in parts.items() if v}
        if not parts:
            print("no results yet")
            return 1
        print(f"(reading {len(parts)} unmerged part(s))")
        runs = [r for p in parts.values() for r in p["runs"]]
        sel = {}
        for p in parts.values():
            sel.update(p.get("lam_enz_loeo_selection") or {})
    else:
        runs = merged["runs"]
        sel = merged.get("lam_enz_loeo_selection") or {}

    ref = reference()
    print("=" * 78)
    print("THE RECOMMENDED RUN: lam_enz chosen by carved LOEO, GRID[0]")
    print("=" * 78)
    print()
    print(f"{'regime|rung':34s} {'chose':>6s} {'5.7':>5s} {'votes':>6s}"
          f"  {'ratio spread over candidates':>30s}")
    flips = 0
    for key in sorted(sel):
        v = sel[key]
        regime, rung = key.split("|")
        was = SEC57.get((regime, rung))
        got = float(v["lam_enz"])
        flip = was is not None and was != got
        flips += int(flip)
        ratios = {float(k): x for k, x in v["ratio"].items()}
        spread = "  ".join(f"{l:g}:{ratios[l]:.4f}" for l in sorted(ratios))
        print(f"{key:34s} {got:6g} {was or 0:5g} "
              f"{v['votes'].get(str(got), v['votes'].get(got, 0)):3d}/"
              f"{v['n_donors']:<2d}  {spread}"
              + ("   FLIPPED" if flip else ""))
    print()
    print(f"  {len(sel)} selections, {flips} differ from §5.7's carved arm")
    print(f"  selection cost {sum(v['n_fits'] for v in sel.values())} fits")

    print()
    print("=" * 78)
    print("WHAT IT SHIPPED, AND WHAT THE TEST ROWS WOULD HAVE PICKED")
    print("=" * 78)
    print()
    print(f"{'split':20s} {'rung':18s} {'lam':>4s} {'rmse':>7s} {'skill':>7s}"
          f" {'best':>5s} {'rmse':>7s} {'skill':>7s} {'cost':>7s}")
    agree, costs = 0, []
    for split in SPLITS:
        for rung in RUNGS:
            rs = [r for r in runs
                  if r["split"] == split and r["rung"] == rung]
            if not rs:
                continue
            lam = float(rs[0]["enz"]["lam_enz"])
            rmse = mean(r["test"]["pkd"]["rmse"] for r in rs)
            skill = mean(r["test"]["pkd"]["skill_vs_train_mean"]
                         for r in rs)
            avail = {l: ref[(split, rung, l)] for l in LAMS
                     if (split, rung, l) in ref}
            if not avail:
                print(f"{split:20s} {rung:18s} {lam:4g} {rmse:7.3f} "
                      f"{skill:+7.3f}  (no reference table)")
                continue
            best = min(avail, key=lambda l: avail[l][0])
            cost = rmse - avail[best][0]
            agree += int(best == lam)
            costs.append(cost)
            print(f"{split:20s} {rung:18s} {lam:4g} {rmse:7.3f} {skill:+7.3f}"
                  f" {best:5g} {avail[best][0]:7.3f} {avail[best][1]:+7.3f}"
                  f" {cost:+7.3f}" + ("   <- best" if best == lam else ""))
    if costs:
        print()
        print(f"  the protocol picked the test-preferred penalty in "
              f"{agree} of {len(costs)} cells")
        print(f"  mean cost {mean(costs):+.3f} pKd, worst {max(costs):+.3f}, "
              f"and it read no test label to do it")
        n_seeds = len({r['seed'] for r in runs})
        print(f"  ({n_seeds} seeds; the 'best' column is the §5.6 reference "
              f"table, which is the audit and not the selector)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
