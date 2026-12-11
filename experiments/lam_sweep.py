"""Read the lam_enz sweep parts and print the shrinkage curve.

Context. docs/FRAMEWORK.md section 5.2 measured the per-enzyme random effect
(components 3 and 4) on and off at a single penalty, lam_enz=10, which was a
constructor default I never swept. At that value an enzyme with 100-323
training rows keeps 91-97 percent of its raw residual mean as a free
intercept, and CA IX on `enzyme_fewshot` keeps 57 percent of an estimate built
from about 13 rows. The effect helped decisively in two places and hurt
decisively in five, and `enzyme_fewshot` -- the split closest to the stated
objective -- got worse for all three rungs. So that table is a sensitivity
result at one point, not a verdict on the component.

This script reads the sweep over lam_enz in {3, 30, 100, 300, 1000} on the two
enzyme splits and places it beside the two runs already on disk:

    off      results/parts_enz/off_{split}.json    no table at all
    lam=10   results/parts_enz/on_{split}.json     the section 5.2 "on" arm

Every cell was trained with --no-tune, i.e. GRID[0], so across the whole table
the only variable is lam_enz. That is what makes the curve readable; it also
means the absolute levels are depressed relative to the tuned numbers in 5.1
(`cold_compound` 1.075 untuned against 0.677 tuned), so read the shape and the
deltas, not the levels.

Deltas are seed-paired against the off arm -- same seed, same split, same
rung, same configuration -- because the seed-to-seed spread is of the same
order as the effect. The SE is over three seeds, so it is a crude estimate of
the resampling spread and says nothing about sampling spread over datasets;
`<<<` marks |delta| > 2 SE and is a weak flag, not a test.

Usage:  python experiments/lam_sweep.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAMS = (3.0, 30.0, 100.0, 300.0, 1000.0)
SPLITS = ("enzyme_holdout", "enzyme_fewshot")
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
SEEDS = (0, 1, 2)


def load(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def arms(split: str) -> list[tuple[str, dict]]:
    """(label, payload) for every penalty available for this split, in order."""
    out = []
    off = load(ROOT / "results" / "parts_enz" / f"off_{split}.json")
    if off is not None:
        out.append(("off", off))
    for lam in sorted({10.0, *LAMS}):
        if lam == 10.0:
            p = load(ROOT / "results" / "parts_enz" / f"on_{split}.json")
        else:
            p = load(ROOT / "results" / "parts_lam" / f"lam{lam:g}_{split}.json")
        if p is not None:
            out.append((f"{lam:g}", p))
    return out


def by_seed(payload: dict, rung: str, metric: str = "pkd") -> dict[int, float]:
    return {r["seed"]: r["test"][metric]["rmse"]
            for r in payload["runs"] if r["rung"] == rung}


def skill_by_seed(payload: dict, rung: str) -> dict[int, float]:
    return {r["seed"]: r["test"]["pkd"]["skill_vs_train_mean"]
            for r in payload["runs"] if r["rung"] == rung}


def sd_by_seed(payload: dict, rung: str) -> dict[int, float]:
    return {r["seed"]: (r.get("enz") or {}).get("b_pkd_sd", float("nan"))
            for r in payload["runs"] if r["rung"] == rung}


def const(payload: dict, rung: str) -> float:
    v = [r["test"]["pkd"]["rmse_train_mean"]
         for r in payload["runs"] if r["rung"] == rung]
    return float(np.mean(v)) if v else float("nan")


def main() -> None:
    print(__doc__.split("Usage:")[0].strip())
    print()
    for split in SPLITS:
        got = arms(split)
        have = [lab for lab, _ in got]
        print(f"\n{'=' * 78}\n{split}   penalties present: {', '.join(have)}")
        if "off" not in have:
            print("  no off arm on disk -- deltas skipped")
        for rung in RUNGS:
            base = dict(by_seed(dict(got)["off"], rung)) if "off" in have else {}
            c = const(dict(got)[have[0]], rung)
            print(f"\n  {rung}    carried-over constant {c:.3f}")
            print(f"    {'lam':>6}  {'pKd RMSE':>14}  {'skill':>7}  "
                  f"{'dH RMSE':>12}  {'b_sd':>5}  {'delta vs off':>14}")
            rows = []
            for lab, p in got:
                pk = by_seed(p, rung)
                if len(pk) < len(SEEDS):
                    print(f"    {lab:>6}  incomplete ({len(pk)}/{len(SEEDS)} seeds)")
                    continue
                dh = by_seed(p, rung, "dh")
                sk = skill_by_seed(p, rung)
                bs = sd_by_seed(p, rung)
                v = np.array([pk[s] for s in SEEDS])
                h = np.array([dh[s] for s in SEEDS])
                k = np.array([sk[s] for s in SEEDS])
                b = np.nanmean([bs.get(s, np.nan) for s in SEEDS])
                if base and lab != "off":
                    d = v - np.array([base[s] for s in SEEDS])
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    flag = " <<<" if abs(d.mean()) > 2 * se else "    "
                    dtxt = f"{d.mean():+.3f} +/-{se:5.3f}{flag}"
                else:
                    dtxt = ""
                print(f"    {lab:>6}  {v.mean():6.3f} +/-{v.std(ddof=1):5.3f}  "
                      f"{k.mean():+7.3f}  {h.mean():6.2f} +/-{h.std(ddof=1):4.2f}  "
                      f"{b:5.2f}  {dtxt}")
                rows.append((lab, v.mean()))
            if rows:
                best = min(rows, key=lambda r: r[1])
                print(f"    best: lam={best[0]} at {best[1]:.3f}"
                      f"   (constant {c:.3f})")


if __name__ == "__main__":
    main()
