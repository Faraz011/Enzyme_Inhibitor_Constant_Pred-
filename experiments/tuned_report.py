"""Read the tuned enzyme-split arms and ask whether the component is tunable.

Every number in sections 5.2, 5.3 and 5.4 came from `--no-tune`, i.e. GRID[0].
That was deliberate -- it keeps arms comparable -- but it means none of them
says what the component is worth once the configuration is chosen properly.
This reads the three tuned arms:

    offT    effect off,   6 candidates (GRID)
    on30T   effect on,    6 candidates (GRID), lam_enz pinned at 30
    onLT    effect on,   18 candidates (GRID x lam_enz in {10, 30, 100})

`on30T` exists because `onLT` has three times the selection budget, and a
wider search can win by fitting validation noise. Comparing the off arm with
`on30T` keeps the budget matched; `onLT` answers a different question.

That question is the sharp one. Section 5.4 picked lam_enz=30 by reading a
table of TEST scores, which is selection on the test set and not a result
anybody should rely on. `onLT` instead lets validation loss choose lam_enz --
and the validation rows of these splits contain almost none of the held-out
enzyme (0 of 176 on `enzyme_holdout`, 3 of 178 on `enzyme_fewshot`). So the
last column below reports what validation chose against what the test grid
says was best. Where they disagree, the component is not tunable by the
protocol we have, however good its best cell looks.

Usage:  python experiments/tuned_report.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("enzyme_holdout", "enzyme_fewshot")
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
SHORT = {"A_direct": "A", "B_direct_linkage": "B", "E_physics_dCp": "E"}
SEEDS = (0, 1, 2)
LAMS = (10, 30, 100)


def load(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def arms(split: str) -> list[tuple[str, dict]]:
    want = [
        ("off  untuned", ROOT / "results/parts_enz" / f"off_{split}.json"),
        ("off  tuned", ROOT / "results/parts_tuned" / f"offT_{split}.json"),
        ("on   untuned l30", ROOT / "results/parts_warm"
         / f"w300_zero_lam30_{split}.json"),
        ("on   tuned l30", ROOT / "results/parts_tuned" / f"on30T_{split}.json"),
        ("on   tuned l*", ROOT / "results/parts_tuned" / f"onLT_{split}.json"),
    ]
    return [(lab, p) for lab, path in want if (p := load(path)) is not None]


def rmse(p: dict, rung: str) -> dict[int, float]:
    return {r["seed"]: r["test"]["pkd"]["rmse"]
            for r in p["runs"] if r["rung"] == rung}


def mean_of(p: dict, rung: str, field: str) -> float:
    v = [r["test"]["pkd"][field] for r in p["runs"] if r["rung"] == rung]
    return float(np.mean(v)) if v else float("nan")


def cfg_str(p: dict, split: str, rung: str) -> str:
    c = p.get("chosen_config", {}).get(f"{split}|{rung}")
    if not c:
        return "GRID[0]"
    return " ".join(f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in c.items() if k != "val_loss")


def test_best_lam(split: str, rung: str) -> tuple[int, float] | None:
    """Which lam_enz section 5.4's test grid liked, in the same arm shape."""
    out = {}
    for lam in LAMS:
        p = load(ROOT / "results/parts_warm"
                 / f"w300_zero_lam{lam}_{split}.json")
        if p is not None:
            out[lam] = float(np.mean(list(rmse(p, rung).values())))
    if not out:
        return None
    k = min(out, key=out.get)
    return k, out[k]


def main() -> None:
    print(__doc__.split("Usage:")[0].strip())
    for split in SPLITS:
        got = arms(split)
        base = dict(got).get("off  tuned") or dict(got)["off  untuned"]
        print(f"\n{'=' * 84}\n{split}")
        for rung in RUNGS:
            c = mean_of(base, rung, "rmse_train_mean")
            print(f"\n  {rung}    carried-over constant {c:.3f}")
            print(f"    {'arm':<17} {'pKd RMSE':>15} {'skill':>7} "
                  f"{'vs off tuned':>14}   chosen")
            ref = rmse(base, rung)
            for lab, p in got:
                s = rmse(p, rung)
                if len(s) < len(SEEDS):
                    print(f"    {lab:<17}  incomplete ({len(s)}/3)")
                    continue
                v = np.array([s[k] for k in SEEDS])
                sk = mean_of(p, rung, "skill_vs_train_mean")
                if len(ref) == len(SEEDS) and lab != "off  tuned":
                    d = v - np.array([ref[k] for k in SEEDS])
                    se = d.std(ddof=1) / np.sqrt(len(d))
                    mark = "*" if abs(d.mean()) > 2 * se else " "
                    dtxt = f"{d.mean():+.3f} +/-{se:5.3f}{mark}"
                else:
                    dtxt = "   (reference)"
                print(f"    {lab:<17} {v.mean():6.3f} +/-{v.std(ddof=1):5.3f} "
                      f"{sk:+7.3f} {dtxt:>14}   {cfg_str(p, split, rung)}")
            tb = test_best_lam(split, rung)
            lt = dict(got).get("on   tuned l*")
            if tb and lt:
                chosen = (lt.get("chosen_config", {})
                          .get(f"{split}|{rung}", {}).get("lam_enz"))
                verdict = ("agrees" if chosen == tb[0]
                           else f"DISAGREES (test liked {tb[0]:g})")
                print(f"    lam_enz: validation chose {chosen:g} -> {verdict}")
    print("\n* marks a seed-paired delta larger than twice its SE over three "
          "seeds.\nskill is against the carried-over constant; positive beats "
          "doing nothing.")


if __name__ == "__main__":
    main()
