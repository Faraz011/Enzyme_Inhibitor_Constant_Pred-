#!/usr/bin/env python
"""How much does BLAS thread count move a fit? (framework section 5.8)

The recommended enzyme-split run of section 5.7 was launched twice by
accident of a runner default: once at 4 threads per worker and once at 3,
with everything else identical -- same seed, same code, same cells, same
candidates. That makes 90 paired selection fits, which is a far better
measurement of the thread effect than the single cell section 5.8 quotes.

Paired on (regime, rung, donor, lam). `train_one` reseeds on entry, so the
initialisation and dropout masks are identical in both runs; the only
difference is the order in which float reductions happen.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                              encoding="utf-8",
                              errors="replace",
                              line_buffering=True)

PAIRS = (("results/parts_enzyme_loeo", 3),
         ("results/parts_enzyme_loeo_t4", 4))


def selections(folder: str) -> dict:
    """{(regime, rung, donor, lam): ratio} from a run's provenance."""
    out = {}
    for f in sorted((ROOT / folder).glob("loeo_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        for key, v in (d.get("lam_enz_loeo_selection") or {}).items():
            regime, rung = key.split("|")
            for donor, per in v["per_donor"].items():
                for lam, ratio in per.items():
                    out[(regime, rung, donor, float(lam))] = float(ratio)
    return out


def main() -> int:
    runs = {n: selections(f) for f, n in PAIRS}
    for n, sel in runs.items():
        print(f"  {n} threads: {len(sel)} selection fits")
    a, b = runs[3], runs[4]
    keys = sorted(set(a) & set(b))
    if not keys:
        print("no paired fits yet")
        return 1
    diff = [abs(a[k] - b[k]) for k in keys]
    rel = [abs(a[k] - b[k]) / b[k] for k in keys]
    print()
    print(f"{len(keys)} paired fits, |3 threads - 4 threads| in units of the")
    print("donor's own constant baseline:")
    print(f"  median {median(diff):.4f}   mean {mean(diff):.4f}   "
          f"max {max(diff):.4f}")
    print(f"  median relative {median(rel) * 100:.1f}%   "
          f"max relative {max(rel) * 100:.1f}%")
    for thr in (0.01, 0.05, 0.10, 0.25):
        n = sum(1 for d in diff if d > thr)
        print(f"  {n:3d} of {len(keys)} differ by more than {thr:.2f} "
              f"({n / len(keys) * 100:.0f}%)")
    print()
    print("the ten largest disagreements:")
    for k in sorted(keys, key=lambda k: -abs(a[k] - b[k]))[:10]:
        print(f"  {k[0]:8s} {k[1]:18s} {k[2]:8s} lam{k[3]:<5g} "
              f"3thr {a[k]:.4f}   4thr {b[k]:.4f}   "
              f"{a[k] - b[k]:+.4f}")
    # and the thing that actually matters: does the CHOICE change?
    print()
    flips = 0
    cells = sorted({(k[0], k[1]) for k in keys})
    for regime, rung in cells:
        lams = sorted({k[3] for k in keys
                       if k[0] == regime and k[1] == rung})
        donors = sorted({k[2] for k in keys
                         if k[0] == regime and k[1] == rung})
        pick = {}
        for name, tbl in (("3thr", a), ("4thr", b)):
            ratio = {l: mean(tbl[(regime, rung, d, l)] for d in donors)
                     for l in lams}
            pick[name] = min(ratio, key=ratio.get)
        same = pick["3thr"] == pick["4thr"]
        flips += int(not same)
        print(f"  {regime:8s} {rung:18s} 3thr picks lam{pick['3thr']:<5g} "
              f"4thr picks lam{pick['4thr']:<5g}"
              + ("" if same else "   FLIPPED"))
    print(f"  {flips} of {len(cells)} penalties flip on thread count "
          f"alone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
