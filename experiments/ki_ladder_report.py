#!/usr/bin/env python
"""Every Ki ladder run in results/, side by side, with the plan's prediction.

stage2-ki-bindingdb-plan.md section 7 states the expected pattern outright:
"Expect A/B to win random and C-F to win the last two columns. That pattern
*is* the result." This prints the table that claim is settled on.

Rungs: A MSE, no conditions. B + (T, pH) as inputs. C + heteroscedastic sigma.
D + Tobit censored likelihood. E + Dixon-Webb pH layer.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

COLS = [
    ("ladder_random.json", "random (pan-enzyme)"),
    ("ladder_random_warmup.json", "random, warmup"),
    ("ladder_temperature.json", "T holdout"),
    ("ladder_pH.json", "pH holdout"),
    ("ladder_ca_random.json", "CA random"),
    ("ladder_ca_cold_iso.json", "CA cold isozyme"),
    ("ladder_ca_scaffold.json", "CA scaffold"),
]
RUNGS = ["A", "B", "C", "D", "E"]


def load(name):
    p = RES / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def cell(d, rung, key):
    if d is None or rung not in d.get("models", {}):
        return None
    return d["models"][rung].get(key)


present = [(n, lbl, load(n)) for n, lbl in COLS]
present = [(n, lbl, d) for n, lbl, d in present if d is not None]

for key, label, fmt in (("rmse", "RMSE (pKi)", "{:7.3f}"),
                        ("r2", "R2", "{:7.3f}"),
                        ("frac_within_1_log", "within 1 log", "{:7.1%}"),
                        ("ece", "ECE", "{:7.3f}"),
                        ("spearman_sigma_error", "spearman(sd,|err|)", "{:7.3f}")):
    print("=" * (22 + 9 * len(present)))
    print(label)
    print("=" * (22 + 9 * len(present)))
    head = f"{'rung':<6}" + "".join(f"{lbl[:8]:>9}" for _, lbl, _ in present)
    print(head)
    for rung in RUNGS:
        line = f"{rung:<6}"
        for _, _, d in present:
            v = cell(d, rung, key)
            line += (f"{'  -':>9}" if v is None or v != v
                     else fmt.format(v).rjust(9))
        print(line)
    print()

print("n / rows per column")
for n, lbl, d in present:
    anyr = next(iter(d["models"].values()))
    print(f"  {lbl:<22} n_test={anyr.get('n'):>7,}  n_rows={d.get('n_rows'):>7,}  "
          f"split={d['config'].get('split')}  epochs={d['config'].get('epochs')}  "
          f"warmup={d['config'].get('warmup', 'n/a')}")

print()
print("best rung per column, by RMSE")
for n, lbl, d in present:
    rs = [(v["rmse"], k) for k, v in d["models"].items()]
    best = min(rs)
    print(f"  {lbl:<22} {best[1]}  RMSE {best[0]:.3f}  "
          f"R2 {d['models'][best[1]]['r2']:+.3f}")
