#!/usr/bin/env python
"""Did component 3 close the cold-isozyme gap on Ki?

lam_enz is chosen by VALIDATION loss (the carved isozyme CA XII), never by the
CA IX test score. The selected row is the only one that counts as a result;
the others are printed so the selection is auditable and so it is visible
whether validation picked the penalty the test rows preferred -- the same
question section 5.6 asked on PLBD, where it got the answer wrong 4 times in 6.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
LAMS = [10, 30, 100]


def load(name):
    p = RES / name
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    m = d["models"].get("A")
    return None if m is None else m


for tag, label in (("cold_iso", "CA IX held out entirely (0 training rows)"),
                   ("fewshot_iso", "CA IX with a compound-grouped 40% in train")):
    print("=" * 96)
    print(f"{label}")
    print("=" * 96)
    off = load(f"enz_{tag}_off.json")
    if off is None:
        print("  baseline missing\n")
        continue
    rows = [("off", off)] + [(f"lam {l}", load(f"enz_{tag}_lam{l}.json"))
                             for l in LAMS]
    rows = [(k, v) for k, v in rows if v is not None]

    print(f"  {'setting':<10} {'val_loss':>9} {'RMSE':>7} {'R2':>7} "
          f"{'<1log':>7} {'spearman':>9} {'b_sd':>7} {'seen':>9}")
    for k, v in rows:
        e = v.get("enz", {})
        seen = (f"{e.get('n_seen_in_train', 0)}/{e.get('n_enz', 0)}"
                if e.get("n_enz") else "-")
        bsd = e.get("b_sd")
        sp = v.get("spearman_sigma_error")
        print(f"  {k:<10} {v['val_loss']:9.4f} {v['rmse']:7.3f} {v['r2']:+7.3f} "
              f"{v['frac_within_1_log']:7.1%} "
              f"{'      n/a' if sp is None or sp != sp else f'{sp:9.3f}'} "
              f"{'      -' if bsd is None else f'{bsd:7.3f}'} {seen:>9}")

    cand = [(k, v) for k, v in rows if k != "off"]
    if cand:
        pick = min(cand, key=lambda kv: kv[1]["val_loss"])
        best_test = min(cand, key=lambda kv: kv[1]["rmse"])
        d_rmse = pick[1]["rmse"] - off["rmse"]
        d_r2 = pick[1]["r2"] - off["r2"]
        print()
        print(f"  validation picked {pick[0]}  ->  RMSE {pick[1]['rmse']:.3f} "
              f"({d_rmse:+.3f} vs baseline)   R2 {pick[1]['r2']:+.3f} "
              f"({d_r2:+.3f})")
        print(f"  {'HELPS' if d_rmse < 0 else 'DOES NOT HELP'}: "
              f"baseline RMSE {off['rmse']:.3f} -> {pick[1]['rmse']:.3f}")
        if best_test[0] != pick[0]:
            print(f"  note: the test rows preferred {best_test[0]} "
                  f"(RMSE {best_test[1]['rmse']:.3f}); validation did not pick "
                  f"it, which is the selection-regime problem, not a result")
    print()
