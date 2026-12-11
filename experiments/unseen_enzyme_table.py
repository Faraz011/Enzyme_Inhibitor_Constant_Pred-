"""What actually happens on a genuinely unseen enzyme.

Five real trials: each donor enzyme is held out of training entirely (together
with the real target CA IX), the model is trained, and the donor alone is
scored. `holdout` gives the model zero rows for that enzyme. `fewshot` gives it the
compound-grouped 40% the target would get -- but the donors are data-rich
(929-1,202 rows each), so that slice is 92-182 rows, NOT a handful. For the
genuinely-few-rows regime (2-21 labelled rows) the only evidence is the CA IX
adaptation curve in results/ca9_curve.json; see experiments/best_metrics.py.

The baseline `rmse_const` is the RMSE of predicting the TRAINING mean on that
enzyme's rows: the constant you would carry over when you have nothing else.
That is the number to beat, and `skill` is how much of its squared error the
model removes. Carved arm only (results/parts_loeo_ve), the one section 5.7
recommends and the trainer now defaults to.
"""
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
DONORS = ("CA II", "CA XIII", "CA XII", "CA VII", "CA I")
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")

sel = json.loads((RES / "enzyme_loeo.json").read_text(encoding="utf-8"))
chosen = {k: v["lam_enz"] for k, v in sel["lam_enz_loeo_selection"].items()}

parts = {}
for p in sorted((RES / "parts_loeo_ve").glob("*.json")):
    d = json.loads(p.read_text(encoding="utf-8"))
    parts[(d["family"], d["donor"])] = d

ROWS = json.loads((RES / "unseen_enzyme_rows.json").read_text(encoding="utf-8"))

for family, regime, label in (("enzyme_holdout", "holdout", "ZERO training rows for the new enzyme"),
                              ("enzyme_fewshot", "fewshot", "92-182 training rows for the new enzyme")):
    print("=" * 104)
    print(f"{family}  --  {label}")
    print("=" * 104)
    for rung in RUNGS:
        lam = chosen[f"{regime}|{rung}"]
        print(f"  {rung}   lam_enz = {lam:g}  (chosen by carved LOEO, section 5.7)")
        print(f"    {'unseen enzyme':<14} {'its rows':>9} {'scored':>7} "
              f"{'RMSE':>6} {'constant':>9} {'skill':>7} {'R2':>7}  verdict")
        rs, beat = [], 0
        for donor in DONORS:
            d = parts.get((family, donor))
            if d is None:
                print(f"    {donor:<14} (missing)")
                continue
            r = next((x for x in d["runs"]
                      if x["rung"] == rung and x["lam"] == lam), None)
            if r is None:
                print(f"    {donor:<14} (no cell at lam {lam:g})")
                continue
            rs.append(r)
            ok = r["rmse"] < r["rmse_const"]
            beat += ok
            own = ROWS[f"{regime}|{donor}"]["rows_in_train"]
            print(f"    {donor:<14} {own:9d} {r['n']:7d} {r['rmse']:6.3f} "
                  f"{r['rmse_const']:9.3f} {r['skill']:+7.3f} {r['r2']:+7.3f}  "
                  f"{'beats the constant' if ok else 'WORSE than the constant'}")
        if rs:
            n = len(rs)
            print(f"    {'mean':<14} {'':>9} {'':>7} {sum(x['rmse'] for x in rs) / n:6.3f} "
                  f"{sum(x['rmse_const'] for x in rs) / n:9.3f} "
                  f"{sum(x['skill'] for x in rs) / n:+7.3f} "
                  f"{sum(x['r2'] for x in rs) / n:+7.3f}  "
                  f"{beat} of {n} enzymes beat it")
        print()
