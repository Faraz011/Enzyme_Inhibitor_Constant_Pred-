#!/usr/bin/env python
"""Read results/ca9_ki_curve.json and say where the enzyme offset starts paying.

`pooled` is N-independent, so the standard error of (sel - pooled) is exactly
the standard error of sel across repeats -- no extra bookkeeping needed.

A gain has to clear two separate bars, because with 30 repeats and a fixed
4,384-row test set the standard error gets small enough that a 0.002 gap is
"significant" while being physically meaningless:
  2 se    the gap is not sampling noise in the N rows drawn
  FLOOR   the gap is bigger than the run-to-run spread this pipeline shows
          from BLAS thread count alone (section 5.8: median |delta| RMSE
          0.047). A change smaller than that would not survive rerunning the
          trunk on different hardware, so it is not a finding.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

FLOOR = 0.047   # section 5.8 BLAS-thread noise floor, in log units


def main() -> int:
    src = ROOT / "results/ca9_ki_curve.json"
    d = json.loads(src.read_text(encoding="utf-8"))
    sd = d["test_sd"]
    out = []
    w = out.append

    w("CA IX on Ki: RMSE vs number of labelled CA IX rows")
    w("")
    w(f"  target {d['target']}   test rows {d['n_test']:,} (fixed at every N)"
      f"   label sd {sd:.3f}")
    w(f"  sampling pool {d['n_pool']:,} rows, ligands disjoint from test")
    w(f"  trunk train {d['n_trunk_train']:,} rows, CA IX absent"
      f"   lambda picked on {d['n_sel_pool']:,}/{d['n_sel_test']:,} CA XII rows")
    w(f"  repeats {d['repeats']} per N   lambda grid {d['lams']}")
    w("")
    w("  R2 below is against CA IX's own test variance. The trunk is trained")
    w("  once per arm; only the closed-form offset changes with N, so this is")
    w("  the no-fine-tuning case. 'gain' = pooled - sel, with sel's own se.")

    for arm in ("cold", "warm"):
        if arm not in d["arms"]:
            continue
        a = d["arms"][arm]
        p = a["pooled_rmse"]
        w("")
        w(f"  --- {arm} trunk "
          + ("(no enzyme effect in training)" if arm == "cold"
             else "(effect active on the other isozymes)")
          + f"   pooled RMSE {p:.3f}  R2 {1 - (p / sd) ** 2:+.3f}")
        w("")
        w("     N  lam30    sel  +-se   oracle  N-mean    sel R2    gain  verdict")
        w("    " + "-" * 76)
        first = None
        for n in d["n_grid"]:
            r = a["by_n"][str(n)]
            s = r["sel"]["rmse"]
            se = r["sel"]["se"]
            g = p - s
            if n == 0:
                v = "offset is exactly 0 at N=0"
            elif g > 2 * se and g > FLOOR:
                v = "real"
                first = first if first is not None else n
            elif g > 2 * se:
                v = f"below the {FLOOR:.3f} floor"
            elif g > 0:
                v = "within sampling noise"
            else:
                v = "hurts"
            nm = r["nmean"]["rmse"]
            w(f"  {n:>4}  {r['lam30']['rmse']:.3f}  {s:.3f} {se:.3f}"
              f"   {r['oracle_rep']['rmse']:.3f}  "
              + (f"{nm:.3f}" if nm == nm else "  -  ")
              + f"   {1 - (s / sd) ** 2:+.3f}  {g:+.3f}  {v}")
        a["first_real_n"] = first
        w("")
        w(f"    first N where the offset clears 2 se AND the {FLOOR:.3f} floor: "
          + (f"{first}" if first is not None else "never in this grid"))
        beats_nm = [n for n in d["n_grid"] if n
                    and a["by_n"][str(n)]["nmean"]["rmse"] > p]
        w(f"    pooled beats the N-mean baseline at N = "
          + (f"{min(beats_nm)}..{max(beats_nm)} (all of them)"
             if len(beats_nm) == len([x for x in d['n_grid'] if x])
             else str(beats_nm)))
        sl = {n: a["by_n"][str(n)]["sel_lam"]["mode"] for n in d["n_grid"] if n}
        w("    lambda picked on CA XII: "
          + ", ".join(f"N={n}:{v:g}" for n, v in sl.items()))
        full = a["by_n"][str(d["n_grid"][-1])]
        w(f"    best the offset ever buys, at every row in the pool: "
          f"{p - full['oracle_rep']['rmse']:+.3f} "
          f"({'above' if p - full['oracle_rep']['rmse'] > FLOOR else 'below'}"
          f" the {FLOOR:.3f} floor)")
        gaps = [(a["by_n"][str(n)]["sel"]["rmse"]
                 - a["by_n"][str(n)]["oracle_rep"]["rmse"])
                for n in d["n_grid"] if n]
        w(f"    cost of not knowing lambda (sel - oracle): "
          f"mean {sum(gaps) / len(gaps):+.3f}, worst {max(gaps):+.3f}")

    cold, warm = d["arms"].get("cold"), d["arms"].get("warm")
    if cold and warm:
        w("")
        w("  --- cold vs warm trunk")
        w(f"    pooled: cold {cold['pooled_rmse']:.3f}  "
          f"warm {warm['pooled_rmse']:.3f}  "
          f"({cold['pooled_rmse'] - warm['pooled_rmse']:+.3f} for warm)")
        for n in (0, 10, 100, d["n_grid"][-1]):
            c = cold["by_n"][str(n)]["sel"]["rmse"]
            m = warm["by_n"][str(n)]["sel"]["rmse"]
            w(f"    N={n:<5} cold {c:.3f}  warm {m:.3f}  {c - m:+.3f}")

    txt = "\n".join(out) + "\n"
    (ROOT / "results/ca9_ki_curve_report.log").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
