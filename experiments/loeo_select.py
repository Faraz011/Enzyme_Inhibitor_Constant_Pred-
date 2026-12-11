#!/usr/bin/env python
"""Leave-one-enzyme-out selection of `lam_enz`: one (family, donor) cell.

Section 5.5 measured that choosing `lam_enz` on validation loss picks the
penalty the test rows prefer in 1 of 6 cells, and section 5.6 measured that
carving a validation ENZYME in only lifts that to 2 of 6. Both protocols bet
the choice on a single enzyme -- the carved one, or none at all. This is the
alternative section 5.6 recommended instead of a third split variant:

    for each donor enzyme d, hold out the real target AND d, train, and
    score d; average over donors; the penalty with the best average wins.

Two things make a donor cell resemble the real cell rather than merely
resemble a holdout:

  * the real target leaves training too, so the model being judged has
    never seen CA IX, exactly as in the cell the penalty will be used in.
    Scoring is on the donor's rows alone, so no target label is ever read.
  * the donor is held out the same WAY the target is. In the holdout family
    the donor leaves entirely and its intercept is exactly 0; in the few-shot
    family the donor keeps the same compound-grouped 40% in training as the
    target does, so its intercept is fitted from a handful of rows. A penalty
    chosen on a zero intercept is not the penalty a fitted one wants, which
    is the whole reason the two families are selected separately.

The criterion is RMSE over the donor's constant baseline, not raw RMSE. The
donors' label spreads run 0.69-1.09 pKd; averaging raw RMSE would hand the
choice to the widest donor. The ratio is 1 - skill_vs_train_mean, scale-free
per donor, and is the quantity the project actually cares about: whether the
model beats the constant it could have carried over to an unseen enzyme.

One cell per process so the whole grid can run under `xargs -P`; the donor
split is built in-process and registered on the loaded data, since it is not
one of the ten splits `make_splits` defines.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import itc_data           # noqa: E402
import loeo               # noqa: E402
import train_itc          # noqa: E402

# The protocol itself lives in `src/loeo.py`, because `src/train_itc.py`
# uses it too via --select-lam-loeo: one definition, so the cells this
# script measures are bit-for-bit the cells the trainer selects on. What is
# left here is the CLI and the JSON, which `experiments/loeo_report.py`
# reads.
DONORS = loeo.DONORS
FAMILIES = {name: loeo.regime_of(name)
            for name in ("enzyme_holdout", "enzyme_fewshot")}
DONOR_RNG_OFFSET = loeo.DONOR_RNG_OFFSET
cyclic_val_enzyme = loeo.cyclic_val_enzyme


def donor_cell(data, family: str, donor: str, seed: int,
               val_enzyme: str | None = None) -> str:
    """Register the (family, donor) cell and return its split name."""
    return loeo.donor_cell(data, FAMILIES[family], donor, seed, val_enzyme)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data/processed/plbd_merged.parquet")
    ap.add_argument("--family", required=True, choices=sorted(FAMILIES))
    ap.add_argument("--donor", required=True, choices=DONORS)
    ap.add_argument("--lams", type=float, nargs="+", default=[10, 30, 100])
    ap.add_argument("--rungs", nargs="+",
                    default=["A_direct", "B_direct_linkage", "E_physics_dCp"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val-enzyme", default=None,
                    help="carve this third enzyme into validation; "
                         "'cyclic' picks the next donor in the list")
    a = ap.parse_args()

    ve = a.val_enzyme
    if ve == "cyclic":
        ve = cyclic_val_enzyme(a.donor)
    data = itc_data.load(a.data, seed=a.seed, verbose=False)
    split = donor_cell(data, a.family, a.donor, a.seed, ve)
    if ve:
        print(f"validation enzyme carved in: {ve!r}", flush=True)
    s = data.splits[split]
    print(f"{a.family} donor {a.donor!r}: train {int(s['train'].sum())} "
          f"val {int(s['val'].sum())} test {int(s['test'].sum())}", flush=True)

    runs = []
    t0 = time.time()
    for lam in a.lams:
        for rung in a.rungs:
            # GRID[0] plus the current defaults: the same configuration the
            # reference cells in results/parts_ve_ref ran, so a penalty this
            # picks is a penalty that table has a test score for.
            r = train_itc.train_one(data, rung, split, a.seed,
                                    epochs=a.epochs, **train_itc.GRID[0],
                                    enz_effect=True, lam_enz=lam)
            t = r["test"]["pkd"]
            runs.append(dict(
                family=a.family, donor=a.donor, lam=float(lam), rung=rung,
                seed=a.seed, n=t.get("n"), rmse=t.get("rmse"),
                rmse_const=t.get("rmse_train_mean"),
                skill=t.get("skill_vs_train_mean"), r2=t.get("r2"),
                val_enzyme=ve,
                val_loss=r["val_loss"], best_epoch=r["best_epoch"],
                n_seen=r["enz"].get("n_seen_in_train")))
            print(f"  lam {lam:5g} {rung:18s} rmse {t.get('rmse'):.3f} "
                  f"/ const {t.get('rmse_train_mean'):.3f} "
                  f"skill {t.get('skill_vs_train_mean'):+.3f} "
                  f"ep {r['best_epoch']}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(
        family=a.family, donor=a.donor, split=split, seed=a.seed,
        val_enzyme=ve,
        lams=[float(x) for x in a.lams], rungs=a.rungs,
        n_train=int(s["train"].sum()), n_val=int(s["val"].sum()),
        n_test=int(s["test"].sum()),
        stats=data.stats_for(split), runs=runs,
        seconds=round(time.time() - t0, 1)), indent=1), encoding="utf-8")
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
