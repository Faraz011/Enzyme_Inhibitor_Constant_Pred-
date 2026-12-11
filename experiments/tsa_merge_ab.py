"""Does merging the TSA affinity table help, on an identical test set?

PLBD's experiment_tsa holds 9,000 thermal-shift affinity measurements over
729 compounds, against experiment_itc's 1,217 rows over 199. TSA records no
enthalpy, so it feeds the affinity target and the encoder only. It also reads
+0.301 pKd tighter than ITC (sd 0.591 over the 608 cells measured both ways),
so the model carries a technique offset and the loss down-weights those rows
by their own precision.

The comparison is only meaningful if the test set does not move, so this
script ASSERTS that the ITC-only and merged datasets select the same test
rows before reporting anything. That is what make_splits guarantees: splits
are rules evaluated on every row, test takes only the ITC rows a rule selects,
and auxiliary rows that a rule selects are used by neither side.

  .venv/Scripts/python.exe experiments/tsa_merge_ab.py \
      --merged data/processed/plbd_merged.parquet \
      --splits cold_compound random_pair --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import itc_data                      # noqa: E402
from train_itc import train_one      # noqa: E402


def ids(data) -> dict:
    c = "exp_id" if "exp_id" in data.df.columns else "itc_id"
    return {name: set(data.df[c][s["test"]].astype(str))
            for name, s in data.splits.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", type=Path, required=True)
    ap.add_argument("--baseline", type=Path,
                    default=ROOT / "data" / "processed" / "plbd_itc.parquet")
    ap.add_argument("--rungs", nargs="+",
                    default=["A_direct", "D_physics_learned"])
    ap.add_argument("--splits", nargs="+", default=["cold_compound"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--w-aux", type=float, default=None,
                    help="override the precision weight on auxiliary rows")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "tsa_merge_ab.json")
    a = ap.parse_args()

    print("loading ITC-only ...")
    base = itc_data.load(a.baseline, verbose=False)
    print("loading merged  ...")
    merged = itc_data.load(a.merged, verbose=True)

    n_aux = int(merged.m_aux.sum())
    print(f"\nITC-only {base.n:,} rows   merged {merged.n:,} rows "
          f"({n_aux:,} auxiliary)")
    if n_aux == 0:
        raise SystemExit("merged dataset carries no auxiliary rows")

    # The comparison is void if the test sets differ.
    ib, im = ids(base), ids(merged)
    for name in a.splits:
        if ib[name] != im[name]:
            raise SystemExit(
                f"test set for {name} MOVED: ITC-only {len(ib[name])} rows, "
                f"merged {len(im[name])}, "
                f"symmetric difference {len(ib[name] ^ im[name])}")
        print(f"  test set {name:16s} {len(ib[name]):4d} rows, identical")

    rows = []
    for split in a.splits:
        for rung in a.rungs:
            for tag, data, kw in (("itc", base, {}),
                                  ("merged", merged, {"w_aux": a.w_aux})):
                for seed in a.seeds:
                    r = train_one(data, rung, split, seed,
                                  epochs=a.epochs, verbose=False, **kw)
                    t = r["test"]["pkd"]
                    rows.append(dict(split=split, rung=rung, set=tag,
                                     seed=seed, rmse=t["rmse"], r2=t["r2"],
                                     bias=t["bias"], mae=t["mae"],
                                     spearman=t["spearman"],
                                     skill=t["skill_vs_train_mean"]))
                    print(f"  {split:15s} {rung:18s} {tag:6s} seed {seed}  "
                          f"RMSE {t['rmse']:.3f}  bias {t['bias']:+.3f}  "
                          f"rho {t['spearman']:.3f}")

    print("\n" + "=" * 74)
    print(f"{'split':15s} {'rung':18s} {'ITC-only':>16s} {'merged':>16s} "
          f"{'delta':>7s}")
    print("=" * 74)
    summary = []
    for split in a.splits:
        for rung in a.rungs:
            def pick(tag):
                return np.array([r["rmse"] for r in rows
                                 if r["split"] == split and r["rung"] == rung
                                 and r["set"] == tag])
            b, m = pick("itc"), pick("merged")
            d = m.mean() - b.mean()
            bi = np.mean([r["bias"] for r in rows if r["split"] == split
                          and r["rung"] == rung and r["set"] == "itc"])
            bm = np.mean([r["bias"] for r in rows if r["split"] == split
                          and r["rung"] == rung and r["set"] == "merged"])
            print(f"{split:15s} {rung:18s} {b.mean():7.3f} +/-{b.std():5.3f} "
                  f"{m.mean():7.3f} +/-{m.std():5.3f} {d:+7.3f}  "
                  f"bias {bi:+.3f} -> {bm:+.3f}")
            summary.append(dict(split=split, rung=rung,
                                itc_rmse=float(b.mean()),
                                itc_sd=float(b.std()),
                                merged_rmse=float(m.mean()),
                                merged_sd=float(m.std()), delta=float(d)))
    print("=" * 74)
    print("negative delta = merging TSA helped")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(
        dict(n_itc=base.n, n_merged=merged.n, n_aux=n_aux,
             seeds=a.seeds, epochs=a.epochs, w_aux=a.w_aux,
             runs=rows, summary=summary), indent=2), encoding="utf-8")
    print(f"  -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
