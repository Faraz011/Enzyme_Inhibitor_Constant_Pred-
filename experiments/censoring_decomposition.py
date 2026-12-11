#!/usr/bin/env python
"""How much of our pan-enzyme RMSE is censoring thresholds scored as points?

The label audit established that 14.46% of the 20,475 test rows are censoring
bounds (">10 uM" -> pKi 5.000), that they carry 21.79% of the test sum of
squares, and that a bound sits rms 1.30 pKi from a real measurement of the same
pair. What it could NOT establish is their share of our 1.0112 RMSE, because no
run saves per-row test predictions. This run saves them.

Three scores on the same trained model:

  all          every test row, pKi-as-written -- reproduces the published number
  uncensored   the 85.5% of rows that are real measurements
  bound-aware  censored rows scored one-sided: a ">" bound asserts only that
               the true pKi is BELOW the threshold, so a prediction already on
               the correct side contributes zero error, not (pred - threshold)^2

`bound-aware` is the honest score for data containing inequalities, and it is
what a competitor whose dataset has no bounds is implicitly being compared
against. If the three agree, censoring is not our problem and the gap is model
quality. If `uncensored` is much better than `all`, part of the deficit is an
artefact of scoring inequalities as equalities.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables                      # noqa: E402
from model import KiModel                               # noqa: E402


def score(mu, y, name):
    e = mu - y
    return dict(name=name, n=int(len(y)), rmse=float(np.sqrt(np.mean(e ** 2))),
                sd=float(np.std(y)),
                r2=float(1 - np.mean(e ** 2) / np.var(y)),
                mae=float(np.mean(np.abs(e))),
                within1=float(np.mean(np.abs(e) <= 1.0)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/censoring_decomposition.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "split_random", "value_propagated",
            "replicate_mask", "multi_mask", "pair_id"]
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet", columns=cols)
    df = df[df.split_random.notna()]
    df, nprop = T.collapse_propagated(df)
    if len(df) > a.rows:                       # train.py:273 does exactly this
        df = df.sample(a.rows, random_state=a.seed)
    df = df.reset_index(drop=True)
    sp = df.split_random
    tr = np.flatnonzero(sp.eq("train").to_numpy())
    va = np.flatnonzero(sp.eq("val").to_numpy())
    te = np.flatnonzero(sp.eq("test").to_numpy())
    print(f"  rows {len(df):,}  train {len(tr):,} val {len(va):,} "
          f"test {len(te):,}   (collapse dropped {nprop:,})", flush=True)

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)

    cfg = T.LADDER["A"]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    m = KiModel(seq_tab.shape[1], lig_tab.shape[1],
                use_conditions=cfg["use_conditions"],
                heteroscedastic=cfg["heteroscedastic"],
                use_pH_layer=cfg["use_pH_layer"])
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, best_state = float("inf"), None
    for ep in range(a.epochs):
        trl = T.run_epoch(m, b, tr, cfg, opt, rng=rng)
        val = T.run_epoch(m, b, va, cfg, None)
        if val < best:
            best, best_state = val, {k: v.clone()
                                     for k, v in m.state_dict().items()}
        sched.step()
        print(f"    epoch {ep:2d}  train {trl:8.4f}  val {val:8.4f}"
              f"{'  *' if val == best else ''}", flush=True)
    m.load_state_dict(best_state)

    mu, _ = T.predict(m, b, te)
    y = b.y[te]
    cd = df.censor_dir.to_numpy()[te].astype(int)
    cen = df.censored.to_numpy()[te].astype(bool) & (cd != 0)
    np.savez_compressed(ROOT / "results/test_predictions_random.npz",
                        mu=mu, y=y, censor_dir=cd, censored=cen)

    rows = [score(mu, y, "all rows, pKi as written"),
            score(mu[~cen], y[~cen], "uncensored only"),
            score(mu[cen], y[cen], "censored only")]

    # bound-aware: a ">" bound (dir -1) means true pKi <= threshold, so a
    # prediction below it is consistent and contributes no error.
    e = mu - y
    ba = e.copy()
    ba[cen & (cd == -1)] = np.maximum(e[cen & (cd == -1)], 0.0)
    ba[cen & (cd == +1)] = np.minimum(e[cen & (cd == +1)], 0.0)
    rows.append(dict(name="bound-aware (one-sided on censored)",
                     n=int(len(y)), rmse=float(np.sqrt(np.mean(ba ** 2))),
                     sd=float(np.std(y)),
                     r2=float(1 - np.mean(ba ** 2) / np.var(y)),
                     mae=float(np.mean(np.abs(ba))),
                     within1=float(np.mean(np.abs(ba) <= 1.0))))

    mse_all = float(np.mean(e ** 2))
    share = float(np.sum(e[cen] ** 2) / np.sum(e ** 2))
    cons = float(np.mean((e[cen & (cd == -1)] <= 0))) if (cen & (cd == -1)).any() else float("nan")

    print("\n  score                                 n      RMSE     R2"
          "     MAE   <=1log")
    print("  " + "-" * 70)
    for r in rows:
        print(f"  {r['name']:<34} {r['n']:>6}  {r['rmse']:7.4f} "
              f"{r['r2']:+7.4f} {r['mae']:7.4f}  {100*r['within1']:5.1f}%")
    print(f"\n  censored rows are {100*cen.mean():.2f}% of test rows "
          f"and {100*share:.2f}% of the squared error")
    print(f"  of the '>' bounds, {100*cons:.1f}% already predicted below the "
          f"threshold (consistent)")
    print(f"  cost of scoring bounds as points: "
          f"{rows[0]['rmse'] - rows[3]['rmse']:+.4f} RMSE")

    out = dict(scores=rows, mse_all=mse_all, censored_frac=float(cen.mean()),
               censored_sse_share=share, consistent_frac_gt=cons,
               epochs=a.epochs, val_loss=float(best))
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
