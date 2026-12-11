#!/usr/bin/env python
"""Can a gradient-boosted tree beat our neural net on our own features?

The literature audit surfaced the uncomfortable fact: on the published
BindingDB-Ki benchmark (144,525 pairs, pKi labels, random pair split -- the
same protocol family as ours), a plain Random Forest reaches RMSE 0.970 and
Ada-kNN-DTA reaches 0.735, while we report 1.011. That makes the model-class
question urgent and cheap to settle.

This trains classical regressors on EXACTLY the features, rows and split the
neural net gets -- same parquet, same collapse, same rng subsample, same split
column -- so the only thing that varies is the learner. Interpretation:

  GBM >= NN   our features are fine and the NN is badly fit. An optimisation
              problem, fixable without touching the architecture.
  GBM <  NN   the NN is extracting something trees cannot, and the deficit is
              in the representation or the data, not the fitting.

Ridge is included as the floor: a linear model on Morgan bits is the oldest
QSAR baseline there is, and anything that cannot beat it is not learning.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables, load_protein_embeddings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="split_random",
                    help="split_random | split_cold_target | split_scaffold. "
                         "On split_random 99.4%% of test rows already have a "
                         "train-seen sequence, so a protein representation can "
                         "succeed there on identity alone; split_cold_target "
                         "is where biochemical content has to do the work.")
    ap.add_argument("--split-file", type=Path, default=None,
                    help="JSON {sequence: fold} from "
                         "experiments/build_identity_split.py. Overrides "
                         "--split, and is the only honest cold-target option: "
                         "KI_DATA_SURVEY 13.3 measured split_cold_target "
                         "leaking near-duplicates across folds.")
    ap.add_argument("--protein-emb", type=Path, default=None,
                    help="dir of cached pLM embeddings from src/encoders.py")
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/classical_baseline.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated",
            "replicate_mask", "multi_mask", "pair_id"]
    if a.split not in cols:
        cols.append(a.split)
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet", columns=cols)
    if a.split_file:
        import json as _json
        fold = _json.loads(a.split_file.read_text(encoding="utf-8"))
        df = df[df.sequence.isin(fold.keys())].reset_index(drop=True)
        df[a.split] = df.sequence.map(fold)
    df = df[df[a.split].notna()].reset_index(drop=True)
    if len(df) > a.rows:                 # identical to experiments/protein_ablation.py
        keep = np.random.default_rng(a.seed).choice(len(df), a.rows,
                                                    replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    df, _ = T.collapse_propagated(df)
    sp = df[a.split]
    tr = np.flatnonzero(sp.eq("train").to_numpy())
    te = np.flatnonzero(sp.eq("test").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    if a.protein_emb:
        seq_tab, seq_idx = load_protein_embeddings(a.protein_emb, df.sequence)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y = b.y

    def design(rows):
        return np.hstack([
            seq_tab[b.p_rows[rows]].astype(np.float32),
            lig_tab[b.l_rows[rows]].astype(np.float32),
            df.T_K.to_numpy(np.float32)[rows, None],
            df.pH.to_numpy(np.float32)[rows, None],
        ])

    Xtr, Xte = design(tr), design(te)
    ytr, yte = y[tr], y[te]
    sd = float(np.std(yte))
    print(f"  train {Xtr.shape}  test {Xte.shape}   test sd {sd:.4f}",
          flush=True)

    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge

    res = {}

    def run(name, fit):
        t0 = time.time()
        p = fit()
        r = float(np.sqrt(np.mean((p - yte) ** 2)))
        res[name] = dict(rmse=r, r2=float(1 - (r / sd) ** 2),
                         mae=float(np.mean(np.abs(p - yte))),
                         within1=float(np.mean(np.abs(p - yte) <= 1.0)),
                         secs=round(time.time() - t0, 1))
        print(f"  {name:<34} RMSE {r:.4f}   R2 {res[name]['r2']:+.4f}"
              f"   <=1log {100*res[name]['within1']:.1f}%"
              f"   ({res[name]['secs']}s)", flush=True)

    run("train-mean constant",
        lambda: np.full_like(yte, ytr.mean()))
    run("Ridge (alpha=1)",
        lambda: Ridge(alpha=1.0).fit(Xtr, ytr).predict(Xte))
    run("HistGradientBoosting (300 it)",
        lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.1, max_leaf_nodes=63,
            early_stopping=True, validation_fraction=0.1,
            random_state=a.seed).fit(Xtr, ytr).predict(Xte))
    run("HistGradientBoosting (1000 it)",
        lambda: HistGradientBoostingRegressor(
            max_iter=1000, learning_rate=0.06, max_leaf_nodes=127,
            min_samples_leaf=10, l2_regularization=1.0,
            early_stopping=True, validation_fraction=0.1, n_iter_no_change=30,
            random_state=a.seed).fit(Xtr, ytr).predict(Xte))

    out = dict(rows=int(len(df)), n_train=int(len(tr)), n_test=int(len(te)),
               protein=str(a.protein_emb) if a.protein_emb else "handcrafted",
               split=(str(a.split_file) if a.split_file else a.split),
               test_sd=sd, d=int(Xtr.shape[1]), models=res,
               note="same rows/features/split as experiments/protein_ablation.py")
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
