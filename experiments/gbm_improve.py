#!/usr/bin/env python
"""Three evidence-backed changes to the tree, measured against our own baseline.

§12.5 found a HistGradientBoosting tree beats our network by 0.174 on identical
rows, and §13.1 found the 423-column protein block carries ONLY enzyme identity
(permuting it across sequences costs 0.0004). Those two facts together imply a
specific change that the tabular literature independently ranks first:

  1. REPLACE the whole protein block with a 1-column out-of-fold target
     encoding of the enzyme plus a count column. If 423 columns encode a
     ~2,800-level key, 421 of them are redundant, and Grinsztajn et al. (2022)
     measured that uninformative columns hurt an MLP far more than a tree while
     "GBT accuracy is not much affected by removing up to half of the features".
     Pargent et al. (2022) rank regularized target encoding first for gradient
     boosting among 12 strategies on 24 datasets -- though they publish no
     effect size, so the DIRECTION is supported and the magnitude is not.

     The shrinkage used here is the same James-Stein form as §10/§11:
         te_t = (n_t * mean_t + lam * global_mean) / (n_t + lam)
     which is exactly 0 extra information for an enzyme with no training rows.

  2. LEARNING RATE. Probst et al. (2019) measure eta as the most tunable
     parameter of any in xgboost, with an optimal default of 0.018 against a
     package default of 0.3. Ours is 0.06.

  3. COLUMN SUBSAMPLING AND L2. Our max_features=1.0 sits above the 95th
     percentile of both colsample axes in that study, and the useful l2 range
     runs to ~30. min_samples_leaf=10 never binds globally at 95k rows and 127
     leaves (~750 rows per leaf) but our per-enzyme MEDIAN is 10 rows, so a
     single leaf can memorise one rare enzyme.

Leakage discipline, which is the whole game for target encoding: the encoder is
fit on TRAIN ONLY, each train row is encoded by the fold model that did not see
it, val/test are encoded by one encoder fit on all of train, and the reported
number is test while every choice is made on val.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables, load_protein_embeddings   # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor   # noqa: E402


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def target_encode(key, y, tr, qs, lam, folds=5, seed=0):
    """Out-of-fold shrunk target encoding of `key`, fit on `tr` only.

    Returns (tr_enc, [q_enc for q in qs], tr_cnt, [q_cnt ...]). A key unseen in
    the fitting rows falls back to the global mean, i.e. contributes nothing --
    the n_t=0 case of the shrinkage, not a NaN to be imputed later.
    """
    gm = float(y[tr].mean())
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, folds, size=len(tr))
    tr_enc = np.full(len(tr), gm, np.float32)
    tr_cnt = np.zeros(len(tr), np.float32)
    for f in range(folds):
        fit = tr[fold != f]
        out = np.flatnonzero(fold == f)
        s = pd.Series(y[fit]).groupby(key[fit]).agg(["sum", "count"])
        enc = ((s["sum"] + lam * gm) / (s["count"] + lam)).to_dict()
        cnt = s["count"].to_dict()
        tr_enc[out] = [enc.get(k, gm) for k in key[tr[out]]]
        tr_cnt[out] = [cnt.get(k, 0) for k in key[tr[out]]]
    s = pd.Series(y[tr]).groupby(key[tr]).agg(["sum", "count"])
    enc = ((s["sum"] + lam * gm) / (s["count"] + lam)).to_dict()
    cnt = s["count"].to_dict()
    q_enc = [np.array([enc.get(k, gm) for k in key[q]], np.float32) for q in qs]
    q_cnt = [np.array([cnt.get(k, 0) for k in key[q]], np.float32) for q in qs]
    return tr_enc, q_enc, tr_cnt, q_cnt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--split", default="split_random")
    ap.add_argument("--split-file", type=Path, default=None)
    ap.add_argument("--protein-emb", type=Path, default=None)
    ap.add_argument("--te-lam", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results/gbm_improve.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated", "replicate_mask",
            "multi_mask", "pair_id"]
    if a.split not in cols:
        cols.append(a.split)
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet", columns=cols)
    if a.split_file:
        fold = json.loads(a.split_file.read_text(encoding="utf-8"))
        df = df[df.sequence.isin(fold.keys())].reset_index(drop=True)
        df[a.split] = df.sequence.map(fold)
    df = df[df[a.split].notna()].reset_index(drop=True)
    if len(df) > a.rows:
        keep = np.random.default_rng(a.seed).choice(len(df), a.rows, replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    df, _ = T.collapse_propagated(df)
    sp = df[a.split]
    tr = np.flatnonzero(sp.eq("train").to_numpy())
    va = np.flatnonzero(sp.eq("val").to_numpy())
    te = np.flatnonzero(sp.eq("test").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    if a.protein_emb:
        seq_tab, seq_idx = load_protein_embeddings(a.protein_emb, df.sequence)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y = b.y
    sd_te = float(np.std(y[te]))
    key = df.sequence.to_numpy()
    print(f"  train {len(tr):,}  val {len(va):,}  test {len(te):,}"
          f"   test sd {sd_te:.4f}", flush=True)

    lig = lig_tab.astype(np.float32)
    cond = np.stack([df.T_K.to_numpy(np.float32),
                     df.pH.to_numpy(np.float32)], 1)
    prot = seq_tab.astype(np.float32)

    def X_full(rows):
        return np.hstack([prot[b.p_rows[rows]], lig[b.l_rows[rows]], cond[rows]])

    tre, (vae, tee), trc, (vac, tec) = target_encode(
        key, y, tr, [va, te], a.te_lam, seed=a.seed)
    print(f"  target encoding (lam={a.te_lam:g}): "
          f"{len(np.unique(key[tr])):,} enzymes in train, "
          f"{100*np.mean(vac == 0):.1f}% of val rows unseen", flush=True)

    def X_te(rows, enc, cnt):
        return np.hstack([enc[:, None], np.log1p(cnt)[:, None],
                          lig[b.l_rows[rows]], cond[rows]])

    res = {"test_sd": sd_te, "te_lam": a.te_lam, "arms": {}}

    def run(name, Xtr, Xva, Xte, **kw):
        p = dict(max_iter=1000, learning_rate=0.06, max_leaf_nodes=127,
                 min_samples_leaf=10, l2_regularization=1.0,
                 early_stopping=True, validation_fraction=0.1,
                 n_iter_no_change=30, random_state=a.seed)
        p.update(kw)
        g = HistGradientBoostingRegressor(**p)
        g.fit(Xtr, y[tr])
        v, t = rmse(g.predict(Xva), y[va]), rmse(g.predict(Xte), y[te])
        res["arms"][name] = dict(val=v, test=t, r2=1 - (t / sd_te) ** 2,
                                 n_iter=int(g.n_iter_), n_features=Xtr.shape[1],
                                 params={k: v2 for k, v2 in kw.items()})
        print(f"  {name:<42} val {v:.4f}  test {t:.4f}  R2 {1-(t/sd_te)**2:+.4f}"
              f"   [{g.n_iter_} iters, {Xtr.shape[1]} feat]", flush=True)
        return v

    Ftr, Fva, Fte = X_full(tr), X_full(va), X_full(te)
    run("1 baseline (full protein block)", Ftr, Fva, Fte)
    del Ftr, Fva, Fte

    Ttr = X_te(tr, tre, trc)
    Tva, Tte = X_te(va, vae, vac), X_te(te, tee, tec)
    run("2 target encoding replaces protein", Ttr, Tva, Tte)
    run("3 + slow lr (0.02, 5000 iters)", Ttr, Tva, Tte,
        learning_rate=0.02, max_iter=5000, n_iter_no_change=50)

    best, bestkw = None, None
    for mf in (0.4, 0.7):
        for l2 in (1.0, 10.0, 30.0):
            for msl in (20, 60):
                kw = dict(learning_rate=0.02, max_iter=5000,
                          n_iter_no_change=50, max_features=mf,
                          l2_regularization=l2, min_samples_leaf=msl)
                v = run(f"4 mf={mf} l2={l2:g} msl={msl}", Ttr, Tva, Tte, **kw)
                if best is None or v < best:
                    best, bestkw = v, kw
    res["chosen"] = bestkw
    print(f"\n  best on val: {bestkw}", flush=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
