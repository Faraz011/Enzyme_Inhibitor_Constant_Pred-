#!/usr/bin/env python
"""How much of our R2 is corpus signal rather than chemistry?

§13.2 measured that predicting a test row from the mean pKi of the most similar
training enzyme gives R2 -0.217 -- worse than the global mean. The reading was
that a target's mean pKi reflects WHICH ligand series were assayed against it
rather than the enzyme's intrinsic affinity. The literature supports that
reading and sharpens it: between-assay spread (0.83) exceeds within-assay-
category spread (0.66), so the stable offset lives at the ASSAY/PUBLICATION
level, not the target level. Blevins & Quigley go further and show a model given
only a protein identifier and an author-identity vector -- no molecular
descriptors at all -- matches a structure-based activity model (AUROC 0.652 vs
0.656).

So this script fits models that are given NO LIGAND STRUCTURE and sees how far
they get. If publication identity alone recovers much of our R2 0.575, then a
large part of what looks like learned chemistry is a lookup of which paper a
measurement came from, and every gain measured on a random split is suspect.

It also measures the mechanism directly: what fraction of test rows come from a
publication that also appears in training. On a random row split that fraction
is high by construction, which is the point.

Every encoding is out-of-fold within train, fit on train only, applied to
val/test by a single encoder fit on all of train. The reported number is test.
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
from features import build_tables                      # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor   # noqa: E402


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def oof_encode(key, y, tr, qs, lam, folds=5, seed=0):
    """Shrunk out-of-fold target encoding; returns (tr_enc, tr_cnt, per-query)."""
    gm = float(y[tr].mean())
    fold = np.random.default_rng(seed).integers(0, folds, size=len(tr))
    e = np.full(len(tr), gm, np.float32)
    c = np.zeros(len(tr), np.float32)
    for f in range(folds):
        fit, out = tr[fold != f], np.flatnonzero(fold == f)
        s = pd.Series(y[fit]).groupby(key[fit]).agg(["sum", "count"])
        enc = ((s["sum"] + lam * gm) / (s["count"] + lam)).to_dict()
        cnt = s["count"].to_dict()
        e[out] = [enc.get(k, gm) for k in key[tr[out]]]
        c[out] = [cnt.get(k, 0) for k in key[tr[out]]]
    s = pd.Series(y[tr]).groupby(key[tr]).agg(["sum", "count"])
    enc = ((s["sum"] + lam * gm) / (s["count"] + lam)).to_dict()
    cnt = s["count"].to_dict()
    q = [(np.array([enc.get(k, gm) for k in key[r]], np.float32),
          np.array([cnt.get(k, 0) for k in key[r]], np.float32)) for r in qs]
    return (e, c), q


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--split", default="split_random")
    ap.add_argument("--split-file", type=Path, default=None)
    ap.add_argument("--lam", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results/source_only.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated", "replicate_mask",
            "multi_mask", "pair_id", "doi", "pmid", "source"]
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
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y = b.y
    sd_te = float(np.std(y[te]))

    # publication identity: DOI where present, else PMID, else a per-row unique
    doi = df.doi.fillna("").astype(str).to_numpy()
    pmid = df.pmid.fillna("").astype(str).to_numpy()
    pub = np.where(doi != "", doi, np.where(pmid != "", "pmid:" + pmid, ""))
    has_pub = pub != ""
    pub = np.where(has_pub, pub, "none:" + np.arange(len(pub)).astype(str))
    src = df.source.fillna("na").astype(str).to_numpy()
    seqk = df.sequence.to_numpy()

    tr_pub = set(pub[tr][has_pub[tr]])
    shared = float(np.mean([p in tr_pub for p in pub[te][has_pub[te]]]))
    print(f"  train {len(tr):,}  val {len(va):,}  test {len(te):,}"
          f"   test sd {sd_te:.4f}")
    print(f"  rows with a publication id              {100*has_pub.mean():.1f}%")
    print(f"  distinct publications in train          {len(tr_pub):,}")
    print(f"  TEST rows whose publication is in TRAIN {100*shared:.1f}%"
          "   <- the leak this split allows\n", flush=True)

    res = {"test_sd": sd_te, "n_test": int(len(te)),
           "test_rows_sharing_publication_with_train": shared,
           "split": a.split_file.name if a.split_file else a.split, "arms": {}}

    cond = np.stack([df.T_K.to_numpy(np.float32),
                     df.pH.to_numpy(np.float32)], 1)
    (pe, pc), [(vpe, vpc), (tpe, tpc)] = oof_encode(
        seqk, y, tr, [va, te], a.lam, seed=a.seed)
    (ue, uc), [(vue, vuc), (tue, tuc)] = oof_encode(
        pub, y, tr, [va, te], a.lam, seed=a.seed)
    (se, sc), [(vse, vsc), (tse, tsc)] = oof_encode(
        src, y, tr, [va, te], a.lam, seed=a.seed)

    def fit(name, Xtr, Xva, Xte):
        g = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30, random_state=a.seed)
        g.fit(Xtr, y[tr])
        t = rmse(g.predict(Xte), y[te])
        res["arms"][name] = dict(val=rmse(g.predict(Xva), y[va]), test=t,
                                 r2=1 - (t / sd_te) ** 2,
                                 n_features=int(Xtr.shape[1]))
        print(f"  {name:<44} test {t:.4f}   R2 {1-(t/sd_te)**2:+.4f}"
              f"   [{Xtr.shape[1]} feat]", flush=True)

    gm = float(y[tr].mean())
    res["arms"]["0 global train mean"] = dict(
        test=rmse(np.full(len(te), gm), y[te]), r2=1 - (rmse(
            np.full(len(te), gm), y[te]) / sd_te) ** 2, n_features=0)
    print(f"  {'0 global train mean':<44} "
          f"test {res['arms']['0 global train mean']['test']:.4f}"
          f"   R2 {res['arms']['0 global train mean']['r2']:+.4f}   [0 feat]")

    col = lambda *v: np.stack(v, 1)
    fit("1 protein id only",
        col(pe, np.log1p(pc)), col(vpe, np.log1p(vpc)), col(tpe, np.log1p(tpc)))
    fit("2 publication id only",
        col(ue, np.log1p(uc)), col(vue, np.log1p(vuc)), col(tue, np.log1p(tuc)))
    fit("3 protein + publication + curation source",
        np.hstack([col(pe, np.log1p(pc), ue, np.log1p(uc), se), cond[tr]]),
        np.hstack([col(vpe, np.log1p(vpc), vue, np.log1p(vuc), vse), cond[va]]),
        np.hstack([col(tpe, np.log1p(tpc), tue, np.log1p(tuc), tse), cond[te]]))
    lig = lig_tab.astype(np.float32)
    fit("4 ligand structure only",
        np.hstack([lig[b.l_rows[tr]], cond[tr]]),
        np.hstack([lig[b.l_rows[va]], cond[va]]),
        np.hstack([lig[b.l_rows[te]], cond[te]]))
    fit("5 ligand + protein id (no publication)",
        np.hstack([lig[b.l_rows[tr]], col(pe, np.log1p(pc)), cond[tr]]),
        np.hstack([lig[b.l_rows[va]], col(vpe, np.log1p(vpc)), cond[va]]),
        np.hstack([lig[b.l_rows[te]], col(tpe, np.log1p(tpc)), cond[te]]))
    fit("6 ligand + protein + publication",
        np.hstack([lig[b.l_rows[tr]], col(pe, np.log1p(pc), ue, np.log1p(uc), se), cond[tr]]),
        np.hstack([lig[b.l_rows[va]], col(vpe, np.log1p(vpc), vue, np.log1p(vuc), vse), cond[va]]),
        np.hstack([lig[b.l_rows[te]], col(tpe, np.log1p(tpc), tue, np.log1p(tuc), tse), cond[te]]))

    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
