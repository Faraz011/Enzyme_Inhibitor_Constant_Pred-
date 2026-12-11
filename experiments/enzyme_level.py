#!/usr/bin/env python
"""Precompute a predicted affinity LEVEL for every enzyme, out of fold.

Why this exists. A per-enzyme oracle that knows only each test enzyme's own
mean pKi -- nothing at all about the ligand -- scores R2 +0.4368 on cold-split
test rows, far above the 0.218 our models reach. That is the largest single
signal measured in this project, and a target-blind model cannot express it.

18.13 handed a net 5,690 sparse GO columns and asked it to predict individual
pKi values. It got worse than no protein channel at all. But the sub-problem
that carries the signal is one-dimensional, and in isolation it IS learnable:
ridge on GO+InterPro predicts an unseen enzyme's mean pKi at R2 +0.17, while
amino-acid composition alone gives -0.05, so the signal is functional
annotation rather than sequence composition.

So distil the channel: one scalar per enzyme, plus how much evidence stands
behind it.

The leakage rule that 18.13's target-encoding failure teaches. A train-fold
enzyme's own mean is known exactly, a test enzyme's is not known at all. If
train rows get the exact mean and test rows get a prediction, the net learns to
trust a feature that is reliable in training and noisy at test -- which is how
target encoding cost 0.078 RMSE in 12.x. So EVERY row gets a prediction from a
model that never saw its own enzyme: K-fold over train enzymes, and a model fit
on all train enzymes for val and test.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
MIN_OBS = 5      # below this an enzyme's mean is mostly assay noise
ALPHAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)   # selected by K-fold below
N_FOLD = 5


def jaccard_groups(seqs, k: int = 3, thresh: float = 0.40) -> np.ndarray:
    """Single-linkage groups at 3-mer Jaccard >= thresh.

    The split itself was built this way (k=3, threshold 0.40, 2,432 clusters
    over 3,732 sequences). A plain random K-fold over train enzymes would put
    homologues in different folds, so the out-of-fold feature would be more
    accurate than the one test rows get -- the exact noise mismatch that made
    target encoding cost 0.078 RMSE in 12.x. Group the folds by cluster
    instead, so the train-side feature is produced under the same
    cross-cluster conditions as the test-side one.
    """
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, sq in enumerate(seqs):
        for j in range(len(sq) - k + 1):
            m = sq[j:j + k]
            idx = vocab.setdefault(m, len(vocab))
            rows.append(i); cols.append(idx)
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                          shape=(len(seqs), len(vocab)))
    M.data[:] = 1.0
    M.sum_duplicates()
    M.data[:] = 1.0
    inter = (M @ M.T).toarray()
    size = np.asarray(M.sum(1)).ravel()
    union = size[:, None] + size[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter),
                    where=union > 0)
    adj = sparse.csr_matrix(jac >= thresh)
    n, lab = connected_components(adj, directed=False)
    print(f"  cluster-aware folds: {len(seqs):,} enzymes -> {n:,} clusters "
          f"at 3-mer Jaccard >= {thresh}")
    return lab


def load(data: Path, split_path: Path, ann_path: Path):
    df = pd.read_parquet(data, columns=["sequence", "uniprot", "endpoint",
                                        "pvalue"])
    split = json.load(open(split_path))
    ann_df = pd.read_parquet(ann_path)
    ann = {r.uniprot: ([g for g in str(r.go).split(";") if g],
                       [i for i in str(r.interpro).split(";") if i])
           for r in ann_df.itertuples()}
    return df, split, ann


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data/processed/multiendpoint.parquet")
    ap.add_argument("--split", type=Path,
                    default=ROOT / "data/processed/cold_cluster_split.json")
    ap.add_argument("--annotations", type=Path,
                    default=ROOT / "data/processed/annotations.parquet")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/enzyme_level.parquet")
    a = ap.parse_args()

    df, split, ann = load(a.data, a.split, a.annotations)
    ki = df.endpoint.to_numpy() == "ki"
    d = df.loc[ki, ["sequence", "uniprot", "pvalue"]]
    g = d.groupby("sequence").pvalue.agg(["mean", "size"])
    g["uniprot"] = d.groupby("sequence").uniprot.first()
    g["fold"] = pd.Series(g.index, index=g.index).map(split)

    fit_pool = g[(g.fold == "train") & (g["size"] >= MIN_OBS)]
    print(f"enzymes with Ki data {len(g):,}; "
          f"train-fold enzymes with >={MIN_OBS} rows: {len(fit_pool):,}")

    # vocabulary from the fitting pool only
    go_v: dict[str, int] = {}
    ipr_v: dict[str, int] = {}
    for u in fit_pool.uniprot:
        gs, iss = ann.get(u, ([], []))
        for x in gs:
            go_v.setdefault(x, len(go_v))
        for x in iss:
            ipr_v.setdefault(x, len(ipr_v))
    nG, nI = len(go_v), len(ipr_v)
    print(f"vocabulary: {nG:,} GO, {nI:,} InterPro")

    def design(unis) -> sparse.csr_matrix:
        rows, cols = [], []
        for i, u in enumerate(unis):
            gs, iss = ann.get(u, ([], []))
            for x in gs:
                if x in go_v:
                    rows.append(i); cols.append(go_v[x])
            for x in iss:
                if x in ipr_v:
                    rows.append(i); cols.append(nG + ipr_v[x])
        return sparse.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(unis), nG + nI))

    Xfit = design(fit_pool.uniprot.to_numpy())
    yfit = fit_pool["mean"].to_numpy()
    g0 = float(yfit.mean())

    # alpha is selected by K-fold INSIDE the fitting pool. Picking it on
    # test-fold enzymes, as the isolation study did, would leak the very
    # quantity this feature is meant to predict.
    groups = jaccard_groups(fit_pool.index.to_numpy())
    kf = GroupKFold(N_FOLD)
    sd = float(yfit.std())
    best = None
    for alpha in ALPHAS:
        p_oof = np.full(len(fit_pool), np.nan)
        for a_idx, b_idx in kf.split(Xfit, groups=groups):
            m = Ridge(alpha=alpha).fit(Xfit[a_idx], yfit[a_idx])
            p_oof[b_idx] = m.predict(Xfit[b_idx])
        r = float(np.sqrt(((p_oof - yfit) ** 2).mean()))
        mark = ""
        if best is None or r < best[1]:
            best, mark = (alpha, r, p_oof), "  <-"
        print(f"  alpha={alpha:<6g} out-of-fold RMSE {r:.4f}   "
              f"R2 {1 - (r / sd) ** 2:+.4f}{mark}")
    alpha, r, oof = best
    print(f"  alpha* = {alpha:g}   out-of-fold RMSE {r:.4f} vs sd {sd:.4f}"
          f"  -> R2 {1 - (r / sd) ** 2:+.4f}")

    # every other enzyme: model fit on the whole pool (none of them is in it)
    full = Ridge(alpha=alpha).fit(Xfit, yfit)
    rest = g.index.difference(fit_pool.index)
    pred = pd.Series(np.nan, index=g.index, dtype=float)
    pred.loc[fit_pool.index] = oof
    if len(rest):
        pred.loc[rest] = full.predict(design(g.loc[rest, "uniprot"].to_numpy()))

    # clip to the observed range: ridge on sparse one-hots can extrapolate
    lo, hi = float(yfit.min()), float(yfit.max())
    n_clip = int(((pred < lo) | (pred > hi)).sum())
    pred = pred.clip(lo, hi)

    out = pd.DataFrame({"sequence": g.index, "level": pred.to_numpy(),
                        "n_obs": g["size"].to_numpy(),
                        "fold": g["fold"].to_numpy()})
    out["level"] = out["level"].fillna(g0)
    out.to_parquet(a.out, index=False)
    print(f"clipped {n_clip:,} extrapolated predictions into [{lo:.2f}, {hi:.2f}]")
    print(f"wrote {a.out}  ({len(out):,} enzymes, global mean {g0:.4f})")
    for f in ("train", "val", "test"):
        s = out[out.fold == f]
        print(f"  {f:<6} {len(s):>5,} enzymes   predicted level "
              f"mean {s.level.mean():.3f}  sd {s.level.std():.3f}")


if __name__ == "__main__":
    main()
