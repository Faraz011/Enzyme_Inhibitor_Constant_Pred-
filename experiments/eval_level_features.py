#!/usr/bin/env python
"""Score protein representations on the enzyme affinity-LEVEL target.

18.16 established why this target and not pKi: the enzyme mean is reliable at
0.9785, a per-enzyme oracle is worth R2 +0.4368 on cold-split rows, and
annotations capture only 0.170 of it. So the question for any protein
representation is what it adds HERE.

Everything is cluster-aware. Train-fold enzymes are grouped by 3-mer Jaccard
single linkage at the split's own 0.40 threshold, ridge alpha is selected on
those groups, and the test enzymes are never consulted for any choice. A
random K-fold inflates out-of-fold R2 from 0.177 to 0.327 by splitting
homologues, so this matters.

Differences against the baseline are bootstrapped over test enzymes, paired on
the same resamples, because 619 enzymes is a small sample and one headline cell
in 18.17 did not survive it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

ALPHAS = (0.3, 1, 3, 10, 30, 100, 300, 1000, 3000)
STATS = ("mean", "max", "min", "std", "q25", "q75")
SHAPE_COLS = ["n_res", "n_atoms", "prot_vol", "rgyr", "compact",
              "buried_mean_free"]
POCKET_COLS = ["n_pockets", "pocket_vol_tot", "pocket_vol_max",
               "pocket_vol_topk", "pocket_bur_mean", "pocket_bur_max",
               "pocket_rgyr", "pock_n", "pock_kd", "pock_arom",
               "pock_charge", "pock_polar"]
SITE_COLS = ["site_n", "site_kd", "site_arom", "site_charge", "site_polar",
             "site_n_lig_atoms", "site_bur"]


def jaccard_groups(seqs, k=3, thresh=0.40):
    vocab, rows, cols = {}, [], []
    for i, sq in enumerate(seqs):
        for j in range(len(sq) - k + 1):
            idx = vocab.setdefault(sq[j:j + k], len(vocab))
            rows.append(i); cols.append(idx)
    M = sparse.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)),
                          shape=(len(seqs), len(vocab)))
    M.sum_duplicates(); M.data[:] = 1.0
    inter = (M @ M.T).toarray()
    sz = np.asarray(M.sum(1)).ravel()
    uni = sz[:, None] + sz[None, :] - inter
    jac = np.divide(inter, uni, out=np.zeros_like(inter), where=uni > 0)
    n, lab = connected_components(sparse.csr_matrix(jac >= thresh),
                                  directed=False)
    return lab, n


def standardize(Xtr, Xte):
    """Fit on train only. Ridge penalises coefficients equally, so continuous
    blocks on different scales (atom counts in the thousands next to a
    hydrophobicity of +-4) are penalised unevenly and the normal equations go
    ill-conditioned. Binary annotation columns are left alone: scaling a rare
    one-hot by its tiny standard deviation amplifies it instead."""
    mu = Xtr.mean(0)
    sg = Xtr.std(0)
    sg[sg < 1e-8] = 1.0
    return (Xtr - mu) / sg, (Xte - mu) / sg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-obs", type=int, default=5)
    ap.add_argument("--pooled", type=Path,
                    default=ROOT / "embeddings/esm2_35M_pooled")
    ap.add_argument("--pockets", type=Path,
                    default=ROOT / "data/processed/pocket_descriptors.parquet")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--covered-only", action="store_true",
                    help="restrict to enzymes that HAVE a structure, so "
                         "the comparison is not confounded by "
                         "zero-filled rows and an availability flag")
    a = ap.parse_args()

    df = pd.read_parquet(ROOT / "data/processed/multiendpoint.parquet",
                         columns=["sequence", "uniprot", "endpoint", "pvalue"])
    split = json.load(open(ROOT / "data/processed/cold_cluster_split.json"))
    ann_df = pd.read_parquet(ROOT / "data/processed/annotations.parquet")
    ann = {r.uniprot: ([g for g in str(r.go).split(";") if g],
                       [i for i in str(r.interpro).split(";") if i])
           for r in ann_df.itertuples()}

    ki = df.endpoint.to_numpy() == "ki"
    d = df.loc[ki, ["sequence", "uniprot", "pvalue"]]
    g = d.groupby("sequence").pvalue.agg(["mean", "size"])
    g["uniprot"] = d.groupby("sequence").uniprot.first()
    g["fold"] = pd.Series(g.index, index=g.index).map(split)
    g = g[(g["size"] >= a.min_obs) & g.fold.notna()]
    if a.covered_only:
        if not a.pockets.exists():
            sys.exit("--covered-only needs pocket descriptors")
            
        have = set(pd.read_parquet(a.pockets).uniprot)
        before = len(g)
        g = g[g.uniprot.isin(have)]
        print(f"restricted to enzymes with a structure: "
              f"{len(g):,} of {before:,}")
    tr, te = g[g.fold == "train"], g[g.fold == "test"]
    ytr, yte = tr["mean"].to_numpy(), te["mean"].to_numpy()
    sd = float(yte.std())
    grp, ncl = jaccard_groups(tr.index.to_numpy())
    print(f"train {len(tr):,} enzymes in {ncl:,} clusters   "
          f"test {len(te):,} enzymes   test sd {sd:.4f}")

    # ---- feature families ----
    go_v, ipr_v = {}, {}
    for u in tr.uniprot:
        gs, iss = ann.get(u, ([], []))
        for x in gs:
            go_v.setdefault(x, len(go_v))
        for x in iss:
            ipr_v.setdefault(x, len(ipr_v))

    def annot(sub):
        rows, cols = [], []
        for i, u in enumerate(sub.uniprot):
            gs, iss = ann.get(u, ([], []))
            for x in gs:
                if x in go_v:
                    rows.append(i); cols.append(go_v[x])
            for x in iss:
                if x in ipr_v:
                    rows.append(i); cols.append(len(go_v) + ipr_v[x])
        return sparse.csr_matrix(
            (np.ones(len(rows), np.float32), (rows, cols)),
            shape=(len(sub), len(go_v) + len(ipr_v))).toarray()

    def esm_mean(sub, tag):
        e = np.load(ROOT / f"embeddings/{tag}/protein.npy")
        keys = json.load(open(ROOT / f"embeddings/{tag}/protein_keys.json"))
        pos = {k: i for i, k in enumerate(keys)}
        out = np.zeros((len(sub), e.shape[1]), np.float32)
        for i, sq in enumerate(sub.index):
            j = pos.get(sq)
            if j is not None:
                out[i] = e[j]
        return out

    pooled = None
    # protein_keys.json is written last, so it marks completion;
    # the .npy is created empty by open_memmap when the run starts.
    if (a.pooled / "protein_keys.json").exists():
        P = np.load(a.pooled / "protein_pooled.npy", mmap_mode="r")
        pk = json.load(open(a.pooled / "protein_keys.json"))
        ppos = {k: i for i, k in enumerate(pk)}
        pooled = (P, ppos)
        print(f"pooled ESM available: {P.shape}")

    def esm_pooled(sub, stats):
        P, ppos = pooled
        sel = [STATS.index(s) for s in stats]
        out = np.zeros((len(sub), len(sel) * P.shape[2]), np.float32)
        hit = 0
        for i, sq in enumerate(sub.index):
            j = ppos.get(sq)
            if j is not None:
                out[i] = np.asarray(P[j][sel]).ravel()
                hit += 1
        return out, hit / len(sub)

    pock = None
    if a.pockets.exists():
        pd_ = pd.read_parquet(a.pockets)
        pd_ = pd_[pd_.get("skipped", pd.Series("", index=pd_.index))
                  .fillna("").eq("")]
        pock = pd_.drop_duplicates("uniprot").set_index("uniprot")
        print(f"pocket descriptors available: {len(pock):,} accessions")

    def pocket_feats(sub, cols):
        X = np.zeros((len(sub), len(cols) + 1), np.float32)
        hit = 0
        for i, u in enumerate(sub.uniprot):
            if u in pock.index:
                r = pock.loc[u]
                X[i, :len(cols)] = [float(r.get(c, 0.0) or 0.0) for c in cols]
                X[i, -1] = 1.0            # availability flag
                hit += 1
        return X, hit / len(sub)

    # ---- evaluation ----
    def run(Xtr, Xte):
        kf = GroupKFold(5)
        best = None
        for al in ALPHAS:
            oof = np.full(len(ytr), np.nan)
            for i, j in kf.split(Xtr, groups=grp):
                oof[j] = Ridge(alpha=al).fit(Xtr[i], ytr[i]).predict(Xtr[j])
            r = float(np.sqrt(((oof - ytr) ** 2).mean()))
            if best is None or r < best[1]:
                best = (al, r)
        al, oof_r = best
        p = Ridge(alpha=al).fit(Xtr, ytr).predict(Xte)
        return al, 1 - (oof_r / ytr.std()) ** 2, p

    A_tr, A_te = annot(tr), annot(te)
    E_tr, E_te = standardize(esm_mean(tr, "esm2_35M"),
                             esm_mean(te, "esm2_35M"))
    combos = {"GO+InterPro": (A_tr, A_te),
              "GO+IPR + ESM mean(35M)": (np.hstack([A_tr, E_tr]),
                                         np.hstack([A_te, E_te]))}
    if pooled is not None:
        for name, st in (("pool: mean only", ("mean",)),
                         ("pool: mean+max", ("mean", "max")),
                         ("pool: mean+max+min+std", ("mean", "max", "min",
                                                     "std")),
                         ("pool: all six", STATS)):
            Xt, c1 = esm_pooled(tr, st)
            Xe, _ = esm_pooled(te, st)
            Xt, Xe = standardize(Xt, Xe)
            combos[name] = (Xt, Xe)
            combos[f"GO+IPR + {name}"] = (np.hstack([A_tr, Xt]),
                                          np.hstack([A_te, Xe]))
        print(f"pooled coverage of train enzymes: {c1:.1%}")
    if pock is not None:
        for name, cols in (("struct: shape", SHAPE_COLS),
                           ("struct: shape+pocket", SHAPE_COLS + POCKET_COLS),
                           ("struct: +site", SHAPE_COLS + POCKET_COLS
                            + SITE_COLS)):
            Xt, c2 = pocket_feats(tr, cols)
            Xe, _ = pocket_feats(te, cols)
            Xt, Xe = standardize(Xt, Xe)
            combos[name] = (Xt, Xe)
            combos[f"GO+IPR + {name}"] = (np.hstack([A_tr, Xt]),
                                          np.hstack([A_te, Xe]))
        print(f"structure coverage of train enzymes: {c2:.1%}")

    base = float(np.sqrt(((ytr.mean() - yte) ** 2).mean()))
    print(f"\n{'features':<34} {'alpha':>7} {'oof R2':>9} {'TEST R2':>9} "
          f"{'RMSE':>8}")
    print("-" * 72)
    print(f"{'predict global train mean':<34} {'-':>7} {'-':>9} "
          f"{1 - (base / sd) ** 2:>+9.4f} {base:>8.4f}")
    preds = {}
    for name, (Xt, Xe) in combos.items():
        al, oof, p = run(Xt, Xe)
        r = float(np.sqrt(((p - yte) ** 2).mean()))
        preds[name] = p
        print(f"{name:<34} {al:>7g} {oof:>+9.4f} "
              f"{1 - (r / sd) ** 2:>+9.4f} {r:>8.4f}")

    ref = "GO+InterPro"
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(yte), size=(a.boot, len(yte)))

    def boot_r2(p):
        v = np.empty(a.boot)
        for b in range(a.boot):
            i = idx[b]
            rr = np.sqrt(((p[i] - yte[i]) ** 2).mean())
            v[b] = 1 - (rr / yte[i].std()) ** 2
        return v

    bref = boot_r2(preds[ref])
    print(f"\npaired bootstrap vs {ref} ({a.boot} resamples over test "
          f"enzymes)")
    print("-" * 72)
    for name, p in preds.items():
        if name == ref:
            continue
        dv = boot_r2(p) - bref
        lo, hi = np.percentile(dv, [2.5, 97.5])
        print(f"{name:<34} {dv.mean():>+8.4f}   [{lo:+.4f}, {hi:+.4f}]   "
              f"{'real' if lo > 0 else ('worse' if hi < 0 else 'noise')}")


if __name__ == "__main__":
    main()
