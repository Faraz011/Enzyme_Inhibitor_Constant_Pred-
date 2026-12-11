#!/usr/bin/env python
"""Retrieval augmentation: neighbour labels on top of a trained regressor.

The published BindingDB-Ki leaderboard is topped by kNN-DTA, and its own
ablation shows the gain comes from the LABEL-aggregation arm (-0.031 of -0.036)
rather than from the representation arm. That matters here because §12.5 and
§13.1 measured our protein features contributing only enzyme identity: a method
whose benefit is "better features" is priced at ~0 for us, while a method whose
benefit is "neighbour labels" is not. kNN-DTA's Table 5 also shows plain
chemical retrieval (Tanimoto) capturing about two thirds of what learned
embedding retrieval gets, and their weak-backbone row predicts -0.018 to -0.022
for a base model of our quality rather than the -0.035 headline.

Design choices and why:

  retrieve WITHIN the same protein, by Morgan-fingerprint Tanimoto. With
  identity being the only thing our protein features carry, matching protein
  exactly is both free and strictly better than any learned protein distance we
  could build. kNN-DTA needed Smith-Waterman (hundreds of seconds per target)
  precisely because its keys were learned; we do not.

  alpha_i = softmax(-d_i^2 / tau) with d = 1 - Tanimoto. kNN-DTA's Eq. 2 prints
  no minus sign while its text calls s() a distance, which as written would
  weight the FARTHEST neighbour highest. The kNN-LM convention is used instead.

  y = lambda * model + (1 - lambda) * sum_i alpha_i * y_i, with (k, tau, lambda)
  grid-searched on the VALIDATION fold and reported once on test. Fitting those
  on test would make the whole thing an oracle.

Also measured, because both prediction vectors are in hand and the literature
offers no isolated effect size for it: the scalar blend of the tree and the net.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables, load_protein_embeddings   # noqa: E402
from model import KiModel                               # noqa: E402

KS = [1, 2, 4, 8, 16, 32, 64, 128]
TAUS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
KMAX = max(KS)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def neighbours(lig, p_rows, tr, q, y):
    """For each query row, the KMAX nearest same-protein training ligands.

    Returns (dist, lab, cnt): padded arrays and how many real neighbours each
    query found. A query whose protein has no training rows gets cnt 0 and must
    fall back to the model alone -- on a cold-protein split that is most of
    them, which is itself worth knowing.
    """
    nq = len(q)
    dist = np.ones((nq, KMAX), np.float32)
    lab = np.zeros((nq, KMAX), np.float32)
    cnt = np.zeros(nq, np.int32)
    by_prot: dict[int, list[int]] = {}
    for i in tr:
        by_prot.setdefault(int(p_rows[i]), []).append(i)
    qp = p_rows[q]
    order = np.argsort(qp, kind="stable")
    L = lig.astype(np.float32)
    popq = L.sum(1)
    s = 0
    while s < len(order):
        e = s
        p = qp[order[s]]
        while e < len(order) and qp[order[e]] == p:
            e += 1
        rows = by_prot.get(int(p))
        if rows:
            qi = q[order[s:e]]
            ti = np.asarray(rows)
            A = L[lig_row[qi]]
            B = L[lig_row[ti]]
            inter = A @ B.T
            union = popq[lig_row[qi]][:, None] + popq[lig_row[ti]][None, :] - inter
            tan = inter / np.maximum(union, 1e-9)
            d = 1.0 - tan
            kk = min(KMAX, len(ti))
            part = np.argpartition(d, kk - 1, axis=1)[:, :kk]
            dd = np.take_along_axis(d, part, 1)
            o = np.argsort(dd, axis=1)
            part = np.take_along_axis(part, o, 1)
            dd = np.take_along_axis(dd, o, 1)
            loc = order[s:e]
            dist[loc, :kk] = dd
            lab[loc, :kk] = y[ti][part]
            cnt[loc] = kk
        s = e
    return dist, lab, cnt


def combine(mu, dist, lab, cnt, k, tau, lam):
    k = min(k, KMAX)
    d, l = dist[:, :k], lab[:, :k]
    valid = (np.arange(k)[None, :] < cnt[:, None]).astype(np.float32)
    w = np.exp(-(d ** 2) / tau) * valid
    tot = w.sum(1)
    knn = np.where(tot > 0, (w * l).sum(1) / np.maximum(tot, 1e-30), mu)
    use = (cnt > 0) & (tot > 0)
    out = mu.copy()
    out[use] = lam * mu[use] + (1.0 - lam) * knn[use]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--split", default="split_random")
    ap.add_argument("--split-file", type=Path, default=None)
    ap.add_argument("--protein-emb", type=Path, default=None)
    ap.add_argument("--max-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/knn_retrieval.json")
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
    print(f"  train {len(tr):,}  val {len(va):,}  test {len(te):,}", flush=True)

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    if a.protein_emb:
        seq_tab, seq_idx = load_protein_embeddings(a.protein_emb, df.sequence)
        mu_p, sd_p = seq_tab.mean(0), seq_tab.std(0)
        sd_p[sd_p < 1e-8] = 1.0
        seq_tab = (seq_tab - mu_p) / sd_p
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    global lig_row
    lig_row = b.l_rows
    y = b.y
    sd_te = float(np.std(y[te]))
    print(f"  test label sd {sd_te:.4f}", flush=True)

    # ---- the tree
    from sklearn.ensemble import HistGradientBoostingRegressor

    def design(rows):
        return np.hstack([seq_tab[b.p_rows[rows]].astype(np.float32),
                          lig_tab[b.l_rows[rows]].astype(np.float32),
                          df.T_K.to_numpy(np.float32)[rows, None],
                          df.pH.to_numpy(np.float32)[rows, None]])

    print("  fitting the tree ...", flush=True)
    g = HistGradientBoostingRegressor(
        max_iter=a.max_iter, learning_rate=0.06, max_leaf_nodes=127,
        min_samples_leaf=10, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=30, random_state=a.seed)
    g.fit(design(tr), y[tr])
    gbm_va, gbm_te = g.predict(design(va)), g.predict(design(te))
    print(f"    tree: val {rmse(gbm_va, y[va]):.4f}  "
          f"test {rmse(gbm_te, y[te]):.4f}", flush=True)

    # ---- the net
    print("  fitting the net ...", flush=True)
    cfg = T.LADDER["A"]
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    m = KiModel(seq_tab.shape[1], lig_tab.shape[1],
                use_conditions=cfg["use_conditions"],
                heteroscedastic=cfg["heteroscedastic"],
                use_pH_layer=cfg["use_pH_layer"])
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, state = float("inf"), None
    for ep in range(a.epochs):
        T.run_epoch(m, b, tr, cfg, opt, rng=rng)
        v = T.run_epoch(m, b, va, cfg, None)
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
        sch.step()
    m.load_state_dict(state)
    nn_va, nn_te = T.predict(m, b, va)[0], T.predict(m, b, te)[0]
    print(f"    net:  val {rmse(nn_va, y[va]):.4f}  "
          f"test {rmse(nn_te, y[te]):.4f}", flush=True)

    # ---- retrieval
    print("  building same-protein Tanimoto neighbours ...", flush=True)
    dv, lv, cv = neighbours(lig_tab, b.p_rows, tr, va, y)
    dt, lt, ct = neighbours(lig_tab, b.p_rows, tr, te, y)
    print(f"    val rows with >=1 neighbour {100*(cv>0).mean():.1f}%   "
          f"test {100*(ct>0).mean():.1f}%", flush=True)
    print(f"    median nearest Tanimoto (test, where found): "
          f"{1-np.median(dt[ct>0,0]):.3f}", flush=True)

    # pQSAR's recommendation: never present a metric without the test-to-train
    # nearest-neighbour similarity beside it. They measure 0.62 for a random
    # split against 0.34 for a realistic one, and warn that metrics on the
    # former "would be unreliable for estimating accuracy in most real drug
    # discovery scenarios".
    Lf = lig_tab.astype(np.float32)
    pop = Lf.sum(1)
    tr_l = np.unique(b.l_rows[tr])
    te_l = b.l_rows[te]
    nn = np.empty(len(te_l), np.float32)
    B = Lf[tr_l]
    pb = pop[tr_l]
    for i in range(0, len(te_l), 512):
        A = Lf[te_l[i:i + 512]]
        inter = A @ B.T
        nn[i:i + 512] = (inter / np.maximum(
            pop[te_l[i:i + 512]][:, None] + pb[None, :] - inter, 1e-9)).max(1)
    print(f"  test-to-train nearest ligand Tanimoto: median {np.median(nn):.3f}"
          f"   >=0.9 {100*np.mean(nn >= 0.9):.1f}%"
          f"   >=0.4 {100*np.mean(nn >= 0.4):.1f}%", flush=True)

    # within-target Spearman: the metric Lo-Hi, MoleculeACE, pQSAR and Ruby
    # all actually report, and the only one comparable across label spreads
    seq_te = df.sequence.to_numpy()[te]
    groups = {}
    for i, sq in enumerate(seq_te):
        groups.setdefault(sq, []).append(i)
    big = [np.asarray(v) for v in groups.values() if len(v) >= 10]
    print(f"  targets with >=10 test rows: {len(big)}"
          f"  covering {sum(len(v) for v in big):,} rows", flush=True)

    def within_target(pred):
        rs = [spearmanr(pred[v], y[te][v]).statistic for v in big]
        rs = [r for r in rs if np.isfinite(r)]
        return float(np.mean(rs)), float(np.median(rs)), len(rs)

    res = {"test_sd": sd_te, "n_test": int(len(te)),
           "nn_tanimoto_median": float(np.median(nn)),
           "nn_tanimoto_ge_0.9": float(np.mean(nn >= 0.9)),
           "targets_ge10": len(big),
           "neighbour_coverage_test": float((ct > 0).mean()),
           "models": {}}

    saved = {}

    def add(name, v_pred, t_pred):
        wm, wmed, nt = within_target(t_pred)
        res["models"][name] = dict(val=rmse(v_pred, y[va]),
                                   test=rmse(t_pred, y[te]),
                                   r2=1 - (rmse(t_pred, y[te]) / sd_te) ** 2,
                                   within_target_spearman_mean=wm,
                                   within_target_spearman_median=wmed,
                                   n_targets=nt)
        r = res["models"][name]
        saved[name] = t_pred
        print(f"  {name:<40} test {r['test']:.4f}   R2 {r['r2']:+.4f}"
              f"   within-target rho {wm:+.3f} (med {wmed:+.3f})", flush=True)

    add("tree", gbm_va, gbm_te)
    add("net", nn_va, nn_te)

    # scalar blend, weight chosen on val
    ws = np.linspace(0, 1, 21)
    w = min(ws, key=lambda w: rmse(w * gbm_va + (1 - w) * nn_va, y[va]))
    add(f"blend tree/net (w={w:.2f})", w * gbm_va + (1 - w) * nn_va,
        w * gbm_te + (1 - w) * nn_te)

    # retrieval on each base, hyperparameters on val only
    for base, bv, bt in (("tree", gbm_va, gbm_te), ("net", nn_va, nn_te),
                         ("blend", w * gbm_va + (1 - w) * nn_va,
                          w * gbm_te + (1 - w) * nn_te)):
        bestc, bk = None, None
        for k in KS:
            for tau in TAUS:
                for lam in LAMS:
                    s = rmse(combine(bv, dv, lv, cv, k, tau, lam), y[va])
                    if bestc is None or s < bestc:
                        bestc, bk = s, (k, tau, lam)
        k, tau, lam = bk
        add(f"{base} + kNN (k={k}, tau={tau:g}, lam={lam:g})",
            combine(bv, dv, lv, cv, k, tau, lam),
            combine(bt, dt, lt, ct, k, tau, lam))
        res["models"][f"{base} + kNN (k={k}, tau={tau:g}, lam={lam:g})"]["chosen"] = \
            {"k": k, "tau": tau, "lambda": lam}

    np.savez_compressed(a.out.with_suffix(".npz"), y=y[te],
                        **{k.split(" (")[0].replace(" ", "_"): v
                           for k, v in saved.items()})
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
