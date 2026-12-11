#!/usr/bin/env python
"""Where do the retrieved neighbours come from -- chemistry, or the same paper?

§15 measured that same-protein Tanimoto retrieval is worth +0.045 RMSE on the
random split, the largest single gain in the project. But the source-only
diagnostic measured that 96.4% of test rows share a publication with training,
and a congeneric series from one paper is exactly a set of near-identical
ligands against one enzyme. So the nearest same-protein neighbour may simply be
another compound from the query's OWN paper, which would make the gain a
corpus-lookup effect rather than a chemical one.

This fits no model. It only asks, for each test row, whether its retrieved
neighbours come from the same publication, and how neighbour similarity and
label agreement differ between same-paper and different-paper neighbours.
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

K = 8


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--split", default="split_random")
    ap.add_argument("--split-file", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/neighbour_provenance.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated", "replicate_mask",
            "multi_mask", "pair_id", "doi", "pmid"]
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
    te = np.flatnonzero(sp.eq("test").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y = b.y
    doi = df.doi.fillna("").astype(str).to_numpy()
    pmid = df.pmid.fillna("").astype(str).to_numpy()
    pub = np.where(doi != "", doi, np.where(pmid != "", "pmid:" + pmid, ""))

    L = lig_tab.astype(np.float32)
    pop = L.sum(1)
    by_prot: dict[int, list[int]] = {}
    for i in tr:
        by_prot.setdefault(int(b.p_rows[i]), []).append(i)

    same, tan, dlab, tan_s, tan_d, d_s, d_d = [], [], [], [], [], [], []
    flat_t, flat_s, flat_g = [], [], []
    qp = b.p_rows[te]
    order = np.argsort(qp, kind="stable")
    s = 0
    while s < len(order):
        e = s
        p = qp[order[s]]
        while e < len(order) and qp[order[e]] == p:
            e += 1
        rows = by_prot.get(int(p))
        if rows:
            qi = te[order[s:e]]
            ti = np.asarray(rows)
            A, B = L[b.l_rows[qi]], L[b.l_rows[ti]]
            inter = A @ B.T
            union = pop[b.l_rows[qi]][:, None] + pop[b.l_rows[ti]][None, :] - inter
            t = inter / np.maximum(union, 1e-9)
            kk = min(K, len(ti))
            idx = np.argsort(-t, axis=1)[:, :kk]
            for r, q in enumerate(qi):
                nb0 = ti[idx[r]]
                flat_t.append(t[r, idx[r]])
                flat_s.append((pub[nb0] == pub[q]) & (pub[q] != ""))
                flat_g.append(np.abs(y[nb0] - y[q]))
                nb = ti[idx[r]]
                tv = t[r, idx[r]]
                sm = (pub[nb] == pub[q]) & (pub[q] != "")
                same.append(sm.mean())
                tan.append(tv.mean())
                dlab.append(np.abs(y[nb] - y[q]).mean())
                if sm.any():
                    tan_s.append(tv[sm].mean()); d_s.append(np.abs(y[nb[sm]] - y[q]).mean())
                if (~sm).any():
                    tan_d.append(tv[~sm].mean()); d_d.append(np.abs(y[nb[~sm]] - y[q]).mean())
        s = e

    same, tan, dlab = map(np.asarray, (same, tan, dlab))
    out = dict(n_test_with_neighbours=int(len(same)), k=K,
               mean_frac_same_publication=float(same.mean()),
               frac_queries_all_same_pub=float(np.mean(same == 1.0)),
               frac_queries_no_same_pub=float(np.mean(same == 0.0)),
               mean_neighbour_tanimoto=float(tan.mean()),
               mean_abs_label_gap=float(dlab.mean()),
               same_pub_tanimoto=float(np.mean(tan_s)) if tan_s else None,
               diff_pub_tanimoto=float(np.mean(tan_d)) if tan_d else None,
               same_pub_label_gap=float(np.mean(d_s)) if d_s else None,
               diff_pub_label_gap=float(np.mean(d_d)) if d_d else None)
    print(f"\n  test rows with neighbours        {len(same):,}   k={K}")
    print(f"  mean fraction from SAME paper    {100*same.mean():.1f}%")
    print(f"  queries where ALL k same paper   {100*np.mean(same==1.0):.1f}%")
    print(f"  queries where NONE same paper    {100*np.mean(same==0.0):.1f}%")
    print(f"\n  mean neighbour Tanimoto          {tan.mean():.3f}")
    print(f"  mean |label gap| to neighbours    {dlab.mean():.3f} pKi")
    if tan_s and tan_d:
        print(f"\n  same-paper neighbours:  Tanimoto {np.mean(tan_s):.3f}"
              f"   |label gap| {np.mean(d_s):.3f}")
        print(f"  diff-paper neighbours:  Tanimoto {np.mean(tan_d):.3f}"
              f"   |label gap| {np.mean(d_d):.3f}")
        print(f"\n  A same-paper neighbour predicts the label"
              f" {np.mean(d_d) - np.mean(d_s):+.3f} pKi better.")
    # The same-paper advantage above is confounded: same-paper neighbours are
    # also MORE SIMILAR. Comparing within a Tanimoto band separates the two --
    # a surviving gap means shared assay conditions, a vanishing one means the
    # advantage was chemistry all along.
    ft = np.concatenate(flat_t); fs = np.concatenate(flat_s)
    fg = np.concatenate(flat_g)
    print()
    print("  --- within-Tanimoto-band comparison (separates chemistry "
          "from shared assay conditions) ---")
    print(f"  {'Tanimoto band':<16}{'n same':>9}{'n diff':>9}"
          f"{'gap same':>11}{'gap diff':>11}{'advantage':>11}")
    bands = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.0001)]
    out["bands"] = []
    for lo, hi in bands:
        m = (ft >= lo) & (ft < hi)
        ms, md = m & fs, m & ~fs
        if ms.sum() < 30 or md.sum() < 30:
            continue
        gs, gd = fg[ms].mean(), fg[md].mean()
        out["bands"].append(dict(lo=lo, hi=hi, n_same=int(ms.sum()),
                                 n_diff=int(md.sum()), gap_same=float(gs),
                                 gap_diff=float(gd), advantage=float(gd - gs)))
        print(f"  [{lo:.1f}, {hi:.1f})       {ms.sum():>9,}{md.sum():>9,}"
              f"{gs:>11.3f}{gd:>11.3f}{gd-gs:>+11.3f}")
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
