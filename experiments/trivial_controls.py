#!/usr/bin/env python
"""Does our cold-enzyme number measure protein generalization, or ligand size?

§15.2 found our best cold-split model is the one given LIGAND STRUCTURE ALONE
(1.5683), beating every arm that also receives protein features. The published
benchmarks warn where that leads: on ATOM3D LBA30 molecular weight by itself
reaches Pearson r 0.436, and on a low-support target molecular weight
out-predicts Boltz-2. A cold-protein number that does not clear a ligand-only
and a molecular-weight-only control is not evidence of protein generalization
at all -- it is a ligand-property regression wearing a protein-split label.

So this fits the trivial controls on the identity-clustered split and reports
how much of our 1.5683 they already explain. Trivial here means: molecular
weight alone, then six standard physicochemical descriptors, against the full
1024-bit Morgan model.
"""
from __future__ import annotations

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
from rdkit import Chem, RDLogger                       # noqa: E402
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors  # noqa: E402
from sklearn.ensemble import HistGradientBoostingRegressor     # noqa: E402

RDLogger.DisableLog("rdApp.*")


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def main() -> int:
    split_file = ROOT / "data/processed/cold_cluster_split.json"
    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated", "replicate_mask",
            "multi_mask", "pair_id"]
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet", columns=cols)
    fold = json.loads(split_file.read_text(encoding="utf-8"))
    df = df[df.sequence.isin(fold.keys())].reset_index(drop=True)
    df["split"] = df.sequence.map(fold)
    keep = np.random.default_rng(0).choice(len(df), 120_000, replace=False)
    df = df.iloc[np.sort(keep)].reset_index(drop=True)
    df, _ = T.collapse_propagated(df)
    sp = df["split"]
    tr = np.flatnonzero(sp.eq("train").to_numpy())
    va = np.flatnonzero(sp.eq("val").to_numpy())
    te = np.flatnonzero(sp.eq("test").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y = b.y
    sd = float(np.std(y[te]))
    print(f"  train {len(tr):,}  val {len(va):,}  test {len(te):,}"
          f"   test sd {sd:.4f}\n", flush=True)

    uniq = sorted(lig_idx, key=lambda s: lig_idx[s])
    print(f"  computing descriptors for {len(uniq):,} unique ligands ...",
          flush=True)
    rows = []
    for s in uniq:
        m = Chem.MolFromSmiles(s)
        if m is None:
            rows.append([np.nan] * 6)
            continue
        rows.append([Descriptors.MolWt(m), Crippen.MolLogP(m),
                     rdMolDescriptors.CalcTPSA(m),
                     rdMolDescriptors.CalcNumHBD(m),
                     rdMolDescriptors.CalcNumHBA(m),
                     rdMolDescriptors.CalcNumRotatableBonds(m)])
    D = np.asarray(rows, np.float32)
    bad = int(np.isnan(D[:, 0]).sum())
    print(f"    unparseable: {bad:,}\n", flush=True)
    desc = D[b.l_rows]
    lig = lig_tab.astype(np.float32)[b.l_rows]   # expand to row space
    cond = np.stack([df.T_K.to_numpy(np.float32),
                     df.pH.to_numpy(np.float32)], 1)

    rep = {"test_sd": sd, "arms": {}}

    def fit(name, X):
        g = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_leaf_nodes=63,
            min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
            validation_fraction=0.1, n_iter_no_change=30, random_state=0)
        g.fit(X[tr], y[tr])
        t = rmse(g.predict(X[te]), y[te])
        r2 = 1 - (t / sd) ** 2
        rep["arms"][name] = dict(test=t, r2=r2, n_features=int(X.shape[1]))
        print(f"  {name:<40} test {t:.4f}   R2 {r2:+.4f}   [{X.shape[1]} feat]",
              flush=True)
        return t

    gm = float(y[tr].mean())
    t0 = rmse(np.full(len(te), gm), y[te])
    rep["arms"]["0 predict the training mean"] = dict(
        test=t0, r2=1 - (t0 / sd) ** 2, n_features=0)
    print(f"  {'0 predict the training mean':<40} test {t0:.4f}"
          f"   R2 {1-(t0/sd)**2:+.4f}   [0 feat]")

    fit("1 molecular weight ALONE", desc[:, :1])
    fit("2 six physicochemical descriptors", desc)
    fit("3 descriptors + T, pH", np.hstack([desc, cond]))
    t_full = fit("4 full Morgan 1024 + T, pH", np.hstack([lig, cond]))

    mw = rep["arms"]["1 molecular weight ALONE"]
    d6 = rep["arms"]["2 six physicochemical descriptors"]
    print(f"\n  --- how much of the Morgan model is trivial? ---")
    print(f"  molecular weight alone reaches "
          f"{100*mw['r2']/rep['arms']['4 full Morgan 1024 + T, pH']['r2']:.0f}%"
          f" of the full model's R2")
    print(f"  six descriptors reach          "
          f"{100*d6['r2']/rep['arms']['4 full Morgan 1024 + T, pH']['r2']:.0f}%"
          f" of the full model's R2")
    print(f"  1024 Morgan bits buy, over six descriptors: "
          f"{d6['test'] - t_full:+.4f} RMSE")
    out = ROOT / "results/trivial_controls.json"
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
