#!/usr/bin/env python
"""Does the protein representation contribute anything on a pan-enzyme split?

We lag a published competitor on pan-enzyme Ki (R2 0.575 vs 0.639). Before
blaming optimisation, test the cheaper and more damaging hypothesis: that the
423-dim handcrafted protein descriptors carry almost no usable signal, so the
model is effectively a ligand-only QSAR that cannot tell two enzymes apart.

Three arms, identical in every other respect (same rows, same seed, same
epochs, same ladder rung):

  full     the real protein descriptors
  blind    protein features zeroed -- the model can use ligand (+T, pH) only
  shuffled protein descriptors permuted ACROSS DISTINCT SEQUENCES, so each
           enzyme keeps a consistent but WRONG descriptor vector

`blind` and `shuffled` differ in an important way. Blind removes enzyme
identity entirely. Shuffled keeps identity perfectly usable as an arbitrary
label -- a lookup key -- while destroying the biochemical meaning of the
descriptor values. So:

  full ~= blind      the protein side contributes nothing at all
  full ~= shuffled   the descriptors work only as enzyme ID, not as biology,
                     and a protein language model would be the fix
  full >  both       the descriptors carry real transferable signal

That second case is the one plain concatenation cannot distinguish on its own,
and it is the likeliest outcome worth knowing about.

Caveat recorded up front: if the shared setting is undertrained, all three arms
are undertrained equally, so the RANKING is informative even though the
absolute RMSEs are not final.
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
from features import build_tables, load_protein_embeddings  # noqa: E402
from model import KiModel, count_params                # noqa: E402


def run(b, tr, va, te, epochs, lr, seed, tag):
    cfg = T.LADDER["A"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = KiModel(b.seq_tab.shape[1], b.lig_tab.shape[1],
                use_conditions=cfg["use_conditions"],
                heteroscedastic=cfg["heteroscedastic"],
                use_pH_layer=cfg["use_pH_layer"])
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        trl = T.run_epoch(m, b, tr, cfg, opt, rng=rng)
        val = T.run_epoch(m, b, va, cfg, None)
        if val < best:
            best, best_state = val, {k: v.clone()
                                     for k, v in m.state_dict().items()}
        sched.step()
        print(f"    [{tag}] epoch {ep:2d}  train {trl:8.4f}  val {val:8.4f}"
              f"{'  *' if val == best else ''}", flush=True)
    m.load_state_dict(best_state)
    mu, _ = T.predict(m, b, te)
    y = b.y[te]
    rmse = float(np.sqrt(np.mean((mu - y) ** 2)))
    return dict(rmse=rmse, r2=float(1 - (rmse / np.std(y)) ** 2),
                val=float(best), params=count_params(m))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=120_000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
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
                    help="dir of cached pLM embeddings from src/encoders.py; "
                         "omit to use the handcrafted descriptors")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/protein_ablation.json")
    a = ap.parse_args()

    cols = ["smiles", "sequence", "T_K", "pH", "pKi", "censored", "censor_dir",
            "T_observed", "pH_observed", "value_propagated",
            "replicate_mask", "multi_mask", "pair_id"]
    if a.split not in cols:
        cols.append(a.split)
    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet",
                         columns=cols)
    if a.split_file:
        import json as _json
        fold = _json.loads(a.split_file.read_text(encoding="utf-8"))
        df = df[df.sequence.isin(fold.keys())].reset_index(drop=True)
        df[a.split] = df.sequence.map(fold)
    df = df[df[a.split].notna()].reset_index(drop=True)
    if len(df) > a.rows:
        keep = np.random.default_rng(a.seed).choice(len(df), a.rows,
                                                    replace=False)
        df = df.iloc[np.sort(keep)].reset_index(drop=True)
    df, _ = T.collapse_propagated(df)
    sp = df[a.split]
    tr = np.flatnonzero(sp.eq("train").to_numpy())
    va = np.flatnonzero(sp.eq("val").to_numpy())
    te = np.flatnonzero(sp.eq("test").to_numpy())
    print(f"  rows {len(df):,}   train {len(tr):,}  val {len(va):,} "
          f"test {len(te):,}   unique seqs {df.sequence.nunique():,}"
          f"   unique ligands {df.smiles.nunique():,}")

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    if a.protein_emb:
        seq_tab, seq_idx = load_protein_embeddings(a.protein_emb, df.sequence)
        # Standardise per dimension. The handcrafted table and a pLM table
        # differ by orders of magnitude in scale, and `self.prot` is a Linear
        # before its LayerNorm, so without this the two representations would
        # also be a comparison of initialisation scales.
        mu, sd = seq_tab.mean(0), seq_tab.std(0)
        sd[sd < 1e-8] = 1.0
        seq_tab = (seq_tab - mu) / sd
    print(f"  seq_tab {seq_tab.shape}   lig_tab {lig_tab.shape}")
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    y_te_sd = float(np.std(b.y[te]))
    print(f"  test label sd {y_te_sd:.3f}", flush=True)

    rngp = np.random.default_rng(a.seed + 1)
    perm = rngp.permutation(len(seq_tab))
    arms = {
        "full": seq_tab,
        "blind": np.zeros_like(seq_tab),
        "shuffled": seq_tab[perm],
    }
    out = dict(rows=len(df), n_test=len(te), test_sd=y_te_sd,
               protein=str(a.protein_emb) if a.protein_emb else "handcrafted",
               split=(str(a.split_file) if a.split_file else a.split),
               epochs=a.epochs, seq_dim=int(seq_tab.shape[1]),
               n_seqs=int(df.sequence.nunique()), arms={})
    for tag, tab in arms.items():
        print(f"\n=== arm '{tag}' ===", flush=True)
        b.seq_tab = tab
        out["arms"][tag] = run(b, tr, va, te, a.epochs, a.lr, a.seed, tag)
        r = out["arms"][tag]
        print(f"  [{tag}] test RMSE {r['rmse']:.4f}   R2 {r['r2']:+.4f}",
              flush=True)

    f, bl, sh = (out["arms"][k]["rmse"] for k in ("full", "blind", "shuffled"))
    print("\n  --- what the protein side is worth ---")
    print(f"    full {f:.4f}   blind {bl:.4f}   shuffled {sh:.4f}")
    print(f"    protein side total (blind - full)        {bl - f:+.4f}")
    print(f"    biochemical content (shuffled - full)    {sh - f:+.4f}")
    print(f"    enzyme-ID alone  (blind - shuffled)      {bl - sh:+.4f}")
    print(f"    noise floor for reference                 0.0470")
    out["deltas"] = {"protein_total": bl - f, "biochemical": sh - f,
                     "identity_only": bl - sh}
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
