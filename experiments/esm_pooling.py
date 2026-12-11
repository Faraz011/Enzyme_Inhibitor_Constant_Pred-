#!/usr/bin/env python
"""ESM-2 with several fixed pooling schemes, to test 13.4's hypothesis.

13.4 proposed that whole-sequence MEAN pooling is what limits the protein
channel: averaging up to 1,022 residue vectors into one destroys binding-site
specificity, which would explain why 16.3 saw no benefit from scaling the model
18.6x -- both scales hit the same pooling, not the same representation limit.

That test was blocked on memory: per-residue states for 3,732 sequences at
1,280 dims need ~19.5 GB. The way round it is to never materialise them.
Pooling statistics are computed inside the forward pass and only the pooled
vectors are kept, so peak memory is one sequence's states.

Six statistics per dimension, over real residues only (special tokens and
padding excluded): mean, max, min, std, and the 25th/75th percentiles. Mean
reproduces the existing cache; the others are what mean pooling throws away.
A binding site is a small minority of residues, so if site-specific signal is
being averaged out, the extremes should carry what the mean does not.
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
sys.stdout.reconfigure(encoding="utf-8")

MODEL = "facebook/esm2_t12_35M_UR50D"
CONTEXT = 1022
STATS = ("mean", "max", "min", "std", "q25", "q75")


def pool(h: torch.Tensor) -> np.ndarray:
    """h is (n_residues, dim) for one sequence. Returns (len(STATS), dim)."""
    out = [h.mean(0), h.amax(0), h.amin(0)]
    out.append(h.std(0, unbiased=False) if h.shape[0] > 1
               else torch.zeros_like(h[0]))
    q = torch.quantile(h.float(), torch.tensor([0.25, 0.75]), dim=0)
    out.extend([q[0], q[1]])
    return torch.stack(out).cpu().numpy().astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data/processed/multiendpoint.parquet")
    ap.add_argument("--split", type=Path,
                    default=ROOT / "data/processed/cold_cluster_split.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "embeddings/esm2_35M_pooled")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--min-obs", type=int, default=5)
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    from transformers import AutoModel, AutoTokenizer

    df = pd.read_parquet(a.data, columns=["sequence", "endpoint", "pvalue"])
    split = json.load(open(a.split))
    ki = df.endpoint.to_numpy() == "ki"
    g = df.loc[ki].groupby("sequence").pvalue.size()
    seqs = [s for s in g[g >= a.min_obs].index if s in split]
    print(f"sequences to embed: {len(seqs):,} "
          f"(>= {a.min_obs} Ki rows, in the split)")
    print(f"length: median {int(np.median([len(s) for s in seqs]))}, "
          f"max {max(len(s) for s in seqs)}, "
          f"{sum(len(s) > CONTEXT for s in seqs):,} over the {CONTEXT} limit")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModel.from_pretrained(a.model).eval()
    dim = model.config.hidden_size
    print(f"{a.model}  hidden {dim}  -> {len(STATS)} stats x {dim} "
          f"= {len(STATS) * dim} features")

    out = np.lib.format.open_memmap(
        a.out_dir / "protein_pooled.npy", mode="w+",
        dtype=np.float32, shape=(len(seqs), len(STATS), dim))

    with torch.no_grad():
        for i, s in enumerate(seqs):
            enc = tok(s[:CONTEXT], return_tensors="pt",
                      add_special_tokens=True)
            h = model(**enc).last_hidden_state[0]
            # drop BOS/EOS so pooling sees residues only
            n = int(enc["attention_mask"][0].sum())
            out[i] = pool(h[1:n - 1] if n > 2 else h)
            if (i + 1) % 100 == 0 or i + 1 == len(seqs):
                print(f"  {i + 1:,}/{len(seqs):,}", flush=True)

    out.flush()
    (a.out_dir / "protein_keys.json").write_text(json.dumps(seqs))
    (a.out_dir / "manifest.json").write_text(json.dumps(
        {"model": a.model, "stats": list(STATS), "dim": dim,
         "n": len(seqs), "context": CONTEXT, "min_obs": a.min_obs}, indent=1))
    print(f"wrote {a.out_dir / 'protein_pooled.npy'}  {out.shape}")


if __name__ == "__main__":
    main()
