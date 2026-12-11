#!/usr/bin/env python
"""An honest cold-target split: cluster sequences by similarity, then hold out
whole clusters.

Every cold-target number in this project is measured on `split_cold_target`,
which `src/splits.py` builds by exact-sequence holdout. §13.3 measured what
that is worth: test sequences sit at median cosine 0.9846 from their nearest
training sequence in ESM-2 space and 40.5% exceed 0.99. Near-duplicates are
split across folds, so "unseen enzyme" is not what is being measured.
`requirements.txt` already flagged the fix as `mmseqs easy-cluster
--min-seq-id 0.3`, and mmseqs is not installable here.

So: 3-mer Jaccard similarity and **connected components** at a threshold. The
k-mer route is what the published protein-cluster splits use (Chung et al. use
3-mer Jaccard at 0.40 for exactly this), and connected components -- rather
than the sphere exclusion they describe -- is the conservative choice: it
guarantees that EVERY cross-fold sequence pair has Jaccard below the
threshold, where sphere exclusion only bounds distance to a cluster seed.

k-mer Jaccard is a similarity proxy, not an alignment. It cannot be quoted as
"% sequence identity". What it can do, and all that is claimed here, is
separate folds by a measurable similarity bound that exact-sequence holdout
does not impose at all.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

K = 3
RATIO = {"train": 8, "val": 1, "test": 1}


def kmer_matrix(seqs, k=K):
    """Binary sequence x k-mer presence matrix, sparse."""
    vocab: dict[str, int] = {}
    rows, cols = [], []
    for i, s in enumerate(seqs):
        seen = {s[j:j + k] for j in range(len(s) - k + 1)}
        for km in seen:
            c = vocab.setdefault(km, len(vocab))
            rows.append(i)
            cols.append(c)
    m = sparse.csr_matrix(
        (np.ones(len(rows), np.float32), (rows, cols)),
        shape=(len(seqs), len(vocab)))
    return m, len(vocab)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.40,
                    help="3-mer Jaccard at or above which two sequences are "
                         "linked into the same cluster")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/cold_cluster_split.json")
    a = ap.parse_args()

    df = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet",
                         columns=["sequence", "pKi"])
    df = df[df.sequence.notna()]
    seqs = list(dict.fromkeys(df.sequence))
    n_rows = Counter(df.sequence)
    print(f"  {len(seqs):,} unique sequences over {len(df):,} rows", flush=True)

    M, V = kmer_matrix(seqs)
    sizes = np.asarray(M.sum(1)).ravel()
    print(f"  {V:,} distinct {K}-mers, mean {sizes.mean():.0f} per sequence",
          flush=True)

    inter = (M @ M.T).toarray()
    union = sizes[:, None] + sizes[None, :] - inter
    J = inter / np.maximum(union, 1.0)
    np.fill_diagonal(J, 1.0)

    adj = sparse.csr_matrix(J >= a.threshold)
    n_cl, labels = connected_components(adj, directed=False)
    print(f"  threshold {a.threshold}: {n_cl:,} clusters", flush=True)
    cl_sizes = Counter(labels.tolist())
    big = cl_sizes.most_common(5)
    print(f"  largest clusters (sequences): {big}")

    # rows per cluster, then largest-first packing into 8:1:1 by ROW count
    cl_rows: dict[int, int] = {}
    cl_seqs: dict[int, list[str]] = {}
    for s, lab in zip(seqs, labels):
        cl_rows[lab] = cl_rows.get(lab, 0) + n_rows[s]
        cl_seqs.setdefault(lab, []).append(s)
    total = sum(cl_rows.values())
    target = {k: total * v / sum(RATIO.values()) for k, v in RATIO.items()}
    have = {k: 0 for k in RATIO}
    assign: dict[int, str] = {}
    for lab, cnt in sorted(cl_rows.items(), key=lambda kv: -kv[1]):
        fold = max(RATIO, key=lambda f: target[f] - have[f])
        assign[lab] = fold
        have[fold] += cnt
    print(f"  rows per fold: " + "  ".join(
        f"{f} {have[f]:,} ({100*have[f]/total:.1f}%)" for f in RATIO))

    out = {s: assign[lab] for s, lab in zip(seqs, labels)}
    a.out.write_text(json.dumps(out), encoding="utf-8")
    meta = {"threshold": a.threshold, "k": K, "n_clusters": int(n_cl),
            "n_sequences": len(seqs), "rows_per_fold": have,
            "max_cross_fold_jaccard": None}

    # the guarantee, verified rather than asserted
    fold_of = np.array([assign[l] for l in labels])
    worst, pair = 0.0, None
    for f1 in RATIO:
        for f2 in RATIO:
            if f1 >= f2:
                continue
            i = np.flatnonzero(fold_of == f1)
            j = np.flatnonzero(fold_of == f2)
            if not len(i) or not len(j):
                continue
            sub = J[np.ix_(i, j)]
            m = float(sub.max())
            if m > worst:
                worst, pair = m, (f1, f2)
    meta["max_cross_fold_jaccard"] = worst
    print(f"  max cross-fold 3-mer Jaccard: {worst:.4f} ({pair}) "
          f"-- must be < {a.threshold}")
    assert worst < a.threshold, "connected components did not separate folds"
    (a.out.with_suffix(".meta.json")).write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
