"""Phase 1 - the five splits from stage2 §4.

Hard rule, enforced by assertion in every split: **all records for a given
(sequence, SMILES) pair live in the same fold.** BindingDB has multiple records
per pair by design, and splitting them leaks the replicate structure that
L_multi depends on - see results/PHASE0B_FINDINGS.md §4 and §8.

    | split        | construction                      | tests              |
    | random       | pair-level random                 | comparability only |
    | cold_target  | hold out whole sequences          | unseen enzymes     |
    | scaffold     | Murcko scaffold, cold-drug        | unseen chemotypes  |
    | temperature  | train 20-30 C, test >35 or <15    | the central claim  |
    | pH           | train 6.5-7.5, test outside       | secondary claim    |

Caveat on cold_target: the plan calls for >=30% identity clustering with
MMseqs2. MMseqs2 is not used here; sequences are grouped by exact identity, so
close homologs can still straddle the split and the cold-target number is
therefore **optimistic**. `--identity-clusters` accepts a precomputed
cluster-assignment TSV to fix this; generate it with
`mmseqs easy-cluster --min-seq-id 0.3`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PAIR_KEYS = ["smiles", "sequence"]

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:  # pragma: no cover
    HAVE_RDKIT = False


def murcko(smiles: str) -> str:
    """Bemis-Murcko scaffold; falls back to the whole molecule."""
    if not HAVE_RDKIT:
        raise RuntimeError("scaffold split needs rdkit: pip install rdkit")
    try:
        s = MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
        return s or smiles
    except Exception:
        return smiles


def _assign_by_group(df: pd.DataFrame, group: pd.Series, fracs, seed: int):
    """Assign whole groups to train/val/test, largest groups placed first so
    the realised proportions stay close to the requested ones."""
    rng = np.random.default_rng(seed)
    sizes = group.value_counts()
    keys = sizes.index.to_numpy()
    rng.shuffle(keys)
    # largest-first bin packing against target row counts
    order = sorted(keys, key=lambda k: -sizes[k])
    targets = np.array(fracs) * len(df)
    filled = np.zeros(3)
    where = {}
    for k in order:
        i = int(np.argmax(targets - filled))
        where[k] = ["train", "val", "test"][i]
        filled[i] += sizes[k]
    return group.map(where)


def split_random(df, seed=0, fracs=(0.8, 0.1, 0.1)):
    return _assign_by_group(df, df["pair_key"], fracs, seed)


def split_cold_target(df, seed=0, fracs=(0.8, 0.1, 0.1), clusters=None):
    key = df["seq_cluster"] if clusters is not None else df["sequence"]
    return _assign_by_group(df, key, fracs, seed)


def split_scaffold(df, seed=0, fracs=(0.8, 0.1, 0.1)):
    return _assign_by_group(df, df["scaffold"], fracs, seed)


def split_condition(df, col, train_lo, train_hi, observed_col):
    """Hold out the tails of a condition. Rows without the condition observed
    are excluded entirely (NaN), because an imputed value carries no
    information about extrapolation."""
    out = pd.Series(pd.NA, index=df.index, dtype="object")
    ok = df[observed_col].astype(bool)
    inside = ok & df[col].between(train_lo, train_hi)
    outside = ok & ~df[col].between(train_lo, train_hi)
    out[inside] = "train"
    out[outside] = "test"
    return out


def enforce_pair_integrity(df: pd.DataFrame, col: str) -> None:
    """A pair must never appear in two folds."""
    sub = df[df[col].notna()]
    if sub.empty:
        return
    bad = sub.groupby("pair_key")[col].nunique()
    offenders = bad[bad > 1]
    if len(offenders):
        raise AssertionError(
            f"{col}: {len(offenders)} pairs straddle folds, e.g. "
            f"{offenders.index[0]!r}. This leaks replicate structure.")


def build(df: pd.DataFrame, seed: int = 0, clusters: dict | None = None) -> dict:
    df = df.copy()
    df["pair_key"] = (df["smiles"].astype(str) + "||" + df["sequence"].astype(str))
    if clusters is not None:
        df["seq_cluster"] = df["sequence"].map(clusters).fillna(df["sequence"])

    summary: dict = {"rows": int(len(df)),
                     "pairs": int(df["pair_key"].nunique()),
                     "seq_clusters_supplied": clusters is not None}

    df["split_random"] = split_random(df, seed)
    df["split_cold_target"] = split_cold_target(df, seed, clusters=clusters)

    if HAVE_RDKIT:
        uniq = pd.Series(df["smiles"].unique())
        mapping = dict(zip(uniq, uniq.map(murcko)))
        df["scaffold"] = df["smiles"].map(mapping)
        df["split_scaffold"] = split_scaffold(df, seed)
        summary["unique_scaffolds"] = int(df["scaffold"].nunique())
    else:
        print("WARNING: rdkit missing - scaffold split skipped")
        df["split_scaffold"] = pd.NA

    # the two extrapolation splits. These intentionally do NOT hold the
    # pair-integrity property: a pair measured at both 25 C and 40 C must
    # appear in train and test, since that is exactly what is being tested.
    df["split_temperature"] = split_condition(df, "T_K", 293.15, 303.15, "T_observed")
    df["split_pH"] = split_condition(df, "pH", 6.5, 7.5, "pH_observed")

    for c in ["split_random", "split_cold_target", "split_scaffold"]:
        if df[c].notna().any():
            enforce_pair_integrity(df, c)

    for c in [c for c in df.columns if c.startswith("split_")]:
        counts = df[c].value_counts(dropna=True).to_dict()
        summary[c] = {k: int(v) for k, v in counts.items()}
        summary[c]["excluded"] = int(df[c].isna().sum())
    return {"frame": df, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path,
                    help="cleaned parquet from src/preprocess.py")
    ap.add_argument("--out", type=Path,
                    default=Path("data/processed/ki_splits.parquet"))
    ap.add_argument("--summary", type=Path,
                    default=Path("data/processed/splits_summary.json"))
    ap.add_argument("--identity-clusters", type=Path, default=None,
                    help="TSV of <representative>\\t<member> from "
                         "`mmseqs easy-cluster --min-seq-id 0.3`")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/preprocess.py first.",
              file=sys.stderr)
        return 2

    clusters = None
    if args.identity_clusters and args.identity_clusters.exists():
        cl = pd.read_csv(args.identity_clusters, sep="\t", header=None,
                         names=["rep", "member"], dtype=str)
        clusters = dict(zip(cl["member"], cl["rep"]))
        print(f"  loaded {len(clusters):,} sequence-cluster assignments")
    else:
        print("NOTE: no identity clusters supplied - cold-target holds out "
              "EXACT sequences only, so homologs may leak and the number is "
              "optimistic. See the module docstring.")

    df = pd.read_parquet(args.path)
    res = build(df, seed=args.seed, clusters=clusters)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    res["frame"].to_parquet(args.out, index=False)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(res["summary"], indent=2), encoding="utf-8")

    print("=" * 60)
    print("SPLITS")
    print("=" * 60)
    print(json.dumps(res["summary"], indent=2))
    print(f"  frame   -> {args.out}")
    print(f"  summary -> {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
