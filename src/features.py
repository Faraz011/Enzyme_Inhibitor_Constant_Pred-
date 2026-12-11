"""Cheap, generalizing featurization — the CPU baseline for the uncertainty work.

The plan's architecture uses frozen ESM-2 650M + ChemBERTa. That needs a CUDA
torch build and ~6 GB of model weights, so it is a deliberate second step.
This module provides a featurization that needs neither, runs on CPU in
minutes, and — crucially — **generalizes to unseen sequences and unseen
scaffolds**, so the cold-target and scaffold splits stay meaningful.

  ligand   Morgan (ECFP4) fingerprint, 2048 bits, radius 2, via RDKit
  protein  amino-acid composition (20) + dipeptide composition (400)
           + length descriptors (3)  =  423 dims

A learned per-sequence embedding table would be cheaper still (only 3,732
unique sequences) but would score zero on cold-target by construction, so it is
deliberately not used.

What this baseline is for: establishing whether the sigma head is calibrated
and ranks errors at all. Those are properties of the loss and the supervision,
not of the encoder, so they can be settled here. Absolute RMSE will improve
with real pLM embeddings; calibration behaviour should not change much.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {a: i for i, a in enumerate(AA)}
N_AA = len(AA)
PROTEIN_DIM = N_AA + N_AA * N_AA + 3
# 1024 rather than the conventional 2048: it halves both the dominant matmul
# and the fingerprint table (244,242 ligands would otherwise be 2 GB as
# float32). More bit collisions, acceptable for a baseline.
MORGAN_BITS = 1024
MORGAN_RADIUS = 2

try:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    _MORGAN = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_BITS)
    HAVE_RDKIT = True
except ImportError:  # pragma: no cover
    HAVE_RDKIT = False
    _MORGAN = None


def protein_features(seq: str) -> np.ndarray:
    """Composition features. Scale-free, so sequence length does not dominate."""
    out = np.zeros(PROTEIN_DIM, dtype=np.float32)
    if not isinstance(seq, str) or not seq:
        return out
    idx = [AA_IDX.get(c, -1) for c in seq]
    valid = [i for i in idx if i >= 0]
    n = len(valid)
    if n:
        counts = np.bincount(valid, minlength=N_AA).astype(np.float32)
        out[:N_AA] = counts / n
    # dipeptides over consecutive valid residues
    if n > 1:
        di = np.zeros(N_AA * N_AA, dtype=np.float32)
        prev = None
        total = 0
        for i in idx:
            if i < 0:
                prev = None
                continue
            if prev is not None:
                di[prev * N_AA + i] += 1.0
                total += 1
            prev = i
        if total:
            out[N_AA:N_AA + N_AA * N_AA] = di / total
    L = len(seq)
    out[-3] = np.log1p(L) / 10.0
    out[-2] = 1.0 if L > 1022 else 0.0  # beyond ESM-2 context
    out[-1] = float(len(valid)) / max(L, 1)  # fraction of standard residues
    return out


def ligand_features(smiles: str) -> np.ndarray:
    """Morgan bits as uint8 - the table is indexed per batch and cast there."""
    if not HAVE_RDKIT:
        raise RuntimeError("ligand features need rdkit: pip install rdkit")
    out = np.zeros(MORGAN_BITS, dtype=np.uint8)
    if not isinstance(smiles, str) or not smiles:
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out
    return _MORGAN.GetFingerprintAsNumPy(mol).astype(np.uint8)


def build_tables(sequences, smiles_list, verbose: bool = True):
    """Featurize unique sequences and ligands once; return lookup tables.

    Returns (seq_table, seq_index, lig_table, lig_index) so callers can map a
    row to its feature rows without recomputing per record — there are 563,731
    records over 3,732 sequences and 244,242 ligands.
    """
    seqs = list(dict.fromkeys(s for s in sequences if isinstance(s, str)))
    ligs = list(dict.fromkeys(s for s in smiles_list if isinstance(s, str)))
    if verbose:
        print(f"  featurizing {len(seqs):,} unique sequences ...", flush=True)
    seq_table = np.zeros((len(seqs), PROTEIN_DIM), dtype=np.float32)
    for i, s in enumerate(seqs):
        seq_table[i] = protein_features(s)
    if verbose:
        print(f"  featurizing {len(ligs):,} unique ligands ...", flush=True)
    lig_table = np.zeros((len(ligs), MORGAN_BITS), dtype=np.uint8)
    for i, s in enumerate(ligs):
        lig_table[i] = ligand_features(s)
        if verbose and i and i % 50_000 == 0:
            print(f"    {i:,} / {len(ligs):,}", flush=True)
    return (seq_table, {s: i for i, s in enumerate(seqs)},
            lig_table, {s: i for i, s in enumerate(ligs)})

def load_protein_embeddings(emb_dir, sequences=None, verbose: bool = True):
    """Load a cached pLM protein table in build_tables' own format.

    Returns (table, index) with the SAME contract as build_tables' first two
    outputs -- a float32 array and a {sequence: row} dict -- so a caller swaps
    representations by swapping these two values and changes nothing else.
    `src/encoders.py` writes the cache; see its --model flag.

    A sequence present in the data but absent from the cache is raised, not
    silently dropped: Batcher does `df["sequence"].map(index)`, so a miss
    becomes NaN and then an out-of-bounds or wrong feature row. Failing loudly
    here is the difference between a crash and a quietly invalid experiment.
    """
    import json

    emb_dir = Path(emb_dir)
    table = np.load(emb_dir / "protein.npy").astype(np.float32)
    keys = json.loads((emb_dir / "protein_keys.json").read_text(encoding="utf-8"))
    if len(keys) != len(table):
        raise ValueError(f"{emb_dir}: {len(keys):,} keys vs {len(table):,} rows")
    index = {s: i for i, s in enumerate(keys)}
    if sequences is not None:
        want = {s for s in sequences if isinstance(s, str)}
        missing = want - index.keys()
        if missing:
            raise KeyError(
                f"{emb_dir}: {len(missing):,} of {len(want):,} sequences are "
                f"not in the cache. Re-run src/encoders.py over the same "
                f"table, or pass the parquet these embeddings were built from. "
                f"First missing starts: {sorted(missing)[0][:40]!r}")
    if verbose:
        man = emb_dir / "manifest.json"
        name = ""
        if man.exists():
            try:
                name = json.loads(man.read_text(encoding="utf-8")).get(
                    "protein", {}).get("model", "")
            except Exception:
                pass
        print(f"  protein embeddings {table.shape} from {emb_dir}"
              f"{'  model ' + name if name else ''}", flush=True)
    return table, index
