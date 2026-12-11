#!/usr/bin/env python
"""Nine ligand representation families, one file each.

Section 18.8 step 2. The measured lever in STORM is representation DIVERSITY
(+0.0411 Pearson over a matched single-representation ensemble), not
representation size -- which is consistent with everything this project has
measured: scaling the protein encoder 18.6x moved the cold signal by 0.0001
(Section 16.3), while six trivial descriptors already recover 78% of the cold
R^2 (Section 18.5). Diversity is the untested axis.

Two substitutions, recorded because they are deviations from the published
recipe: RDKit ships neither Klekota-Roth nor PubChem keys, so MACCS (167
structural keys) stands in for Klekota-Roth and the pattern fingerprint stands
in for PubChem. Both are substructure-key families, so the diversity argument
survives, but the specific published effect size does not transfer. Mordred is
not installed either, so the descriptor family is RDKit's 217.

Counts are clipped to 255 and stored as uint8 CSR: at ~1.3M unique ligands a
dense float32 copy of one 2048-dim family alone would be ~10 GB.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

from rdkit import Chem, RDLogger                              # noqa: E402
from rdkit.Chem import rdFingerprintGenerator as rfg          # noqa: E402
from rdkit.Chem import rdMolDescriptors as rdmd               # noqa: E402
from rdkit.Chem import Descriptors, rdmolops                  # noqa: E402
from rdkit.Avalon import pyAvalonTools                        # noqa: E402

RDLogger.DisableLog("rdApp.*")

NBITS = 2048


def _gen_counts(gen, mol, n):
    """Count vector as (indices, values) with counts clipped to uint8 range."""
    fp = gen.GetCountFingerprint(mol)
    d = fp.GetNonzeroElements()
    if not d:
        return np.empty(0, np.int32), np.empty(0, np.uint8)
    idx = np.fromiter(d.keys(), np.int64, len(d)) % n
    val = np.clip(np.fromiter(d.values(), np.int64, len(d)), 0, 255)
    return idx.astype(np.int32), val.astype(np.uint8)


def _bits(fp, n):
    idx = np.array(list(fp.GetOnBits()), np.int32) if hasattr(fp, "GetOnBits") \
        else np.nonzero(np.frombuffer(bytes(fp.ToBitString(), "ascii"),
                                      np.uint8) - ord("0"))[0].astype(np.int32)
    return idx, np.ones(len(idx), np.uint8)


MORGAN = rfg.GetMorganGenerator(radius=2, fpSize=NBITS)
FMORGAN = rfg.GetMorganGenerator(
    radius=2, fpSize=NBITS,
    atomInvariantsGenerator=rfg.GetMorganFeatureAtomInvGen())
RDKFP = rfg.GetRDKitFPGenerator(fpSize=NBITS)
APAIR = rfg.GetAtomPairGenerator(fpSize=NBITS)
TTORS = rfg.GetTopologicalTorsionGenerator(fpSize=NBITS)

# name -> (width, callable(mol) -> (indices, uint8 values))
FAMILIES = {
    "morgan":     (NBITS, lambda m: _gen_counts(MORGAN, m, NBITS)),
    "fmorgan":    (NBITS, lambda m: _gen_counts(FMORGAN, m, NBITS)),
    "rdkit_path": (NBITS, lambda m: _gen_counts(RDKFP, m, NBITS)),
    "atom_pair":  (NBITS, lambda m: _gen_counts(APAIR, m, NBITS)),
    "torsion":    (NBITS, lambda m: _gen_counts(TTORS, m, NBITS)),
    "avalon":     (1024, lambda m: _bits(
        pyAvalonTools.GetAvalonFP(m, nBits=1024), 1024)),
    "maccs":      (167, lambda m: _bits(rdmd.GetMACCSKeysFingerprint(m), 167)),
    "pattern":    (NBITS, lambda m: _bits(
        rdmolops.PatternFingerprint(m, fpSize=NBITS), NBITS)),
}

DESC = [(n, f) for n, f in Descriptors._descList]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles-from", type=Path, required=True,
                    help="parquet with a 'smiles' column, or a .txt of SMILES")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "data/processed/fingerprints")
    ap.add_argument("--families", default="all")
    a = ap.parse_args()

    if a.smiles_from.suffix == ".parquet":
        smi = pd.read_parquet(a.smiles_from, columns=["smiles"]).smiles
    else:
        smi = pd.Series(a.smiles_from.read_text(
            encoding="utf-8").splitlines())
    uniq = pd.Index(pd.unique(smi.astype(str)))
    print(f"  {len(smi):,} rows -> {len(uniq):,} unique SMILES")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.Series(uniq, name="smiles").to_frame().to_parquet(
        a.out_dir / "ligand_index.parquet", index=False)

    mols = np.empty(len(uniq), dtype=object)
    bad = 0
    for i, s in enumerate(uniq):
        m = Chem.MolFromSmiles(s)
        mols[i] = m
        if m is None:
            bad += 1
        if (i + 1) % 100000 == 0:
            print(f"    parsed {i + 1:,}", flush=True)
    print(f"  unparseable: {bad:,}")

    names = list(FAMILIES) if a.families == "all" else a.families.split(",")
    for name in names:
        if name not in FAMILIES:
            print(f"  !! unknown family {name!r}, skipping")
            continue
        width, fn = FAMILIES[name]
        indptr = np.zeros(len(uniq) + 1, np.int64)
        all_i, all_v = [], []
        for i, m in enumerate(mols):
            if m is None:
                indptr[i + 1] = indptr[i]
                continue
            try:
                idx, val = fn(m)
            except Exception:
                idx, val = np.empty(0, np.int32), np.empty(0, np.uint8)
            all_i.append(idx)
            all_v.append(val)
            indptr[i + 1] = indptr[i] + len(idx)
        M = sparse.csr_matrix(
            (np.concatenate(all_v) if all_v else np.empty(0, np.uint8),
             np.concatenate(all_i) if all_i else np.empty(0, np.int32),
             indptr), shape=(len(uniq), width), dtype=np.uint8)
        sparse.save_npz(a.out_dir / f"{name}.npz", M)
        print(f"  {name:<12} {M.shape}  nnz {M.nnz:,}  "
              f"density {M.nnz / (M.shape[0] * M.shape[1]):.4f}")

    if a.families in ("all", "descriptors"):
        D = np.zeros((len(uniq), len(DESC)), np.float32)
        for i, m in enumerate(mols):
            if m is None:
                continue
            for j, (_, f) in enumerate(DESC):
                try:
                    v = f(m)
                    D[i, j] = v if np.isfinite(v) else 0.0
                except Exception:
                    pass
            if (i + 1) % 50000 == 0:
                print(f"    descriptors {i + 1:,}", flush=True)
        np.save(a.out_dir / "descriptors.npy", D)
        print(f"  descriptors  {D.shape}")

    print(f"\n  wrote {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
