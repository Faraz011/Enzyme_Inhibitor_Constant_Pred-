#!/usr/bin/env python
"""Build the nine representation families with bounded memory.

The first attempt held all 611,424 RDKit molecule objects for the whole run
and concatenated each family's index arrays in one step; rdkit_path alone
peaks near 3.7 GB that way, on top of the molecules, and the run died at 98%
memory use with nothing saved but the ligand index.

Here molecules are parsed per block and dropped, and each family streams
straight to disk through FamilyWriter, so peak memory is one block regardless
of family density. Re-parsing SMILES once per family costs minutes; losing the
run costs an hour.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.stdout.reconfigure(encoding="utf-8")

from rdkit import Chem, RDLogger                        # noqa: E402
from fingerprint_families import FAMILIES, DESC         # noqa: E402
import fpstore                                          # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles-from", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "data/processed/fingerprints")
    ap.add_argument("--families", default="all")
    ap.add_argument("--block", type=int, default=25000)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()

    if a.smiles_from.suffix == ".parquet":
        smi = pd.read_parquet(a.smiles_from, columns=["smiles"]).smiles
    else:
        smi = pd.Series(a.smiles_from.read_text(encoding="utf-8").splitlines())
    uniq = pd.unique(smi.astype(str))
    n = len(uniq)
    print(f"  {n:,} unique SMILES, blocks of {a.block:,}", flush=True)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"smiles": uniq}).to_parquet(
        a.out_dir / "ligand_index.parquet", index=False)

    names = [x for x in a.families.split(",") if x] \
        if a.families != "all" else list(FAMILIES) + ["descriptors"]

    for name in names:
        if name == "descriptors":
            dest = a.out_dir / "descriptors.npy"
            if a.skip_existing and dest.exists():
                print("  descriptors   present, skipping")
                continue
            D = np.lib.format.open_memmap(
                dest, mode="w+", dtype=np.float32, shape=(n, len(DESC)))
            for s0 in range(0, n, a.block):
                for i, s in enumerate(uniq[s0:s0 + a.block]):
                    m = Chem.MolFromSmiles(s)
                    if m is None:
                        continue
                    for j, (_, f) in enumerate(DESC):
                        try:
                            v = f(m)
                            D[s0 + i, j] = v if np.isfinite(v) else 0.0
                        except Exception:
                            pass
                D.flush()
                print(f"    descriptors  {min(s0 + a.block, n):>7,}/{n:,}",
                      flush=True)
            print(f"  descriptors   {D.shape}")
            del D
            continue

        if name not in FAMILIES:
            print(f"  !! unknown family {name!r}")
            continue
        if a.skip_existing and fpstore.exists(a.out_dir, name):
            print(f"  {name:<12}  present, skipping")
            continue

        width, fn = FAMILIES[name]
        w = fpstore.FamilyWriter(a.out_dir, name, width)
        empty_i = np.empty(0, np.int32)
        empty_v = np.empty(0, np.uint8)
        bad = 0
        for s0 in range(0, n, a.block):
            for s in uniq[s0:s0 + a.block]:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    bad += 1
                    w.add(empty_i, empty_v)
                    continue
                try:
                    idx, val = fn(m)
                except Exception:
                    idx, val = empty_i, empty_v
                w.add(idx, val)
            print(f"    {name:<12} {min(s0 + a.block, n):>7,}/{n:,}",
                  flush=True)
        meta = w.close()
        print(f"  {name:<12}  rows {meta['rows']:,}  width {meta['width']}  "
              f"nnz {meta['nnz']:,}  unparseable {bad:,}", flush=True)

    print(f"\n  wrote {a.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
