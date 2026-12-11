"""Memmap-backed CSR storage for the fingerprint families.

Why not scipy's .npz: the dense families are large (rdkit_path is 389M
nonzeros for 611,424 ligands, 1.9 GB as int32+uint8) and scipy's save/load
path needs the whole matrix resident, with a second copy while concatenating
blocks. This machine has 15.7 GB and has already died twice at 98% use.

Here each family is three files -- indptr (small, loaded whole), indices and
data (memmapped, never fully read). Rows are gathered per batch, which is the
only access pattern training needs.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class FamilyWriter:
    """Append rows to a family, holding only the current block."""

    def __init__(self, out_dir: Path, name: str, width: int):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.width = width
        self.indptr = [0]
        self._fi = (self.dir / f"{name}.indices.bin").open("wb")
        self._fd = (self.dir / f"{name}.data.bin").open("wb")

    def add(self, idx: np.ndarray, val: np.ndarray) -> None:
        self._fi.write(np.ascontiguousarray(idx, np.int32).tobytes())
        self._fd.write(np.ascontiguousarray(val, np.uint8).tobytes())
        self.indptr.append(self.indptr[-1] + len(idx))

    def close(self) -> dict:
        self._fi.close()
        self._fd.close()
        ip = np.asarray(self.indptr, np.int64)
        np.save(self.dir / f"{self.name}.indptr.npy", ip)
        meta = {"name": self.name, "rows": len(ip) - 1,
                "width": self.width, "nnz": int(ip[-1])}
        (self.dir / f"{self.name}.meta.json").write_text(
            json.dumps(meta), encoding="utf-8")
        return meta


class FamilyReader:
    """Random row access to a stored family, without loading it."""

    def __init__(self, out_dir: Path, name: str):
        d = Path(out_dir)
        self.meta = json.loads(
            (d / f"{name}.meta.json").read_text(encoding="utf-8"))
        self.width = int(self.meta["width"])
        self.rows = int(self.meta["rows"])
        self.indptr = np.load(d / f"{name}.indptr.npy")
        nnz = int(self.meta["nnz"])
        self.indices = np.memmap(d / f"{name}.indices.bin", np.int32, "r",
                                 shape=(nnz,)) if nnz else np.empty(0, np.int32)
        self.data = np.memmap(d / f"{name}.data.bin", np.uint8, "r",
                              shape=(nnz,)) if nnz else np.empty(0, np.uint8)

    def dense(self, rows: np.ndarray, out: np.ndarray | None = None
              ) -> np.ndarray:
        """Dense float32 block for the given row ids."""
        if out is None:
            out = np.zeros((len(rows), self.width), np.float32)
        else:
            out[:len(rows)] = 0.0
        ip = self.indptr
        for k, r in enumerate(rows):
            a, b = ip[r], ip[r + 1]
            if b > a:
                out[k, self.indices[a:b]] = self.data[a:b]
        return out[:len(rows)]


def exists(out_dir: Path, name: str) -> bool:
    return (Path(out_dir) / f"{name}.meta.json").exists()
