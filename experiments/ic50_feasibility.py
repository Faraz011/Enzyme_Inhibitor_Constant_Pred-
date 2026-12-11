#!/usr/bin/env python
"""Is the unused IC50 half of the BindingDB export usable as auxiliary data?

We train on Ki only (622,787 raw rows). The same export on disk holds a much
larger IC50 block that has never been touched. Before any transfer-learning
work, three things decide whether it is worth anything:

  1. how many IC50 rows actually carry a sequence, a SMILES and a value
  2. how much the IC50 protein set OVERLAPS our Ki protein set -- auxiliary
     data on different targets helps the encoder, data on the SAME targets can
     help the prediction directly
  3. whether the two endpoints agree where they meet. IC50 depends on substrate
     concentration through Cheng-Prusoff, so pooling them is only defensible if
     the measured offset on shared (protein, ligand) pairs is small and stable.
     That offset is measurable here and is the thing that decides pooling vs a
     separate head.

Run with -I and pass the archive path as an argument: it is downloaded data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import audit                                            # noqa: E402
from audit import numeric, open_table, resolve_columns   # noqa: E402


def h8(x: str) -> bytes:
    """8-byte digest. Sequences run to 7,182 characters and there are millions
    of rows, so string keys would cost gigabytes of RAM for no benefit."""
    return hashlib.blake2b(x.encode("utf-8", "replace"), digest_size=8).digest()


def pair_key(seq: str, smi: str) -> bytes:
    """Digest of the pair. Hashing each side separately avoids needing any
    in-band separator at all, so no delimiter can collide with the data."""
    return h8(h8(seq).hex() + h8(smi).hex())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--chunk", type=int, default=50_000,
                    help="rows per chunk. audit.py defaults to 500,000, which "
                         "runs out of memory here: the sequence column holds "
                         "strings up to 7,182 characters, so a chunk is "
                         "hundreds of MB before pandas overhead.")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/ic50_feasibility.json")
    a = ap.parse_args()
    audit.CHUNK = int(a.chunk)   # reader() reads this at call time

    header, reader = open_table(a.archive)
    cmap = resolve_columns(header)
    print(f"  resolved columns: {json.dumps({k: v for k, v in cmap.items() if v}, indent=0)[:400]}")

    seq_c, smi_c = cmap.get("sequence"), cmap.get("smiles")
    ki_c = cmap.get("ki")
    ic_c = cmap.get("ic50")
    print(f"  Cheng-Prusoff inputs present?  "
          f"Km: {cmap.get('km') or 'ABSENT'}   "
          f"substrate conc: {cmap.get('substrate_conc') or 'ABSENT'}")
    need = [c for c in (seq_c, smi_c, ki_c, ic_c) if c]
    print(f"  streaming {len(need)} columns ...", flush=True)

    n = 0
    ki_rows = ic_rows = 0
    ki_full = ic_full = 0
    ki_prot: set[str] = set()
    ic_prot: set[str] = set()
    pairs_ki: dict[tuple, float] = {}
    pairs_ic: dict[tuple, float] = {}
    for chunk in reader(usecols=need):
        n += len(chunk)
        s = chunk[seq_c].fillna("")
        m = chunk[smi_c].fillna("")
        for col, cnt_rows, cnt_full, prot, store in (
                (ki_c, "ki", "ki", ki_prot, pairs_ki),
                (ic_c, "ic", "ic", ic_prot, pairs_ic)):
            if not col:
                continue
            v = numeric(chunk[col])
            ok = v.notna()
            if col == ki_c:
                ki_rows += int(ok.sum())
            else:
                ic_rows += int(ok.sum())
            full = ok & s.str.len().gt(0) & m.str.len().gt(0)
            if col == ki_c:
                ki_full += int(full.sum())
            else:
                ic_full += int(full.sum())
            idx = np.flatnonzero(full.to_numpy())
            if len(idx):
                prot.update(h8(x) for x in s.iloc[idx])
                pk = 9.0 - np.log10(np.clip(v.iloc[idx].to_numpy(float),
                                            1e-12, None))
                for seq, smi, val in zip(s.iloc[idx], m.iloc[idx], pk):
                    store.setdefault(pair_key(seq, smi), float(val))
        if n % 500_000 < len(chunk):
            print(f"    {n:,} rows  ki {ki_full:,}  ic50 {ic_full:,}", flush=True)

    shared = pairs_ki.keys() & pairs_ic.keys()
    d = np.array([pairs_ki[k] - pairs_ic[k] for k in shared]) if shared else np.array([])
    out = dict(total_rows=n, ki_values=ki_rows, ic50_values=ic_rows,
               ki_usable=ki_full, ic50_usable=ic_full,
               ki_proteins=len(ki_prot), ic50_proteins=len(ic_prot),
               proteins_shared=len(ki_prot & ic_prot),
               ic50_proteins_new=len(ic_prot - ki_prot),
               shared_pairs=len(shared))
    print(f"\n  total rows            {n:,}")
    print(f"  Ki   values           {ki_rows:,}   usable (seq+smiles) {ki_full:,}")
    print(f"  IC50 values           {ic_rows:,}   usable (seq+smiles) {ic_full:,}")
    print(f"  proteins: Ki {len(ki_prot):,}   IC50 {len(ic_prot):,}   "
          f"shared {len(ki_prot & ic_prot):,}   IC50-only {len(ic_prot - ki_prot):,}")
    if len(d):
        out.update(offset_mean=float(d.mean()), offset_median=float(np.median(d)),
                   offset_sd=float(d.std()),
                   offset_iqr=[float(np.quantile(d, .25)), float(np.quantile(d, .75))])
        print(f"\n  {len(shared):,} (protein, ligand) pairs measured BOTH ways")
        print(f"  pKi - pIC50:  mean {d.mean():+.3f}   median {np.median(d):+.3f}"
              f"   sd {d.std():.3f}   IQR [{np.quantile(d,.25):+.3f}, "
              f"{np.quantile(d,.75):+.3f}]")
        print(f"  |offset| <= 0.5: {100*np.mean(np.abs(d)<=0.5):.1f}%   "
              f"<= 1.0: {100*np.mean(np.abs(d)<=1.0):.1f}%")
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
