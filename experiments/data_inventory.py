"""Factual inventory of the table the models actually read. No modelling."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ROLE = {
    "exp_id": "id", "technique": "id", "cmpd_id": "id", "pbatch_id": "id",
    "prot_id": "id", "buffer_id": "id", "uniprot": "id",
    "Kb_obs": "label", "dH_obs": "label", "Kd_obs_M": "label",
    "pKd_obs": "label", "dH_int_key": "label",
    "pH": "condition", "T_C": "condition", "T_K": "condition",
    "smiles": "compound", "cmpd_name": "compound",
    "sequence": "protein", "prot_name": "protein", "isozyme": "protein",
    "pKa_cmpd": "constant", "dHa_cmpd": "constant",
    "pKa_Zn": "constant", "dHa_Zn": "constant",
    "pKa_buf": "constant", "dHa_buf": "constant",
    "pKa_cmpd_T_gap": "provenance", "dHa_cmpd_T_gap": "provenance",
    "pKa_Zn_T_gap": "provenance", "dHa_Zn_T_gap": "provenance",
    "buf_T_gap": "provenance",
    "reliability": "quality", "n_factor": "quality",
}


def main() -> None:
    p = ROOT / "data/processed/plbd_merged.parquet"
    d = pd.read_parquet(p)
    print(f"file   {p.relative_to(ROOT)}")
    print(f"size   {p.stat().st_size / 1e6:.2f} MB on disk")
    print(f"shape  {d.shape[0]:,} rows x {d.shape[1]} columns\n")

    print("=" * 78)
    print(f"{'column':18s} {'role':11s} {'dtype':8s} {'non-null':>9s} "
          f"{'distinct':>9s}  {'range or example'}")
    print("=" * 78)
    for c in d.columns:
        s = d[c]
        nn, nd = int(s.notna().sum()), int(s.nunique(dropna=True))
        if s.dtype.kind in "if":
            v = s.dropna()
            ex = (f"{v.min():.6g} .. {v.max():.6g}" if len(v) else "-")
        else:
            v = s.dropna().astype(str)
            ex = (v.iloc[0][:34] + ("..." if len(v.iloc[0]) > 34 else "")
                  if len(v) else "-")
        print(f"{c:18s} {ROLE.get(c, '?'):11s} {str(s.dtype):8s} "
              f"{nn:9,} {nd:9,}  {ex}")

    print("\n" + "=" * 78)
    print("ROWS")
    print("=" * 78)
    for t, g in d.groupby("technique"):
        print(f"  {t:4s} {len(g):6,} rows   {g.cmpd_id.nunique():4d} compounds"
              f"   {g.prot_id.nunique():3d} proteins"
              f"   dH on {int(g.dH_obs.notna().sum()):5,}")
    print(f"  ALL  {len(d):6,} rows   {d.cmpd_id.nunique():4d} compounds"
          f"   {d.prot_id.nunique():3d} proteins"
          f"   dH on {int(d.dH_obs.notna().sum()):5,}")

    print("\n  usable for the physics (every constant present):")
    need = ["dH_obs", "pH", "T_C", "pKa_cmpd", "dHa_cmpd", "pKa_Zn",
            "dHa_Zn", "dHa_buf"]
    print(f"    all 8 fields          {int(d[need].notna().all(1).sum()):6,}")
    print(f"    affinity + conditions "
          f"{int(d[['pKd_obs', 'pH', 'T_C', 'dHa_buf']].notna().all(1).sum()):6,}")

    print("\n" + "=" * 78)
    print("CONDITION COVERAGE  (what the closed form has to work with)")
    print("=" * 78)
    for c in ("T_C", "pH", "buffer_id"):
        v = sorted(d[c].dropna().unique())
        print(f"  {c:10s} {len(v):3d} distinct: "
              f"{str([round(x, 2) if isinstance(x, float) else x for x in v[:14]])[:62]}")
    print("\n  per technique:")
    for t, g in d.groupby("technique"):
        print(f"    {t}: T {g.T_C.nunique()} values, pH {g.pH.nunique()}, "
              f"buffers {g.buffer_id.nunique()}")

    print("\n" + "=" * 78)
    print("PROTEIN SIDE  -- sequence or structure?")
    print("=" * 78)
    print(f"  amino-acid sequence present on {int(d.sequence.notna().sum()):,}"
          f" of {len(d):,} rows")
    print(f"  distinct sequences            {d.sequence.nunique()}")
    print(f"  distinct UniProt accessions   {d.uniprot.nunique()}")
    seqs = d.sequence.dropna().unique()
    L = np.array([len(s) for s in seqs])
    print(f"  sequence length               {L.min()} .. {L.max()} "
          f"(mean {L.mean():.0f})")
    struct_cols = [c for c in d.columns if any(
        k in c.lower() for k in ("pdb", "struct", "coord", "xyz", "fold",
                                 "atom", "resid", "pocket"))]
    print(f"  structure-bearing columns     "
          f"{struct_cols if struct_cols else 'NONE -- no 3D data in the table'}")

    print("\n" + "=" * 78)
    print("WHAT THE MODEL ACTUALLY CONSUMES")
    print("=" * 78)
    print("""  compound  smiles -> 512 Morgan bits (radius 2), of which the
            informative ones are kept: 446 after dropping constant bits
  protein   sequence -> 23 numbers: 20 amino-acid composition fractions
            plus 3 length descriptors. Nothing else. No structure, no
            pocket, no pretrained embedding.
  pair      the two concatenated: 446 + 23 = 469 at ridge, 527 in the
            torch model which keeps all 512 bits
  physics   pH, T_C, pKa_cmpd, dHa_cmpd, pKa_Zn, dHa_Zn, dHa_buf -- passed
            to the closed form only, never to the encoder
  labels    pKd_obs everywhere; dH_obs where it exists; dH_int_key as a
            curated intrinsic enthalpy on 1,521 rows""")


if __name__ == "__main__":
    main()
