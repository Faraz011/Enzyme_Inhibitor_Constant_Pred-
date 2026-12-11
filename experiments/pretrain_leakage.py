"""Would pretraining the ligand encoder on BindingDB leak into PLBD's tests?

The cold_compound split holds a compound out of PLBD training to ask whether
the model generalises to a molecule it has never seen. If that same molecule
sits in BindingDB with an affinity label, and the ligand encoder was
pretrained there, then the encoder HAS seen it -- and the split no longer
measures what it claims to.

So the question is simply how many PLBD compounds occur in BindingDB.
Compared on canonical SMILES, since the two sources write structures
differently.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
ROOT = Path(__file__).resolve().parents[1]


def canon(s: str) -> str | None:
    if not isinstance(s, str) or not s:
        return None
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m is not None else None


def main() -> None:
    plbd = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet",
                           columns=["cmpd_id", "smiles", "technique"])
    bdb = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet",
                          columns=["smiles", "target", "pKi"])

    p_uni = plbd.drop_duplicates("cmpd_id")
    p_can = {c for c in (canon(s) for s in p_uni.smiles) if c}
    print(f"PLBD      {len(p_uni)} compounds -> {len(p_can)} canonical")

    is_ca = bdb.target.fillna("").str.contains("arbonic anhydrase", case=False)
    print(f"BindingDB {bdb.smiles.nunique():,} compounds "
          f"({bdb[is_ca].smiles.nunique():,} on carbonic anhydrase)")

    print("\ncanonicalising BindingDB (this is the slow part)...")
    b_all = {}
    for s in bdb.smiles.unique():
        c = canon(s)
        if c:
            b_all[c] = s
    print(f"  {len(b_all):,} canonical structures")

    b_ca = {c for c in (canon(s) for s in bdb.loc[is_ca, "smiles"].unique())
            if c}

    hit_all = p_can & set(b_all)
    hit_ca = p_can & b_ca
    print(f"\nPLBD compounds also in BindingDB")
    print(f"  anywhere in BindingDB     {len(hit_all):4d} of {len(p_can)}"
          f"   ({len(hit_all) / len(p_can):.1%})")
    print(f"  in its carbonic anhydrase {len(hit_ca):4d} of {len(p_can)}"
          f"   ({len(hit_ca) / len(p_can):.1%})")

    # how much of PLBD's ROWS do the overlapping compounds account for?
    p_uni = p_uni.assign(can=[canon(s) for s in p_uni.smiles])
    overlap_ids = set(p_uni.loc[p_uni.can.isin(hit_all), "cmpd_id"])
    rows = plbd.cmpd_id.isin(overlap_ids)
    itc = rows & (plbd.technique == "ITC")
    print(f"\n  PLBD rows on an overlapping compound: {int(rows.sum()):,}"
          f" of {len(plbd):,}  ({rows.mean():.1%})")
    print(f"  PLBD ITC rows (the ones ever scored): {int(itc.sum()):,}"
          f" of {int((plbd.technique == 'ITC').sum()):,}")

    print(f"""
CONSEQUENCE
  {len(hit_all)} of {len(p_can)} PLBD compounds appear in BindingDB, so pretraining on
  BindingDB unmodified would put {rows.mean():.0%} of PLBD's rows -- and
  {itc.sum() / max((plbd.technique == 'ITC').sum(), 1):.0%} of the ITC rows that
  are actually scored -- into the encoder's training set. cold_compound
  would stop being a cold-compound test.

  Fix: drop every PLBD compound from the pretraining corpus. That costs
  {len(hit_all):,} of {len(b_all):,} BindingDB structures ({len(hit_all) / len(b_all):.2%}), which is
  nothing, and it makes every PLBD split safe no matter which rule is used
  -- so one pretrained encoder serves all six splits.""")


if __name__ == "__main__":
    main()
