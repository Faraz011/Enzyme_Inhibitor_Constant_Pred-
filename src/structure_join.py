"""Attach the structural columns to the modelling table.

Inputs
    data/processed/plbd_structures.parquet   PLBD's structure<->thermo view
    data/processed/pdb_verified.parquet      parsed coordinates
    data/processed/plbd_merged.parquet       the table we model

Output
    data/processed/plbd_merged_struct.parquet

A (compound, protein) pair can have several structures. The aggregation rule
is best resolution wins, with the count kept so a later model can down-weight
pairs supported by one mediocre structure. Nothing here is a model feature
yet -- these are the raw per-pair quantities, deliberately left unscaled and
unimputed so that whatever consumes them has to decide explicitly what to do
about the rows with no structure, which are the large majority: 397 of 10,217
rows carry one (3.9%), and 178 of 1,186 ITC rows (15.0%). An earlier version of
this docstring said 76%, which does not reproduce from the table this script
writes -- the printed coverage block below is authoritative.

Usage:
    python -E -P src/structure_join.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUT = P / "plbd_merged_struct.parquet"

# Per-pair structural columns carried onto the modelling table.
#
# Grouped by which physics term they stand for, because the three terms need
# different treatment and the grouping is the documentation:
#
#   DESOLVATION    a real PDE (Poisson-Boltzmann). These are the GEOMETRY a
#                  solver consumes, not an energy. Clean: |r| < 0.09 against
#                  resolution.
#   WATER NETWORK  discrete site occupancy, no PDE. Carry the BRIDGING count;
#                  n_water_5a is kept only so the confound stays visible
#                  (r = -0.46 with resolution -- it is partly data quality).
#   HIS64          conformational sampling, no PDE. These are the
#                  crystallographic observable of it, and are defined only
#                  for the 151 of 223 structures that actually have HIS at
#                  position 64 -- it is isoform-specific, not universal.
GEOMETRY = ["pdb_id", "resolution", "n_structures_for_pair", "ligand",
            "n_ligand_atoms", "pocket_residues", "zn_ligand_dist",
            "n_protein_residues", "spacegroup", "struct_dbh_int",
            "struct_dbg_int"]
DESOLVATION = ["buried_sasa", "buried_frac", "buried_apolar",
               "buried_polar", "charge_env_descr", "n_charged_within_12a"]
WATER = ["n_water_bridging", "n_water_5a", "water_bfac_ratio"]
HIS64 = ["his64_present", "res64_identity", "his64_conf",
         "his64_ne2_zn_dist", "his64_lig_dist", "his64_bfac_ratio"]
CONFOUNDED = {"n_water_5a", "water_bfac_ratio"}

CARRY = GEOMETRY + DESOLVATION + WATER + HIS64


def main() -> None:
    for f in ("plbd_structures.parquet", "pdb_verified.parquet",
              "plbd_merged.parquet"):
        if not (P / f).exists():
            sys.exit(f"missing {P / f}")

    stx = pd.read_parquet(P / "plbd_structures.parquet")
    ver = pd.read_parquet(P / "pdb_verified.parquet")
    m = pd.read_parquet(P / "plbd_merged.parquet")

    # keep only structures that actually parsed, and that name a pair
    ver = ver[ver["format"] != "MISSING"]
    s = stx.merge(
        ver[["pdb_id", "ligand", "n_ligand_atoms", "pocket_residues",
             "zn_ligand_dist", "n_protein_residues",
             "spacegroup"]].drop_duplicates("pdb_id"),
        on="pdb_id", how="inner", validate="many_to_one")

    # the three non-thermodynamic physics terms
    phys_p = P / "structure_physics.parquet"
    if phys_p.exists():
        phys = pd.read_parquet(phys_p)
        cols = [c for c in DESOLVATION + WATER + HIS64 if c in phys.columns]
        s = s.merge(phys[["pdb_id"] + cols].drop_duplicates("pdb_id"),
                    on="pdb_id", how="left", validate="many_to_one")
        print(f"  merged {len(cols)} physics-term columns from "
              f"structure_physics.parquet")
    else:
        sys.exit("missing structure_physics.parquet; "
                 "run src/structure_physics.py first")
    s = s.dropna(subset=["compound_id", "protein_id"])
    s = s.rename(columns={"dbh_int": "struct_dbh_int",
                          "dbg_int": "struct_dbg_int"})
    print(f"structures usable and paired: {len(s)} rows, "
          f"{s['pdb_id'].nunique()} PDB ids")

    # best resolution per pair; keep how many there were
    s["n_structures_for_pair"] = s.groupby(
        ["compound_id", "protein_id"])["pdb_id"].transform("nunique")
    s = (s.sort_values("resolution", na_position="last")
          .drop_duplicates(["compound_id", "protein_id"], keep="first"))
    print(f"collapsed to {len(s)} distinct (compound, protein) pairs")

    key = ["compound_id", "protein_id"]
    s = s[key + [c for c in CARRY if c in s.columns]]
    m2 = m.merge(s, left_on=["cmpd_id", "prot_id"], right_on=key,
                 how="left", validate="many_to_one").drop(columns=key)
    assert len(m2) == len(m), "join changed the row count"
    m2["has_structure"] = m2["pdb_id"].notna()

    itc = m2[m2["dH_obs"].notna()]
    print("\nCOVERAGE OF THE MODELLING TABLE")
    print(f"  all rows        {int(m2['has_structure'].sum()):5d} of "
          f"{len(m2)}  ({100*m2['has_structure'].mean():.1f}%)")
    print(f"  ITC rows        {int(itc['has_structure'].sum()):5d} of "
          f"{len(itc)}  ({100*itc['has_structure'].mean():.1f}%)")
    for name, sub in (("all", m2), ("ITC", itc)):
        g = sub[sub["has_structure"]].groupby(["cmpd_id", "prot_id"]).ngroups
        print(f"  distinct {name:3s} pairs with a structure   {g}")

    print("\nBY ISOZYME (ITC rows)")
    t = itc.groupby("isozyme").agg(
        rows=("has_structure", "size"),
        with_struct=("has_structure", "sum")).sort_values(
        "with_struct", ascending=False)
    t["pct"] = (100 * t["with_struct"] / t["rows"]).round(0)
    for iso, r in t.head(12).iterrows():
        print(f"  {str(iso)[:12]:14s} {int(r['with_struct']):4d} / "
              f"{int(r['rows']):4d}  ({int(r['pct'])}%)")

    got = m2[m2["has_structure"]]
    for title, cols in (("GEOMETRY", ["resolution", "n_ligand_atoms",
                                      "pocket_residues", "zn_ligand_dist",
                                      "n_structures_for_pair"]),
                        ("1. DESOLVATION -- a PDE; these are its geometry",
                         DESOLVATION),
                        ("2. WATER NETWORK -- discrete sites, no PDE",
                         WATER),
                        ("3. HIS64 -- conformational, no PDE", HIS64)):
        print(f"\n{title}")
        for c in cols:
            if c not in got.columns:
                continue
            v = pd.to_numeric(got[c], errors="coerce").dropna()
            if not len(v):
                vc = got[c].dropna()
                if len(vc):
                    print(f"  {c:22s} " + ", ".join(
                        f"{k}={n}" for k, n in
                        vc.value_counts().head(5).items()))
                continue
            flag = "  [confounded with resolution]" if c in CONFOUNDED else ""
            print(f"  {c:22s} median {v.median():8.3f}  "
                  f"range {v.min():.3f}-{v.max():.3f}  n={len(v)}{flag}")

    print("\nCONSISTENCY OF THE THREE TERMS")
    hp = got["his64_present"]
    print(f"  rows where His64 even exists        "
          f"{int(hp.fillna(False).sum())} of {len(got)}  -- residue 64 is "
          f"isoform-specific")
    if "res64_identity" in got:
        print("  residue 64 across those rows:       " + ", ".join(
            f"{k}({n})" for k, n in
            got["res64_identity"].dropna().value_counts().head(6).items()))
    print(f"  rows with desolvation geometry      "
          f"{int(got['buried_sasa'].notna().sum())} of {len(got)}")
    print(f"  rows with a bridging-water count    "
          f"{int(got['n_water_bridging'].notna().sum())} of {len(got)}")
    print("  -> the three terms have DIFFERENT support. Any model using "
          "them\n     needs a per-term missingness indicator, not one "
          "has_structure flag.")

    # the subset that matters most: structure AND calorimetry
    gold = itc[itc["has_structure"]]
    print(f"\nTHE GOLD SUBSET -- structure + dH + Kb")
    print(f"  rows {len(gold)}, "
          f"pairs {gold.groupby(['cmpd_id','prot_id']).ngroups}, "
          f"compounds {gold['cmpd_id'].nunique()}, "
          f"isozymes {gold['isozyme'].nunique()}")
    w = pd.to_numeric(gold["n_water_bridging"], errors="coerce").dropna()
    b = pd.to_numeric(gold["buried_apolar"], errors="coerce").dropna()
    print(f"  bridging waters:  median {w.median():.0f}, "
          f"range {w.min():.0f}-{w.max():.0f}")
    print(f"  apolar burial:    median {b.median():.0f} A2, "
          f"range {b.min():.0f}-{b.max():.0f}")
    print("  Both are per-pair quantities with no route from SMILES. Apolar"
          "\n  burial is the one that should move dCp, and it is the column"
          "\n  the confound check cleared.")

    # A feature that barely varies cannot carry signal, however physical it
    # is. Say so here rather than discovering it after a training run.
    print("\nVARIANCE WARNING")
    for c in ("his64_conf", "n_water_bridging"):
        v = gold[c].dropna()
        if not len(v):
            continue
        top = v.value_counts(normalize=True).iloc[0]
        note = "  <-- near-constant, little to learn from" if top > 0.85 \
            else ""
        print(f"  {c:18s} most common value is {100*top:.0f}% of rows{note}")
    print("  His64 sits 'out' in almost every complex, which is expected:"
          "\n  a sulfonamide displaces the zinc water and pushes it out. The"
          "\n  term is real physics and a nearly useless feature HERE.")

    m2.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}  "
          f"({len(m2)} rows x {len(m2.columns)} cols, "
          f"+{len(m2.columns) - len(m.columns)} new)")


if __name__ == "__main__":
    main()
