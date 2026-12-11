"""Does the spec still describe the data? Check every number, not the prose.

results/spec.html carries roughly thirty numeric claims about the dataset.
Three ingests have landed since most of them were written -- the kinetic
tables, the structures, and the three non-thermodynamic physics terms -- and
numbers that were right when written go stale silently. This recomputes each
claim from the parquet files and prints PASS or MISMATCH.

A MISMATCH is not automatically an error in the spec. The usual cause is two
defensible definitions of the same quantity, and the useful output is which
definition reproduces the stated number. So where a claim depends on how a
"pair" is counted, this tries every reasonable key and says which one fits.

Usage:
    python -E -P experiments/consistency_check.py
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"

FAILS: list[str] = []


def check(label: str, claimed, got, tol=0) -> None:
    if isinstance(claimed, (int, float)) and isinstance(got, (int, float)):
        ok = abs(claimed - got) <= tol
    else:
        ok = claimed == got
    tag = "PASS    " if ok else "MISMATCH"
    if not ok:
        FAILS.append(label)
    extra = "" if ok else f"   <-- spec says {claimed}"
    print(f"  {tag}  {label:46s} {got}{extra}")


def rule(t: str) -> None:
    print("\n" + "=" * 78)
    print(t)
    print("=" * 78)


def main() -> None:
    need = ["plbd_merged.parquet", "plbd_merged_struct.parquet",
            "structure_physics.parquet", "pdb_verified.parquet",
            "plbd_structures.parquet"]
    for f in need:
        if not (P / f).exists():
            sys.exit(f"missing {P / f}")

    m = pd.read_parquet(P / "plbd_merged.parquet")
    ms = pd.read_parquet(P / "plbd_merged_struct.parquet")
    sp = pd.read_parquet(P / "structure_physics.parquet")
    ver = pd.read_parquet(P / "pdb_verified.parquet")
    stx = pd.read_parquet(P / "plbd_structures.parquet")

    itc = m[m["technique"] == "ITC"]
    dh = m[m["dH_obs"].notna()]

    rule("1. ROW AND COMPOUND COUNTS")
    check("total rows in plbd_merged", 10217, len(m))
    check("ITC rows (technique == ITC)", 1217, len(itc))
    check("rows with a measured dH", 1186, len(dh))
    # The spec's "727" is the PRETRAINING EXCLUSION list, which it states as
    # "727 of 735" -- the compounds whose structure resolved well enough to
    # exclude from BindingDB. It is not the table's compound count. Checking
    # it against cmpd_id looked like a spec error and is not one.
    check("distinct cmpd_id", 735, m["cmpd_id"].nunique())
    check("distinct SMILES", 728, m["smiles"].nunique())
    check("compounds among ITC rows", 199, itc["cmpd_id"].nunique())

    rule("2. CONDITION REPLICATION -- which pair key reproduces the spec?")
    print("  The spec says: 686 calorimetry pairs, 635 (92.6%) at one")
    print("  temperature, 51 with two or more, 13 with three or more,")
    print("  29 pairs (4.2%) with more than one pH.\n")
    keys = {
        "(cmpd_id, prot_id)": ["cmpd_id", "prot_id"],
        "(cmpd_id, pbatch_id)": ["cmpd_id", "pbatch_id"],
        "(smiles, sequence)": ["smiles", "sequence"],
        "(cmpd_id, isozyme)": ["cmpd_id", "isozyme"],
    }
    subsets = {"technique == ITC": itc, "dH_obs not null": dh}
    best = None
    print(f"  {'subset':18s} {'pair key':22s} {'pairs':>6s} {'1 T':>5s} "
          f"{'>=2 T':>6s} {'>=3 T':>6s} {'>1 pH':>6s}")
    print("  " + "-" * 74)
    for sname, sub in subsets.items():
        for kname, k in keys.items():
            g = sub.groupby(k, dropna=True)
            nT = g["T_C"].nunique()
            nP = g["pH"].nunique()
            row = (len(nT), int((nT == 1).sum()), int((nT >= 2).sum()),
                   int((nT >= 3).sum()), int((nP > 1).sum()))
            hit = (row[0] == 686 and row[1] == 635 and row[2] == 51
                   and row[3] == 13 and row[4] == 29)
            if hit:
                best = (sname, kname)
            print(f"  {sname:18s} {kname:22s} {row[0]:6d} {row[1]:5d} "
                  f"{row[2]:6d} {row[3]:6d} {row[4]:6d}"
                  + ("   <-- reproduces the spec" if hit else ""))
    if best:
        print(f"\n  The spec's numbers come from {best[1]} on "
              f"'{best[0]}'.")
        print("  That definition should be stated in the spec, because "
              "the\n  obvious alternative gives a different denominator.")
    else:
        print("\n  NO key reproduces all five numbers. The spec's "
              "replication\n  figures need recomputing and restating.")
        FAILS.append("replication figures irreproducible")

    rule("3. TEMPERATURE AND BUFFER GRID")
    temps = sorted(itc["T_C"].dropna().unique())
    check("distinct ITC temperatures", 9, len(temps))
    print(f"            values: {[float(t) for t in temps]}")
    check("distinct buffers in the table", 15, m["buffer_id"].nunique())

    rule("4. STRUCTURES -- claims added this session")
    check("PDB ids from PLBD", 226, stx["pdb_id"].nunique())
    check("structures that parsed", 223,
          int((ver["format"] != "MISSING").sum()))
    check("physics terms computed", 223, len(sp))
    check("resolution agrees with PLBD", 204,
          int((((ver["file_resolution"] - ver["resolution"]).abs())
               <= 0.051).sum()))
    gold = ms[ms["dH_obs"].notna() & ms["has_structure"]]
    check("gold rows (structure + dH + Kb)", 178, len(gold))
    check("gold pairs", 92, gold.groupby(["cmpd_id", "prot_id"]).ngroups)
    check("ITC rows with an exact-pair structure", 178,
          int(ms[ms["dH_obs"].notna()]["has_structure"].sum()))

    rule("5. THE THREE NON-THERMODYNAMIC TERMS -- support and usability")
    print("  Each term has different support. A single has_structure flag")
    print("  would silently impute two of them.\n")
    for term, col in (("desolvation geometry", "buried_sasa"),
                      ("water network (bridging)", "n_water_bridging"),
                      ("His64 conformation", "his64_ne2_zn_dist")):
        n = int(ms[col].notna().sum()) if col in ms else 0
        ni = int(ms[ms["dH_obs"].notna()][col].notna().sum()) \
            if col in ms else 0
        print(f"  {term:26s} {n:5d} of {len(ms)} rows   "
              f"{ni:4d} of {len(dh)} ITC rows")
    if "res64_identity" in ms:
        v = ms["res64_identity"].dropna().value_counts()
        print("\n  residue 64 identity across structural rows: "
              + ", ".join(f"{k}={n}" for k, n in v.head(6).items()))
        print("  His64 is ISOFORM-SPECIFIC. The spec's inventory calls it")
        print("  'active-site side-chain dynamics, His64 in particular' "
              "without\n  saying it is absent from most isoforms here.")

    rule("6. ISOZYME COVERAGE -- is the structural data where the ITC is?")
    t = dh.groupby("isozyme").size().rename("itc_rows").to_frame()
    g = (ms[ms["dH_obs"].notna() & ms["has_structure"]]
         .groupby("isozyme").size().rename("with_struct"))
    t = t.join(g).fillna(0).sort_values("itc_rows", ascending=False)
    print(f"  {'isozyme':12s} {'ITC rows':>9s} {'w/ structure':>13s} "
          f"{'%':>5s}")
    print("  " + "-" * 44)
    for iso, r in t.head(12).iterrows():
        pct = 100 * r["with_struct"] / r["itc_rows"]
        flag = "  <-- no structural support" if r["with_struct"] == 0 else ""
        print(f"  {str(iso)[:12]:12s} {int(r['itc_rows']):9d} "
              f"{int(r['with_struct']):13d} {pct:4.0f}%{flag}")
    zero = t[t["with_struct"] == 0]
    print(f"\n  {int(zero['itc_rows'].sum())} ITC rows "
          f"({100*zero['itc_rows'].sum()/len(dh):.0f}%) sit on isozymes with "
          f"NO structure\n  in the exact-pair join. Any structural term is "
          f"missing-not-at-random\n  by isoform, which is the split variable. "
          f"That has to be stated.")

    rule("VERDICT")
    if FAILS:
        print(f"  {len(FAILS)} claim(s) need attention:")
        for f in FAILS:
            print(f"    - {f}")
    else:
        print("  Every checked claim reproduces from the data.")


if __name__ == "__main__":
    main()
