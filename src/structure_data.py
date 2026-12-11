"""Ingest PLBD's crystal structures and join them to the modelling table.

PLBD carries two tables we had never pulled:

    crystal_structure          226 rows -- PDB id, resolution, R/R-free
    structure_thermodynamics   263 rows -- a view joining pdb_id to
                               compound_id, protein_id and the measured
                               dG_obs / dG_int / dH_int / Kd for that pair

The second is the useful one: it is PLBD's own structure-to-thermodynamics
join, so a row means "for this (compound, protein) pair there is both a
crystal structure and a measurement". That is the ternary data the physics
inventory in results/spec.html argues for -- desolvation boundaries and
ordered-water networks are properties of protein, ligand and solvent
together, and none of them is recoverable from SMILES.

The API caps a page at 100 rows and pages with `offset`, which is why this
loops rather than passing a large limit (a large limit is silently ignored).

Usage:
    python -E -P src/structure_data.py                   # fetch + join
    python -E -P src/structure_data.py --cache-only      # reuse snapshot
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "plbd_kinetics"      # same snapshot directory
OUT = ROOT / "data" / "processed" / "plbd_structures.parquet"
MERGED = ROOT / "data" / "processed" / "plbd_merged.parquet"

BASE = "https://plbd.org/db/main"
PAGE = 100
TABLES = ("crystal_structure", "structure_thermodynamics")
UA = "plbd-structure-ingest/1.0"


def fetch_table(name: str, pause: float = 0.5) -> list[dict]:
    """Page through one PLBD table. The API ignores `limit`; `offset` works."""
    rows: list[dict] = []
    offset = 0
    while True:
        url = f"{BASE}/{name}?offset={offset}"
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r:
            body = json.load(r)
        batch = body["data"]
        rows.extend(batch)
        total = body["metadata"].get("data_matched")
        print(f"    {name}: {len(rows)}/{total}")
        if len(batch) < PAGE:
            break
        offset += PAGE
        time.sleep(pause)
    return rows


def snapshot(cache_only: bool) -> dict[str, list[dict]]:
    RAW.mkdir(parents=True, exist_ok=True)
    out = {}
    for t in TABLES:
        p = RAW / f"{t}.ndjson"
        if cache_only or p.exists() and cache_only:
            pass
        if cache_only:
            if not p.exists():
                sys.exit(f"--cache-only but {p} is missing")
            out[t] = [json.loads(l) for l in p.read_text(encoding="utf-8")
                      .splitlines() if l.strip()]
            print(f"    {t}: {len(out[t])} rows from cache")
            continue
        rows = fetch_table(t)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n",
                     encoding="utf-8")
        out[t] = rows
    return out


def deref(v):
    """PLBD nests foreign keys as {id, type, attributes}. Take the id."""
    if isinstance(v, dict):
        a = v.get("attributes")
        if isinstance(a, dict) and "id" in a:
            return a["id"]
        return v.get("id")
    return v


def flatten(rows: list[dict], keep: tuple[str, ...]) -> pd.DataFrame:
    recs = []
    for r in rows:
        a = r["attributes"]
        rec = {"row_id": r["id"]}
        for k in keep:
            rec[k] = deref(a.get(k))
        recs.append(rec)
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-only", action="store_true",
                    help="reuse the snapshot in data/raw/plbd_kinetics")
    args = ap.parse_args()

    print("Fetching PLBD structure tables")
    tabs = snapshot(args.cache_only)

    cs = flatten(tabs["crystal_structure"],
                 ("label", "name", "pdb_id", "resolution", "r_cryst",
                  "r_free", "completeness", "multiplicity", "reliability",
                  "compound_batch_id", "protein_batch_id", "notes"))
    stx = flatten(tabs["structure_thermodynamics"],
                  ("label", "name", "pdb_id", "resolution", "compound_id",
                   "compound_name", "compound_batch_id", "protein_id",
                   "protein_name", "protein_group", "protein_batch_id",
                   "dbg_obs", "dbg_int", "dbh_int", "kd_obs", "kd_int",
                   "t_itc", "t_tsa"))

    print(f"\n  crystal_structure        {len(cs)} rows, "
          f"{cs['pdb_id'].nunique()} distinct PDB ids")
    print(f"  structure_thermodynamics {len(stx)} rows, "
          f"{stx['pdb_id'].nunique()} distinct PDB ids")

    # structure_thermodynamics has the ids; crystal_structure has the
    # crystallographic quality columns. Merge on label, which both carry.
    qual = cs[["label", "r_cryst", "r_free", "completeness", "multiplicity",
               "reliability"]]
    df = stx.merge(qual, on="label", how="left", validate="many_to_one")
    assert len(df) == len(stx), "label merge changed the row count"

    for c in ("resolution", "r_cryst", "r_free", "dbg_obs", "dbg_int",
              "dbh_int", "kd_obs", "kd_int", "t_itc", "t_tsa"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("compound_id", "protein_id", "compound_batch_id",
              "protein_batch_id"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    # ---- what does it cover of the table we actually model? --------------
    m = pd.read_parquet(MERGED)
    itc = m[m["dH_obs"].notna()]
    our_pairs = set(zip(m["cmpd_id"].astype("Int64"),
                        m["prot_id"].astype("Int64")))
    itc_pairs = set(zip(itc["cmpd_id"].astype("Int64"),
                        itc["prot_id"].astype("Int64")))
    df["pair"] = list(zip(df["compound_id"], df["protein_id"]))
    df["in_our_table"] = df["pair"].isin(our_pairs)
    df["in_itc_subset"] = df["pair"].isin(itc_pairs)
    df = df.drop(columns=["pair"])

    print("\n  COVERAGE OF THE MODELLING TABLE")
    print(f"    structure rows whose exact pair we model      "
          f"{int(df['in_our_table'].sum())} of {len(df)}")
    print(f"    ...and that pair has calorimetry              "
          f"{int(df['in_itc_subset'].sum())}")
    n_pairs = len(df.loc[df["in_our_table"],
                         ["compound_id", "protein_id"]].drop_duplicates())
    print(f"    distinct modelled pairs with a structure      {n_pairs}")
    print(f"    distinct compounds                            "
          f"{df['compound_id'].nunique()}")
    print(f"    distinct proteins                             "
          f"{df['protein_id'].nunique()}")

    print("\n  PLBD's OWN THERMODYNAMICS ON THESE ROWS (answer-key columns)")
    for c in ("dbg_obs", "dbg_int", "dbh_int", "kd_obs", "kd_int"):
        print(f"    {c:9s} non-null {int(df[c].notna().sum()):4d}/{len(df)}")

    print("\n  RESOLUTION")
    r = df["resolution"].dropna()
    print(f"    {r.min():.2f} - {r.max():.2f} A, median {r.median():.2f}, "
          f"{int((r < 1.5).sum())} below 1.5 A")

    print("\n  PROTEIN GROUPS")
    for g, n in df["protein_group"].value_counts().head(12).items():
        print(f"    {str(g)[:46]:48s} {n}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\n  wrote {OUT.relative_to(ROOT)}  "
          f"({len(df)} rows x {len(df.columns)} cols)")

    ids = sorted(set(df["pdb_id"].dropna()) | set(cs["pdb_id"].dropna()))
    idp = RAW / "pdb_ids.txt"
    idp.write_text("\n".join(ids) + "\n", encoding="utf-8")
    print(f"  wrote {idp.relative_to(ROOT)}  ({len(ids)} PDB ids)")


if __name__ == "__main__":
    main()
