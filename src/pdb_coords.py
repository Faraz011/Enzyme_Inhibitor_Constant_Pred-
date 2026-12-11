"""Download the PDB coordinates for PLBD's structures and verify them.

src/structure_data.py gives us 226 PDB ids with PLBD's own thermodynamics
attached. This fetches the coordinates from RCSB and checks that each file is
what PLBD says it is, then extracts the few structural quantities that the
physics inventory in results/spec.html identifies as unreachable from SMILES:

    the bound ligand's identity and size
    whether the catalytic zinc is resolved
    the active-site residues within 5 A of the ligand
    THE ORDERED WATERS within 5 A of the ligand

That last one is the point. The spec's inventory lists the ordered water
network as having no closed form and no driving variable in our data, and
cites the finding that small substituent changes relocate ligands outright
through their interaction with it. A water count is a crude proxy for it, but
it is a proxy that exists only once coordinates are on disk, and it is a
per-pair number the encoder currently cannot see at all.

No structure-parsing library is installed, and PDB is a fixed-column format,
so the parser here is deliberately minimal and explicit about the columns it
reads. Files are treated as untrusted downloaded data: parsed as text, never
executed, and kept in their own directory.

Usage:
    python -E -P src/pdb_coords.py                 # download then verify
    python -E -P src/pdb_coords.py --verify-only
"""
from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IDS = ROOT / "data" / "raw" / "plbd_kinetics" / "pdb_ids.txt"
PDBDIR = ROOT / "data" / "raw" / "pdb"
STRUCT = ROOT / "data" / "processed" / "plbd_structures.parquet"
OUT = ROOT / "data" / "processed" / "pdb_verified.parquet"

RCSB = "https://files.rcsb.org/download/{}.pdb"
RCSB_CIF = "https://files.rcsb.org/download/{}.cif"
UA = "plbd-structure-ingest/1.0"

POCKET_CUTOFF = 5.0      # A, ligand heavy atom to residue heavy atom

# HETATM residues that are solvent, cryoprotectant, buffer or ion rather
# than the inhibitor. Anything not here and not water is a ligand candidate.
NOT_LIGAND = {
    "HOH", "DOD", "WAT",                                    # water
    "ZN", "NA", "K", "MG", "CA", "MN", "FE", "CU", "NI",    # ions
    "CL", "BR", "IOD", "F", "SO4", "PO4", "NO3", "NH4",
    "GOL", "EDO", "PEG", "PGE", "1PE", "2PE", "P6G", "MPD",  # cryo
    "DMS", "DMSO", "ACT", "ACY", "FMT", "CIT", "TLA", "MLA",
    "TRS", "MES", "EPE", "IMD", "BME", "SIN", "SCN", "AZI",
    "BCT", "CO2", "CO3", "HCO3", "UNX", "UNL",
}


# ----------------------------------------------------------------- download
def download(ids: list[str], pause: float = 0.25) -> dict[str, str]:
    PDBDIR.mkdir(parents=True, exist_ok=True)
    status = {}
    for i, pid in enumerate(ids, 1):
        pdb, cif = PDBDIR / f"{pid}.pdb", PDBDIR / f"{pid}.cif"
        if pdb.exists() and pdb.stat().st_size > 0:
            status[pid] = "cached-pdb"
            continue
        if cif.exists() and cif.stat().st_size > 0:
            status[pid] = "cached-cif"
            continue
        got = None
        for url, dest, tag in ((RCSB.format(pid), pdb, "pdb"),
                               (RCSB_CIF.format(pid), cif, "cif")):
            for attempt in range(3):
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": UA})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        data = r.read()
                    if data:
                        dest.write_bytes(data)
                        got = tag
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 404:
                        break                       # try the other format
                    time.sleep(1.5 * (attempt + 1))
                except Exception:
                    time.sleep(1.5 * (attempt + 1))
            if got:
                break
        status[pid] = got or "FAILED"
        if i % 25 == 0 or i == len(ids):
            print(f"    {i}/{len(ids)}")
        time.sleep(pause)
    return status


# ------------------------------------------------------------------- parser
def parse_pdb(text: str) -> dict:
    """Minimal fixed-column PDB reader. Columns per the PDB 3.30 spec."""
    prot, het, water, zinc = [], {}, [], []
    resolution, spacegroup = None, None
    chains = set()
    for line in text.splitlines():
        rec = line[:6]
        if rec == "REMARK" and line[6:10].strip() == "2" \
                and "RESOLUTION." in line:
            # "REMARK   2 RESOLUTION.    1.50 ANGSTROMS." -- take the token
            # AFTER the keyword. Scanning the whole line for the first
            # float picks up the remark number 2 instead, which silently
            # sets every resolution to 2.0.
            tail = line.split("RESOLUTION.", 1)[1].split()
            if tail:
                try:
                    resolution = float(tail[0])
                except ValueError:
                    resolution = None
        elif rec == "CRYST1":
            spacegroup = line[55:66].strip() or None
        elif rec in ("ATOM  ", "HETATM"):
            if len(line) < 54:
                continue
            alt = line[16]
            if alt not in (" ", "A"):
                continue                      # one conformer only
            resname = line[17:20].strip()
            elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
            if elem == "H" or elem == "D":
                continue                      # heavy atoms only
            try:
                xyz = (float(line[30:38]), float(line[38:46]),
                       float(line[46:54]))
            except ValueError:
                continue
            chain, resseq = line[21], line[22:27].strip()
            if rec == "ATOM  ":
                prot.append((chain, resname, resseq, xyz))
                chains.add(chain)
            elif resname in ("HOH", "DOD", "WAT"):
                water.append(xyz)
            elif resname == "ZN" or elem == "ZN":
                zinc.append(xyz)
            elif resname not in NOT_LIGAND:
                het.setdefault((resname, chain, resseq), []).append(xyz)
    return {"prot": prot, "het": het, "water": water, "zinc": zinc,
            "resolution": resolution, "spacegroup": spacegroup,
            "chains": "".join(sorted(chains))}


def parse_cif(text: str) -> dict:
    """Fallback for entries with no PDB-format file: the _atom_site loop."""
    lines = text.splitlines()
    cols, rows, i = [], [], 0
    resolution, spacegroup = None, None
    for line in lines:
        s = line.strip()
        if s.startswith("_refine.ls_d_res_high"):
            try:
                resolution = float(s.split()[-1])
            except ValueError:
                pass
        elif s.startswith("_symmetry.space_group_name_H-M"):
            spacegroup = s.split(None, 1)[-1].strip().strip("'\"") or None
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j, hdr = i + 1, []
            while j < len(lines) and lines[j].strip().startswith("_"):
                hdr.append(lines[j].strip())
                j += 1
            if hdr and hdr[0].startswith("_atom_site."):
                cols = [h.split(".", 1)[1] for h in hdr]
                while j < len(lines) and not lines[j].startswith(("#",
                                                                  "loop_")):
                    if lines[j].strip():
                        rows.append(lines[j].split())
                    j += 1
                break
            i = j
        else:
            i += 1
    if not cols:
        return {"prot": [], "het": {}, "water": [], "zinc": [],
                "resolution": resolution, "spacegroup": spacegroup,
                "chains": ""}
    ix = {c: k for k, c in enumerate(cols)}
    need = ("group_PDB", "label_atom_id", "label_comp_id", "Cartn_x",
            "Cartn_y", "Cartn_z", "type_symbol")
    if any(n not in ix for n in need):
        return {"prot": [], "het": {}, "water": [], "zinc": [],
                "resolution": resolution, "spacegroup": spacegroup,
                "chains": ""}
    prot, het, water, zinc, chains = [], {}, [], [], set()
    ch_k = ix.get("auth_asym_id", ix.get("label_asym_id"))
    rs_k = ix.get("auth_seq_id", ix.get("label_seq_id"))
    alt_k = ix.get("label_alt_id")
    for r in rows:
        if len(r) <= max(ix.values()):
            continue
        if alt_k is not None and r[alt_k] not in (".", "?", "A"):
            continue
        elem = r[ix["type_symbol"]].upper()
        if elem in ("H", "D"):
            continue
        try:
            xyz = (float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]),
                   float(r[ix["Cartn_z"]]))
        except ValueError:
            continue
        resname = r[ix["label_comp_id"]].strip().upper()
        chain = r[ch_k] if ch_k is not None else "A"
        resseq = r[rs_k] if rs_k is not None else "0"
        if r[ix["group_PDB"]] == "ATOM":
            prot.append((chain, resname, resseq, xyz))
            chains.add(chain)
        elif resname in ("HOH", "DOD", "WAT"):
            water.append(xyz)
        elif resname == "ZN" or elem == "ZN":
            zinc.append(xyz)
        elif resname not in NOT_LIGAND:
            het.setdefault((resname, chain, resseq), []).append(xyz)
    return {"prot": prot, "het": het, "water": water, "zinc": zinc,
            "resolution": resolution, "spacegroup": spacegroup,
            "chains": "".join(sorted(chains))}


# ---------------------------------------------------------------- features
def d2(a, b) -> float:
    return (a[0]-b[0])**2 + (a[1]-b[1])**2 + (a[2]-b[2])**2


def describe(p: dict) -> dict:
    out = {
        "n_protein_atoms": len(p["prot"]),
        "n_protein_residues": len({(c, s) for c, _, s, _ in p["prot"]}),
        "chains": p["chains"],
        "file_resolution": p["resolution"],
        "spacegroup": p["spacegroup"],
        "n_zinc": len(p["zinc"]),
        "n_water_total": len(p["water"]),
        "n_het_candidates": len(p["het"]),
    }
    if not p["het"]:
        out.update(ligand=None, n_ligand_atoms=0, pocket_residues=0,
                   waters_near_ligand=None, zn_ligand_dist=None,
                   ligand_resnames=None)
        return out
    # Which HETATM group is the inhibitor? "Largest" is the obvious rule and
    # it is wrong here: several entries carry an N-linked glycan tree
    # (NAG-BMA-MAN) that outweighs the acetazolamide actually bound at the
    # active site. A sulfonamide coordinates the catalytic zinc at ~1.9 A,
    # so when a zinc is resolved, nearest-to-zinc is both more physical and
    # more robust. Fall back to largest only for the zinc-free entries.
    if p["zinc"]:
        def zn_dist(k):
            return min(d2(z, a) for z in p["zinc"] for a in p["het"][k])
        key = min(p["het"], key=zn_dist)
    else:
        key = max(p["het"], key=lambda k: len(p["het"][k]))
    lig = p["het"][key]
    out["ligand"] = key[0]
    out["n_ligand_atoms"] = len(lig)
    out["ligand_resnames"] = ",".join(sorted({k[0] for k in p["het"]}))
    c2 = POCKET_CUTOFF ** 2
    out["pocket_residues"] = len({
        (c, s) for c, _, s, xyz in p["prot"]
        if any(d2(xyz, l) <= c2 for l in lig)})
    out["waters_near_ligand"] = sum(
        1 for w in p["water"] if any(d2(w, l) <= c2 for l in lig))
    if p["zinc"]:
        out["zn_ligand_dist"] = round(
            math.sqrt(min(d2(z, l) for z in p["zinc"] for l in lig)), 2)
    else:
        out["zn_ligand_dist"] = None
    return out


# -------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    if not IDS.exists():
        sys.exit(f"missing {IDS}; run src/structure_data.py first")
    ids = [l.strip() for l in IDS.read_text(encoding="utf-8").splitlines()
           if l.strip()]
    print(f"{len(ids)} PDB ids")

    if not args.verify_only:
        print("\nDownloading coordinates from RCSB")
        st = download(ids)
        n = {}
        for v in st.values():
            n[v] = n.get(v, 0) + 1
        print("  " + ", ".join(f"{k}: {v}" for k, v in sorted(n.items())))
        failed = [k for k, v in st.items() if v == "FAILED"]
        if failed:
            print(f"  FAILED: {' '.join(failed)}")

    print("\nParsing and verifying")
    recs = []
    for pid in ids:
        pdb, cif = PDBDIR / f"{pid}.pdb", PDBDIR / f"{pid}.cif"
        if pdb.exists():
            p, fmt = parse_pdb(pdb.read_text(encoding="utf-8",
                                             errors="replace")), "pdb"
        elif cif.exists():
            p, fmt = parse_cif(cif.read_text(encoding="utf-8",
                                             errors="replace")), "cif"
        else:
            recs.append({"pdb_id": pid, "format": "MISSING"})
            continue
        rec = {"pdb_id": pid, "format": fmt}
        rec.update(describe(p))
        recs.append(rec)
    df = pd.DataFrame(recs)

    # cross-check against what PLBD claims
    plbd = pd.read_parquet(STRUCT)[["pdb_id", "resolution", "protein_group",
                                    "compound_id", "protein_id",
                                    "in_our_table", "in_itc_subset"]]
    plbd = plbd.drop_duplicates("pdb_id")
    df = df.merge(plbd, on="pdb_id", how="left")
    df["resolution_delta"] = (df["file_resolution"] - df["resolution"]).abs()

    print(f"\n  parsed                     {int((df['format'] != 'MISSING').sum())}/{len(df)}")
    print(f"  format: " + ", ".join(
        f"{k}={v}" for k, v in df["format"].value_counts().items()))
    ok = df[df["format"] != "MISSING"]
    print(f"  zinc resolved              "
          f"{int((ok['n_zinc'] > 0).sum())}/{len(ok)}")
    print(f"  a ligand identified        "
          f"{int(ok['ligand'].notna().sum())}/{len(ok)}")
    print(f"  resolution matches PLBD    "
          f"{int((df['resolution_delta'] <= 0.051).sum())}/"
          f"{int(df['resolution_delta'].notna().sum())} within 0.05 A")
    bad = df[df["resolution_delta"] > 0.051]
    if len(bad):
        print("    mismatches: " + ", ".join(
            f"{r.pdb_id}({r.file_resolution} vs {r.resolution})"
            for r in bad.head(6).itertuples()))

    # The ligand heuristic -- largest non-solvent HETATM group -- can pick a
    # cryoprotectant polymer when the real inhibitor is absent or modelled
    # as part of the chain. A sulfonamide bound at the zinc sits ~1.9 A from
    # it, so a large Zn-ligand distance flags a bad pick rather than a bad
    # structure. Report them instead of hiding them in a median.
    far = ok[pd.to_numeric(ok["zn_ligand_dist"], errors="coerce") > 3.0]
    print(f"\n  ligand NOT at the zinc (>3 A): {len(far)} of {len(ok)}")
    if len(far):
        for r in far.head(10).itertuples():
            print(f"    {r.pdb_id}  {str(r.ligand):5s} "
                  f"{r.zn_ligand_dist:6.2f} A  "
                  f"het seen: {str(r.ligand_resnames)[:44]}")
    noz = ok[pd.to_numeric(ok["n_zinc"], errors="coerce") == 0]
    if len(noz):
        print(f"  no zinc resolved: "
              + ", ".join(noz["pdb_id"].head(8).tolist()))
    nol = ok[ok["ligand"].isna()]
    if len(nol):
        print(f"  no ligand identified: "
              + ", ".join(nol["pdb_id"].head(8).tolist()))

    print("\n  STRUCTURAL QUANTITIES THE ENCODER CANNOT SEE TODAY")
    for c, label in (("n_protein_residues", "protein residues"),
                     ("n_ligand_atoms", "ligand heavy atoms"),
                     ("pocket_residues", "residues within 5 A of ligand"),
                     ("waters_near_ligand", "ORDERED WATERS within 5 A"),
                     ("zn_ligand_dist", "Zn-to-ligand closest dist / A"),
                     ("n_water_total", "waters in the file")):
        s = pd.to_numeric(ok[c], errors="coerce").dropna()
        if len(s):
            print(f"    {label:32s} median {s.median():7.2f}   "
                  f"range {s.min():.2f} - {s.max():.2f}   n={len(s)}")

    print("\n  MOST COMMON LIGAND CODES")
    for lg, n in ok["ligand"].value_counts().head(8).items():
        print(f"    {lg:6s} {n}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\n  wrote {OUT.relative_to(ROOT)}  "
          f"({len(df)} rows x {len(df.columns)} cols)")


if __name__ == "__main__":
    main()
