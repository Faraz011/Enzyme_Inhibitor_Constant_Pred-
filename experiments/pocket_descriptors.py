#!/usr/bin/env python
"""Pocket and shape descriptors for each enzyme's structure.

No fpocket on this machine, so pockets are found directly. A LIGSITE-style ray
scan would be the textbook choice but is slow in Python over ~2,000
structures; the approximation here uses the same underlying idea -- a cavity is
free space surrounded by protein -- via a buriedness field that scipy computes
in C:

  1. occupancy grid at GRID A, protein atoms dilated by their radius
  2. buriedness of each free point = local protein fraction in an ~8 A ball
  3. pocket points = free points above a buriedness threshold
  4. connected components; the largest is the putative site

Descriptors come in two families. SHAPE and POCKET are computable for every
structure, predicted or experimental, so they are comparable across sources.
SITE descriptors use the actual bound ligand and exist only for experimental
entries that have one -- better defined, but not available for AlphaFold
models, so they are kept as a separate arm rather than mixed in.

Reads downloaded mmCIF files as DATA, by path, passed as arguments. Nothing is
imported or executed from the download directories.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

GRID = 1.5          # angstrom
BALL = 11           # grid cells for the buriedness filter (~8 A radius)
# Calibrated against bound ligands in experiments/calibrate_pockets.py.
# 0.40 merges everything into one 7,300 A^3 blob; 0.60 gives a median
# 408 A^3 pocket, finds the ligand in some pocket 76% of the time, and
# puts the true site at median rank 2 -- hence TOP_K below. Top-1
# accuracy is only ~36%, so this is a crude detector and the aggregate
# descriptors are the trustworthy ones.
BURIED_MIN = 0.60
TOP_K = 3           # the true site is usually within the top few by volume
MARGIN = 6.0
# Inflating atoms by a 1.4 A solvent probe is right for an accessible
# SURFACE but wrong here: at 1.5 A grid spacing it seals narrow binding
# cavities shut, and calibration against bound ligands found the ligand
# in no detected pocket 62% of the time. Cavity detection uses the bare
# vdW radius so pockets stay open.
PROBE = 0.0
RADII = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80,
         "SE": 1.90, "F": 1.47, "CL": 1.75, "BR": 1.85, "I": 1.98}
# Kyte-Doolittle
KD = {"A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5,
      "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9,
      "M": 1.9, "F": 2.8, "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9,
      "Y": -1.3, "V": 4.2}
THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
         "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
         "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
         "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}
AROMATIC = set("FWYH")
CHARGED = {"D": -1, "E": -1, "K": 1, "R": 1}
POLAR = set("STNQCYH")
SKIP_HET = {"HOH", "DOD", "SO4", "PO4", "GOL", "EDO", "PEG", "MPD", "ACT",
            "CL", "NA", "K", "MG", "CA", "ZN", "MN", "FE", "NI", "CO",
            "CD", "CU", "BR", "IOD", "NO3", "TRS", "DMS", "FMT", "ACY",
            "EOH", "MOH", "IPA", "SCN", "AZI", "NH4", "UNX", "UNL"}


def load_protein(path: Path):
    """Heavy protein atoms of the first model, plus the biggest het ligand."""
    import gemmi
    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    if len(st) == 0:
        return None
    model = st[0]
    xyz, rad, res_of = [], [], []
    hets: dict[tuple, list] = {}
    for ch in model:
        for r in ch:
            nm = r.name.strip().upper()
            is_aa = nm in THREE
            for at in r:
                el = at.element.name.upper()
                p = at.pos
                if is_aa:
                    xyz.append((p.x, p.y, p.z))
                    rad.append(RADII.get(el, 1.70))
                    res_of.append((ch.name, r.seqid.num, THREE[nm]))
                elif nm not in SKIP_HET and el != "H":
                    hets.setdefault((ch.name, nm, r.seqid.num), []).append(
                        (p.x, p.y, p.z))
    if len(xyz) < 50:
        return None
    lig = max(hets.values(), key=len) if hets else []
    lig_name = ""
    if hets:
        lig_name = max(hets.items(), key=lambda kv: len(kv[1]))[0][1]
    return (np.asarray(xyz, np.float32), np.asarray(rad, np.float32),
            res_of, np.asarray(lig, np.float32) if len(lig) >= 6
            else np.zeros((0, 3), np.float32), lig_name)


def residue_stats(seq_letters) -> dict:
    if not seq_letters:
        return {"n": 0, "kd": 0.0, "arom": 0.0, "charge": 0.0, "polar": 0.0}
    n = len(seq_letters)
    return {"n": n,
            "kd": float(np.mean([KD.get(c, 0.0) for c in seq_letters])),
            "arom": float(np.mean([c in AROMATIC for c in seq_letters])),
            "charge": float(sum(CHARGED.get(c, 0) for c in seq_letters)) / n,
            "polar": float(np.mean([c in POLAR for c in seq_letters]))}


def describe(xyz, rad, res_of, lig, lig_name) -> dict:
    lo = xyz.min(0) - MARGIN
    span = xyz.max(0) + MARGIN - lo
    shape = np.maximum((span / GRID).astype(int) + 1, 4)
    if int(np.prod(shape)) > 26_000_000:       # guard huge assemblies
        return {"skipped": "too large"}

    occ = np.zeros(shape, bool)
    idx = ((xyz - lo) / GRID).astype(int)
    rr = np.ceil((rad + PROBE) / GRID).astype(int)
    rmax = int(rr.max())
    off = np.stack(np.meshgrid(*[np.arange(-rmax, rmax + 1)] * 3,
                               indexing="ij"), -1).reshape(-1, 3)
    dist = np.linalg.norm(off, axis=1)
    for r_cells in range(1, rmax + 1):
        sel = rr == r_cells
        if not sel.any():
            continue
        shell = off[dist <= r_cells]
        pts = (idx[sel][:, None, :] + shell[None, :, :]).reshape(-1, 3)
        ok = np.all((pts >= 0) & (pts < shape), 1)
        pts = pts[ok]
        occ[pts[:, 0], pts[:, 1], pts[:, 2]] = True

    cell = GRID ** 3
    prot_vol = float(occ.sum() * cell)
    # buriedness: local protein fraction around each point
    bur = ndimage.uniform_filter(occ.astype(np.float32), size=BALL,
                                 mode="constant", cval=0.0)
    free = ~occ
    pocket = free & (bur >= BURIED_MIN)
    lab, n_lab = ndimage.label(pocket)
    out = {"skipped": "", "n_res": len(set((c, s) for c, s, _ in res_of)),
           "n_atoms": int(len(xyz)), "prot_vol": prot_vol,
           "ligand": lig_name, "n_pockets": int(n_lab)}

    cen = xyz.mean(0)
    out["rgyr"] = float(np.sqrt(((xyz - cen) ** 2).sum(1).mean()))
    out["compact"] = out["rgyr"] / max(len(xyz), 1) ** (1 / 3)
    out["pocket_vol_tot"] = float(pocket.sum() * cell)
    out["buried_mean_free"] = float(bur[free].mean()) if free.any() else 0.0

    if n_lab:
        sizes = ndimage.sum(pocket, lab, np.arange(1, n_lab + 1))
        order = np.argsort(-sizes)[:TOP_K] + 1
        out["pocket_vol_max"] = float(sizes.max() * cell)
        m = np.isin(lab, order)          # union of the top-K pockets
        out["pocket_bur_mean"] = float(bur[m].mean())
        out["pocket_bur_max"] = float(bur[m].max())
        out["pocket_vol_topk"] = float(m.sum() * cell)
        pc = np.argwhere(m) * GRID + lo
        out["pocket_rgyr"] = float(
            np.sqrt(((pc - pc.mean(0)) ** 2).sum(1).mean()))
        # lining residues: protein atoms within 5 A of the top-K pockets
        from scipy.spatial import cKDTree
        t = cKDTree(pc)
        near = t.query_ball_point(xyz, 5.0)
        lin = {res_of[i] for i, nb in enumerate(near) if nb}
        st = residue_stats([c for _, _, c in lin])
        for k, v in st.items():
            out[f"pock_{k}"] = v
    else:
        for k in ("pocket_vol_max", "pocket_bur_mean", "pocket_bur_max",
                  "pocket_rgyr", "pocket_vol_topk"):
            out[k] = 0.0
        for k in ("n", "kd", "arom", "charge", "polar"):
            out[f"pock_{k}"] = 0.0

    # SITE family: only where a real ligand is present
    if len(lig):
        from scipy.spatial import cKDTree
        t = cKDTree(lig)
        near = t.query_ball_point(xyz, 5.0)
        lin = {res_of[i] for i, nb in enumerate(near) if nb}
        st = residue_stats([c for _, _, c in lin])
        for k, v in st.items():
            out[f"site_{k}"] = v
        out["site_n_lig_atoms"] = int(len(lig))
        li = ((lig - lo) / GRID).astype(int)
        ok = np.all((li >= 0) & (li < shape), 1)
        out["site_bur"] = float(bur[li[ok, 0], li[ok, 1],
                                   li[ok, 2]].mean()) if ok.any() else 0.0
        out["has_site"] = 1
    else:
        for k in ("n", "kd", "arom", "charge", "polar"):
            out[f"site_{k}"] = 0.0
        out["site_n_lig_atoms"] = 0
        out["site_bur"] = 0.0
        out["has_site"] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/structure_manifest.tsv")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/pocket_descriptors.parquet")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    man = pd.read_csv(a.manifest, sep="\t").fillna("")
    man = man[man.path.astype(str).str.len() > 3]
    if a.limit:
        man = man.iloc[: a.limit]
    print(f"structures to describe: {len(man):,}")

    rows, bad = [], 0
    for k, r in enumerate(man.itertuples()):
        p = Path(r.path)
        rec = {"uniprot": r.uniprot, "source": r.source, "pdb_id": r.id}
        try:
            got = load_protein(p)
            if got is None:
                bad += 1
                rec["skipped"] = "unparseable or tiny"
            else:
                rec.update(describe(*got))
        except Exception as e:                       # noqa: BLE001
            bad += 1
            rec["skipped"] = f"{type(e).__name__}: {str(e)[:50]}"
        rows.append(rec)
        if (k + 1) % 25 == 0 or k + 1 == len(man):
            print(f"  {k + 1:,}/{len(man):,}  failures {bad:,}", flush=True)

    d = pd.DataFrame(rows)
    d.to_parquet(a.out, index=False)
    ok = d.skipped.fillna("").eq("")
    print(f"\nwrote {a.out}")
    print(f"  usable {int(ok.sum()):,} / {len(d):,}")
    if ok.any():
        s = d[ok]
        print(f"  with a bound ligand (SITE family): "
              f"{int(s.has_site.sum()):,}")
        print(f"  pocket_vol_max  median {s.pocket_vol_max.median():.0f} A^3")
        print(f"  by source:\n{s.source.value_counts().to_string()}")
    if (~ok).any():
        print("  failure reasons:")
        print(d.loc[~ok, "skipped"].value_counts().head(6).to_string())


if __name__ == "__main__":
    main()
