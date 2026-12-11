"""Shared PDB / mmCIF reader for the structural physics terms.

Extracted from src/pdb_coords.py so that the verification pass and the
feature extraction cannot drift apart. No structure-parsing library is
installed, and the PDB ATOM record is fixed-column, so this reads the columns
explicitly rather than guessing at whitespace.

Files under data/raw/pdb/ are untrusted downloaded data: parsed as text,
never executed.

An atom is a flat tuple so that 450,000 of them stay cheap:

    (chain, resname, resseq, atom_name, element, x, y, z, occupancy, bfactor)
"""
from __future__ import annotations

CH, RESN, RESI, ANAME, ELEM, X, Y, Z, OCC, BF = range(10)

WATERS = ("HOH", "DOD", "WAT")

# HETATM residues that are solvent, cryoprotectant, buffer or ion rather
# than the inhibitor. Anything not here and not water is a ligand candidate.
NOT_LIGAND = {
    "HOH", "DOD", "WAT",
    "ZN", "NA", "K", "MG", "CA", "MN", "FE", "CU", "NI",
    "CL", "BR", "IOD", "F", "SO4", "PO4", "NO3", "NH4",
    "GOL", "EDO", "PEG", "PGE", "1PE", "2PE", "P6G", "MPD",
    "DMS", "DMSO", "ACT", "ACY", "FMT", "CIT", "TLA", "MLA",
    "TRS", "MES", "EPE", "IMD", "BME", "SIN", "SCN", "AZI",
    "BCT", "CO2", "CO3", "HCO3", "UNX", "UNL",
}

# van der Waals radii / A, for Shrake-Rupley. Bondi 1964 where available.
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80, "P": 1.80, "F": 1.47,
       "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "ZN": 1.39,
       "NA": 2.27, "K": 2.75, "MG": 1.73, "CA": 2.31, "MN": 1.73,
       "FE": 1.72, "CU": 1.40, "NI": 1.63, "B": 1.92, "SI": 2.10,
       "H": 1.20, "D": 1.20}
VDW_DEFAULT = 1.70

# Formal charge at pH 7.4, for the electrostatic-environment descriptor.
# His is left at 0 -- its own protonation is what the linkage physics models.
FORMAL_CHARGE = {"ASP": -1.0, "GLU": -1.0, "LYS": +1.0, "ARG": +1.0,
                 "HIS": 0.0}

POLAR = {"N", "O"}


def _empty(resolution=None, spacegroup=None):
    return {"prot": [], "het": {}, "water": [], "zinc": [], "other_het": [],
            "resolution": resolution, "spacegroup": spacegroup, "chains": ""}


def parse_pdb(text: str) -> dict:
    """Fixed-column PDB reader. Columns per the PDB 3.30 format spec."""
    prot, het, water, zinc, other = [], {}, [], [], []
    resolution = spacegroup = None
    chains = set()
    for line in text.splitlines():
        rec = line[:6]
        if rec == "REMARK" and line[6:10].strip() == "2" \
                and "RESOLUTION." in line:
            # "REMARK   2 RESOLUTION.    1.50 ANGSTROMS." -- the token AFTER
            # the keyword. Taking the line's first float returns the remark
            # number and silently sets every resolution to 2.0.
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
            if line[16] not in (" ", "A"):
                continue                      # one conformer only
            resname = line[17:20].strip().upper()
            aname = line[12:16].strip()
            elem = (line[76:78].strip() or aname[:1]).upper()
            if elem in ("H", "D"):
                continue
            try:
                x, y, z = (float(line[30:38]), float(line[38:46]),
                           float(line[46:54]))
            except ValueError:
                continue
            try:
                occ = float(line[54:60]) if len(line) >= 60 else 1.0
            except ValueError:
                occ = 1.0
            try:
                bf = float(line[60:66]) if len(line) >= 66 else 0.0
            except ValueError:
                bf = 0.0
            a = (line[21], resname, line[22:27].strip(), aname, elem,
                 x, y, z, occ, bf)
            if rec == "ATOM  ":
                prot.append(a)
                chains.add(a[CH])
            elif resname in WATERS:
                water.append(a)
            elif resname == "ZN" or elem == "ZN":
                zinc.append(a)
            elif resname not in NOT_LIGAND:
                het.setdefault((resname, a[CH], a[RESI]), []).append(a)
            else:
                other.append(a)
    return {"prot": prot, "het": het, "water": water, "zinc": zinc,
            "other_het": other, "resolution": resolution,
            "spacegroup": spacegroup, "chains": "".join(sorted(chains))}


def parse_cif(text: str) -> dict:
    """Fallback for entries served only as mmCIF: the _atom_site loop."""
    lines = text.splitlines()
    resolution = spacegroup = None
    for line in lines:
        s = line.strip()
        if s.startswith("_refine.ls_d_res_high"):
            try:
                resolution = float(s.split()[-1])
            except (ValueError, IndexError):
                pass
        elif s.startswith("_symmetry.space_group_name_H-M"):
            parts = s.split(None, 1)
            if len(parts) > 1:
                spacegroup = parts[1].strip().strip("'\"") or None

    cols, rows, i = [], [], 0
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
        return _empty(resolution, spacegroup)

    ix = {c: k for k, c in enumerate(cols)}
    need = ("group_PDB", "label_atom_id", "label_comp_id", "Cartn_x",
            "Cartn_y", "Cartn_z", "type_symbol")
    if any(n not in ix for n in need):
        return _empty(resolution, spacegroup)

    ch_k = ix.get("auth_asym_id", ix.get("label_asym_id"))
    rs_k = ix.get("auth_seq_id", ix.get("label_seq_id"))
    alt_k = ix.get("label_alt_id")
    occ_k = ix.get("occupancy")
    bf_k = ix.get("B_iso_or_equiv")

    prot, het, water, zinc, other = [], {}, [], [], []
    chains = set()
    hi = max(ix.values())
    for r in rows:
        if len(r) <= hi:
            continue
        if alt_k is not None and r[alt_k] not in (".", "?", "A"):
            continue
        elem = r[ix["type_symbol"]].strip().upper()
        if elem in ("H", "D"):
            continue
        try:
            x, y, z = (float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]),
                       float(r[ix["Cartn_z"]]))
        except ValueError:
            continue

        def _f(k, default):
            if k is None:
                return default
            try:
                return float(r[k])
            except (ValueError, IndexError):
                return default

        resname = r[ix["label_comp_id"]].strip().upper()
        a = (r[ch_k] if ch_k is not None else "A", resname,
             r[rs_k] if rs_k is not None else "0",
             r[ix["label_atom_id"]].strip().strip('"'), elem, x, y, z,
             _f(occ_k, 1.0), _f(bf_k, 0.0))
        if r[ix["group_PDB"]] == "ATOM":
            prot.append(a)
            chains.add(a[CH])
        elif resname in WATERS:
            water.append(a)
        elif resname == "ZN" or elem == "ZN":
            zinc.append(a)
        elif resname not in NOT_LIGAND:
            het.setdefault((resname, a[CH], a[RESI]), []).append(a)
        else:
            other.append(a)
    return {"prot": prot, "het": het, "water": water, "zinc": zinc,
            "other_het": other, "resolution": resolution,
            "spacegroup": spacegroup, "chains": "".join(sorted(chains))}


def read(path) -> dict:
    """Parse by extension."""
    text = path.read_text(encoding="utf-8", errors="replace")
    return parse_cif(text) if str(path).endswith(".cif") else parse_pdb(text)


def pick_ligand(p: dict):
    """Which HETATM group is the inhibitor?

    'Largest' is the obvious rule and it is wrong here: several entries carry
    an N-linked glycan tree (NAG-BMA-MAN) that outweighs the acetazolamide
    actually bound at the active site. A sulfonamide coordinates the
    catalytic zinc at ~1.9 A, so nearest-to-zinc is both more physical and
    more robust. Fall back to largest for the zinc-free entries.
    """
    if not p["het"]:
        return None, []
    if p["zinc"]:
        def zn_d2(k):
            return min((a[X] - z[X]) ** 2 + (a[Y] - z[Y]) ** 2
                       + (a[Z] - z[Z]) ** 2
                       for z in p["zinc"] for a in p["het"][k])
        key = min(p["het"], key=zn_d2)
    else:
        key = max(p["het"], key=lambda k: len(p["het"][k]))
    return key, p["het"][key]
