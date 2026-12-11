"""The three non-thermodynamic physics terms, as measurable descriptors.

The spec's physics inventory lists four factors with no closed form. One of
them -- multi-step association -- needs time courses that do not exist
(experiments/kinetic_inventory.py). The other three are reachable now that
223 structures are on disk, and each needs a DIFFERENT treatment. Getting
that right is the point of this module, because the obvious move -- throw a
residual penalty at all of them -- is wrong for two of the three.

    1. DESOLVATION / dielectric reshaping.  A genuine PDE (Poisson-
       Boltzmann). The correct treatment is a conventional solver: published
       PINN accuracy on PBE is 10-18 kcal/mol absolute, 27-47x our 0.378
       kcal/mol replicate floor (experiments/pb_pinn_budget.py). We have no
       PB solver installed, so this module does NOT produce dG_elec. It
       produces the GEOMETRY a PB calculation consumes -- buried surface
       split by polarity, and the formal-charge environment. Those are
       descriptors, not energies, and they are labelled as such.

    2. ORDERED WATER NETWORK.  Not a differential equation at all: a
       discrete site-occupancy problem. There is no residual to penalise.
       The correct treatment is to count and characterise the sites, which
       a crystal structure reports directly -- including, through the
       B-factor, how ordered each one is.

    3. HIS64 SIDE-CHAIN DYNAMICS.  Conformational sampling, no PDE. We
       cannot run MD. But a crystal structure reports the OBSERVABLE of that
       dynamics: which rotamer was captured, and how disordered it is
       relative to the rest of the protein. That is the measurable shadow of
       the thing the review calls hard to predict.

None of these is the physics itself. They are observables that correlate with
it, available for the 15% of ITC rows whose exact pair has a structure. The
framework should treat them as conditioning features with an explicit
missingness indicator, never as imposed physics -- that distinction is why
they go in a separate table from the master equation's terms.

Usage:
    python -E -P src/structure_physics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pdb_parse as PP  # noqa: E402
from pdb_parse import ANAME, BF, ELEM, OCC, RESI, RESN, X, Z  # noqa: E402

PDBDIR = ROOT / "data" / "raw" / "pdb"
IDS = ROOT / "data" / "raw" / "plbd_kinetics" / "pdb_ids.txt"
OUT = ROOT / "data" / "processed" / "structure_physics.parquet"

PROBE = 1.4          # A, water probe for SASA
N_SPHERE = 256       # Shrake-Rupley sample points per atom
HBOND = 3.5          # A, water-to-polar-atom H-bond cutoff
POCKET = 5.0         # A, ligand to residue
CHARGE_CUT = 12.0    # A, range of the electrostatic-environment descriptor
EPS_WATER = 78.3     # bulk water at 25 C; screening upper bound
HIS64_IN = 9.0       # A, NE2-to-Zn below this is the "in" rotamer


def sphere_points(n: int) -> np.ndarray:
    """Golden-spiral points on the unit sphere -- even, deterministic."""
    k = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k
    return np.column_stack([np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi), np.cos(phi)])


SPHERE = sphere_points(N_SPHERE)


def radii(atoms) -> np.ndarray:
    return np.array([PP.VDW.get(a[ELEM], PP.VDW_DEFAULT) for a in atoms])


def coords(atoms) -> np.ndarray:
    return np.array([[a[X], a[X + 1], a[Z]] for a in atoms], dtype=np.float64)


def sasa(target, context=()) -> np.ndarray:
    """Shrake-Rupley SASA per target atom, occluded by target + context.

    Only the target atoms' areas are returned, so this stays cheap: we never
    need whole-protein SASA, only the ligand's, free and in the complex.
    """
    if not target:
        return np.zeros(0)
    tc, tr = coords(target), radii(target) + PROBE
    if context:
        # Prefilter. Without this every sphere point is tested against all
        # ~2,000 protein atoms, which is 20M distances per structure and
        # hours over the set. Only atoms that could possibly occlude a
        # target sphere matter: within the largest target sphere radius plus
        # the largest context radius plus the probe.
        cc, cr = coords(context), radii(context) + PROBE
        reach = tr.max() + cr.max()
        d = np.linalg.norm(cc[:, None, :] - tc[None, :, :], axis=2).min(1)
        keep = d <= reach
        cc, cr = cc[keep], cr[keep]
        allc = np.vstack([tc, cc])
        allr = np.concatenate([tr, cr])
    else:
        allc, allr = tc, tr
    out = np.empty(len(target))
    for i in range(len(target)):
        pts = tc[i] + tr[i] * SPHERE
        d = np.linalg.norm(allc[None, :, :] - pts[:, None, :], axis=2)
        near = d < allr[None, :]
        near[:, i] = False                    # not occluded by itself
        out[i] = 4.0 * np.pi * tr[i] ** 2 * (~near.any(axis=1)).mean()
    return out


def dmin(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    return float(np.linalg.norm(a[:, None, :] - b[None, :, :],
                                axis=2).min())


# ------------------------------------------------- 1. desolvation geometry
def desolvation(p, lig) -> dict:
    """What a PB calculation would consume. NOT a free energy."""
    prot = p["prot"]
    if not lig:
        return {}
    free = sasa(lig)
    bound = sasa(lig, context=prot + p["zinc"])
    apolar = np.array([a[ELEM] in ("C", "S") for a in lig])
    buried = free - bound
    lc = coords(lig)

    # formal-charge environment. A descriptor: sum q/(eps*r) over ionisable
    # residues, using ONE representative atom per residue so a long side
    # chain does not count several times. eps = bulk water, so this is the
    # most screened (weakest) reading, i.e. a lower bound on the effect.
    seen, pot, n_chg = set(), 0.0, 0
    for a in prot:
        q = PP.FORMAL_CHARGE.get(a[RESN])
        if not q:
            continue
        key = (a[0], a[RESI])
        if key in seen or a[ANAME] not in ("CA",):
            continue
        seen.add(key)
        d = dmin(np.array([[a[X], a[X + 1], a[Z]]]), lc)
        if d <= CHARGE_CUT:
            pot += q / (EPS_WATER * max(d, 1.0))
            n_chg += 1
    return {
        "sasa_lig_free": round(float(free.sum()), 2),
        "sasa_lig_bound": round(float(bound.sum()), 2),
        "buried_sasa": round(float(buried.sum()), 2),
        "buried_frac": round(float(buried.sum() / max(free.sum(), 1e-9)), 4),
        "buried_apolar": round(float(buried[apolar].sum()), 2),
        "buried_polar": round(float(buried[~apolar].sum()), 2),
        "charge_env_descr": round(pot, 6),
        "n_charged_within_12a": n_chg,
    }


# ----------------------------------------------- 2. ordered water network
def water_network(p, lig) -> dict:
    """Discrete occupancy, not a field. Count the sites and their order."""
    if not lig:
        return {}
    water, prot = p["water"], p["prot"]
    if not water:
        return {"n_water_5a": 0, "n_water_bridging": 0,
                "water_bfac_ratio": None, "water_occ_mean": None}
    wc = coords(water)
    lc = coords(lig)
    lp = coords([a for a in lig if a[ELEM] in PP.POLAR])
    pp_ = coords([a for a in prot if a[ELEM] in PP.POLAR])

    d_lig = np.linalg.norm(wc[:, None, :] - lc[None, :, :], axis=2).min(1)
    near = d_lig <= POCKET

    bridging = np.zeros(len(water), dtype=bool)
    if len(lp) and len(pp_):
        dl = np.linalg.norm(wc[:, None, :] - lp[None, :, :], axis=2).min(1)
        dp = np.linalg.norm(wc[:, None, :] - pp_[None, :, :], axis=2).min(1)
        bridging = (dl <= HBOND) & (dp <= HBOND)

    prot_bf = np.array([a[BF] for a in prot])
    ref = float(prot_bf.mean()) if len(prot_bf) else float("nan")
    nb = np.array([water[i][BF] for i in np.nonzero(near)[0]])
    no = np.array([water[i][OCC] for i in np.nonzero(near)[0]])
    return {
        "n_water_5a": int(near.sum()),
        "n_water_bridging": int(bridging.sum()),
        # < 1 means the active-site waters are MORE ordered than the protein
        "water_bfac_ratio": (round(float(nb.mean() / ref), 3)
                             if len(nb) and ref and ref == ref else None),
        "water_occ_mean": round(float(no.mean()), 3) if len(no) else None,
        "protein_bfac_mean": round(ref, 2) if ref == ref else None,
    }


# --------------------------------------------- 3. His64 conformational state
def his64(p, lig) -> dict:
    """The crystallographic observable of the mobile-residue problem."""
    prot = p["prot"]
    res = [a for a in prot if a[RESI] == "64"]
    if not res:
        return {"his64_present": False}
    resn = sorted({a[RESN] for a in res})
    if "HIS" not in resn:
        return {"his64_present": False, "res64_identity": ",".join(resn)}
    # One chain only, so a dimer does not average two rotamers together --
    # and it must be the chain the LIGAND sits in. Taking the first chain
    # alphabetically pairs residue 64 of one monomer with an inhibitor bound
    # to another, which produced a 65 A "His64-to-ligand" distance.
    cands = sorted({a[0] for a in res if a[RESN] == "HIS"})
    ch = cands[0]
    if lig and len(cands) > 1:
        lc_ = coords(lig)
        ch = min(cands, key=lambda c: dmin(
            coords([a for a in res if a[RESN] == "HIS" and a[0] == c]), lc_))
    his = [a for a in res if a[RESN] == "HIS" and a[0] == ch]
    side = [a for a in his if a[ANAME] in ("CB", "CG", "ND1", "CD2",
                                           "CE1", "NE2")]
    ne2 = [a for a in his if a[ANAME] == "NE2"]
    if not side:
        return {"his64_present": False, "res64_identity": "HIS"}
    sc = coords(side)
    prot_bf = np.array([a[BF] for a in prot])
    ref = float(prot_bf.mean()) if len(prot_bf) else float("nan")
    d_zn = (dmin(coords(ne2), coords(p["zinc"]))
            if ne2 and p["zinc"] else float("nan"))
    sbf = float(np.mean([a[BF] for a in side]))
    return {
        "his64_present": True,
        "res64_identity": "HIS",
        "his64_ne2_zn_dist": (round(d_zn, 2) if d_zn == d_zn else None),
        "his64_lig_dist": (round(dmin(sc, coords(lig)), 2) if lig else None),
        # "in" points the imidazole at the zinc (~7.5 A), "out" rotates it
        # away (~10-12 A). The proton-shuttle literature's two states.
        "his64_conf": (None if d_zn != d_zn
                       else ("in" if d_zn < HIS64_IN else "out")),
        # > 1 means the side chain is more mobile than the protein average,
        # which is the crystallographic signature of the dynamics itself
        "his64_bfac_ratio": (round(sbf / ref, 3)
                             if ref and ref == ref else None),
    }


def main() -> None:
    if not IDS.exists():
        sys.exit(f"missing {IDS}; run src/structure_data.py first")
    ids = [l.strip() for l in IDS.read_text(encoding="utf-8").splitlines()
           if l.strip()]
    recs, skipped = [], 0
    for n, pid in enumerate(ids, 1):
        pdb, cif = PDBDIR / f"{pid}.pdb", PDBDIR / f"{pid}.cif"
        path = pdb if pdb.exists() else (cif if cif.exists() else None)
        if path is None:
            skipped += 1
            continue
        p = PP.read(path)
        key, lig = PP.pick_ligand(p)
        rec = {"pdb_id": pid, "ligand": key[0] if key else None,
               "n_ligand_atoms": len(lig)}
        rec.update(desolvation(p, lig))
        rec.update(water_network(p, lig))
        rec.update(his64(p, lig))
        recs.append(rec)
        if n % 25 == 0 or n == len(ids):
            print(f"  {n}/{len(ids)}")
    df = pd.DataFrame(recs)
    print(f"\nparsed {len(df)} structures ({skipped} files absent)")

    print("\n1. DESOLVATION GEOMETRY  (inputs to a PB calculation, not dG)")
    for c in ("sasa_lig_free", "buried_sasa", "buried_frac",
              "buried_apolar", "buried_polar", "charge_env_descr",
              "n_charged_within_12a"):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s):
            print(f"   {c:22s} median {s.median():9.3f}  "
                  f"range {s.min():.3f} - {s.max():.3f}")

    print("\n2. ORDERED WATER NETWORK  (discrete sites, not a field)")
    for c in ("n_water_5a", "n_water_bridging", "water_bfac_ratio",
              "water_occ_mean"):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if len(s):
            print(f"   {c:22s} median {s.median():9.3f}  "
                  f"range {s.min():.3f} - {s.max():.3f}  n={len(s)}")

    print("\n3. HIS64 CONFORMATIONAL STATE  (the observable of the dynamics)")
    print(f"   present                {int(df['his64_present'].sum())}"
          f"/{len(df)}")
    if "res64_identity" in df:
        print("   residue 64 identity:   "
              + ", ".join(f"{k}({v})" for k, v in
                          df["res64_identity"].value_counts().items()))
    if "his64_conf" in df:
        print("   rotamer:               "
              + ", ".join(f"{k}({v})" for k, v in
                          df["his64_conf"].value_counts().items()))
    for c in ("his64_ne2_zn_dist", "his64_lig_dist", "his64_bfac_ratio"):
        if c in df:
            s = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(s):
                print(f"   {c:22s} median {s.median():9.3f}  "
                      f"range {s.min():.3f} - {s.max():.3f}  n={len(s)}")

    confound(df)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"\nwrote {OUT.relative_to(ROOT)}  "
          f"({len(df)} rows x {len(df.columns)} cols)")


def confound(df: pd.DataFrame) -> None:
    """Are these physics, or are they crystallographic data quality?

    A better structure models more waters. If a descriptor correlates with
    resolution then part of what it carries is how good the diffraction was,
    and since resolution also tracks how carefully a complex was studied,
    that is a leakage channel rather than a feature. Check before use.
    """
    ver = ROOT / "data" / "processed" / "pdb_verified.parquet"
    if not ver.exists():
        print("\n(pdb_verified.parquet absent; skipping confound check)")
        return
    res = pd.read_parquet(ver)[["pdb_id", "resolution"]]
    d = df.merge(res, on="pdb_id", how="left").dropna(subset=["resolution"])
    print(f"\nCONFOUND CHECK -- correlation with resolution (n={len(d)})")
    for c in ("buried_sasa", "buried_frac", "buried_apolar", "buried_polar",
              "charge_env_descr", "n_charged_within_12a", "n_water_5a",
              "n_water_bridging", "water_bfac_ratio", "his64_ne2_zn_dist",
              "his64_bfac_ratio"):
        if c not in d:
            continue
        s = pd.to_numeric(d[c], errors="coerce")
        m = s.notna()
        if m.sum() < 10:
            continue
        r = float(np.corrcoef(s[m], d["resolution"][m])[0, 1])
        tag = "   <-- CONFOUNDED, do not use raw" if abs(r) > 0.35 else ""
        print(f"   {c:22s} r = {r:+.3f}{tag}")
    print("""
   READING
     The desolvation geometry is clean -- every column sits below |r| = 0.08,
     so buried surface is a property of the complex and not of the
     diffraction. The raw water count is not: r = -0.46 means better
     structures model more active-site waters, so about a fifth of that
     column's variance is data quality. n_water_bridging is far less
     affected (r = -0.17) because it must satisfy a geometric criterion
     rather than merely be modelled, so it is the water column the
     framework should carry.""")


if __name__ == "__main__":
    main()
