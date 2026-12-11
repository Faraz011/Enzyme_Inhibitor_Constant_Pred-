#!/usr/bin/env python
"""Calibrate the pocket buriedness threshold against bound-ligand ground truth.

The first threshold (0.42) was a guess and it was wrong: on a 7-structure
check, real ligands sat at local protein fraction 0.70 and 0.96, while 0.42
produced up to 251 "pockets" per protein totalling 21,500 A^3. Those are
surface depressions, not binding sites.

Experimental entries with a bound ligand give the answer directly: the right
threshold is the one whose largest detected pocket actually contains the
ligand. Sweep it and measure. The chosen value then applies to the AlphaFold
models too, which have no ligand to calibrate against -- that transfer is the
point of calibrating on the experimental subset.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.stdout.reconfigure(encoding="utf-8")

from pocket_descriptors import GRID, BALL, MARGIN, PROBE, load_protein  # noqa


def grids(xyz, rad):
    lo = xyz.min(0) - MARGIN
    span = xyz.max(0) + MARGIN - lo
    shape = np.maximum((span / GRID).astype(int) + 1, 4)
    if int(np.prod(shape)) > 26_000_000:
        return None
    occ = np.zeros(shape, bool)
    idx = ((xyz - lo) / GRID).astype(int)
    rr = np.ceil((rad + PROBE) / GRID).astype(int)
    rmax = int(rr.max())
    off = np.stack(np.meshgrid(*[np.arange(-rmax, rmax + 1)] * 3,
                               indexing="ij"), -1).reshape(-1, 3)
    dist = np.linalg.norm(off, axis=1)
    for rc in range(1, rmax + 1):
        sel = rr == rc
        if not sel.any():
            continue
        shell = off[dist <= rc]
        pts = (idx[sel][:, None, :] + shell[None, :, :]).reshape(-1, 3)
        ok = np.all((pts >= 0) & (pts < shape), 1)
        pts = pts[ok]
        occ[pts[:, 0], pts[:, 1], pts[:, 2]] = True
    bur = ndimage.uniform_filter(occ.astype(np.float32), size=BALL,
                                 mode="constant", cval=0.0)
    return occ, bur, lo, shape


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/structure_manifest.tsv")
    ap.add_argument("--max-structures", type=int, default=150)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/pocket_calibration.json")
    a = ap.parse_args()

    man = pd.read_csv(a.manifest, sep="\t").fillna("")
    man = man[(man.source == "pdb") & (man.path.astype(str).str.len() > 3)]
    print(f"experimental entries in manifest: {len(man):,}")

    thresholds = np.round(np.arange(0.40, 0.86, 0.05), 2)
    hits = {t: [] for t in thresholds}
    ranks = {t: [] for t in thresholds}
    vols = {t: [] for t in thresholds}
    lig_bur = []
    used = 0

    for r in man.itertuples():
        if used >= a.max_structures:
            break
        try:
            got = load_protein(Path(r.path))
        except Exception:                            # noqa: BLE001
            continue
        if got is None:
            continue
        xyz, rad, res_of, lig, lig_name = got
        if len(lig) < 6:
            continue
        g = grids(xyz, rad)
        if g is None:
            continue
        occ, bur, lo, shape = g
        li = ((lig - lo) / GRID).astype(int)
        ok = np.all((li >= 0) & (li < shape), 1)
        if not ok.any():
            continue
        li = li[ok]
        lig_bur.append(float(bur[li[:, 0], li[:, 1], li[:, 2]].mean()))
        free = ~occ
        for t in thresholds:
            lab, n = ndimage.label(free & (bur >= t))
            if n == 0:
                hits[t].append(0); ranks[t].append(-1); vols[t].append(0.0)
                continue
            sizes = ndimage.sum(free & (bur >= t), lab,
                                np.arange(1, n + 1))
            order = np.argsort(-sizes) + 1           # component ids, big first
            at = lab[li[:, 0], li[:, 1], li[:, 2]]
            at = at[at > 0]
            vols[t].append(float(sizes.max() * GRID ** 3))
            if len(at) == 0:
                hits[t].append(0); ranks[t].append(-1)
                continue
            # which component holds most of the ligand
            vals, cnt = np.unique(at, return_counts=True)
            main_c = int(vals[np.argmax(cnt)])
            rank = int(np.where(order == main_c)[0][0]) + 1
            ranks[t].append(rank)
            hits[t].append(1 if rank == 1 else 0)
        used += 1
        if used % 10 == 0:
            print(f"  calibrated on {used} structures", flush=True)

    if used == 0:
        sys.exit("no experimental structure with a usable ligand yet")

    print(f"\nligand-site buriedness across {used} structures: "
          f"median {np.median(lig_bur):.3f}  "
          f"10th pct {np.percentile(lig_bur, 10):.3f}  "
          f"90th pct {np.percentile(lig_bur, 90):.3f}")
    print(f"\n{'thresh':>7} {'ligand in largest':>18} {'median rank':>12} "
          f"{'median vol A^3':>15} {'ligand found':>13}")
    best = None
    for t in thresholds:
        h = np.mean(hits[t])
        rk = [x for x in ranks[t] if x > 0]
        found = len(rk) / used
        mv = float(np.median(vols[t]))
        print(f"{t:>7.2f} {h:>18.1%} "
              f"{np.median(rk) if rk else float('nan'):>12.1f} "
              f"{mv:>15.0f} {found:>13.1%}")
        if best is None or h > best[1]:
            best = (float(t), float(h), mv)
    print(f"\n  best threshold {best[0]:.2f}: ligand falls in the largest "
          f"pocket {best[1]:.1%} of the time, median pocket "
          f"{best[2]:.0f} A^3")
    import json
    a.out.write_text(json.dumps(
        {"n_structures": used, "best_threshold": best[0],
         "hit_rate": best[1], "median_vol": best[2],
         "ligand_buriedness_median": float(np.median(lig_bur)),
         "sweep": {str(t): {"hit": float(np.mean(hits[t])),
                            "median_vol": float(np.median(vols[t]))}
                   for t in thresholds}}, indent=1))
    print(f"  wrote {a.out}")


if __name__ == "__main__":
    main()
