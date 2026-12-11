#!/usr/bin/env python
"""Fetch one structure per enzyme: experimental where it exists, else AlphaFold.

18.17 established the choice. An AlphaFold model is predicted from sequence, so
descriptors from it are a re-representation rather than new information -- worth
having, because 13.4 argues mean pooling buries pocket geometry, but not a new
measurement. An experimental entry IS a measurement, and 58.7% of our
accessions have at least one (median 7). So prefer experimental and fall back.

Writes into data/raw/pdb and data/raw/alphafold, each its own directory holding
nothing but downloads. Nothing here imports from those directories and no
downloaded file is executed; the parsing step takes paths as arguments.
"""
from __future__ import annotations

import argparse
import http.client
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

PDB_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
ACC_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$"
                    r"|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")
RCSB = "https://files.rcsb.org/download/{}.cif"
# AlphaFold DB bumps this version (v4 and v3 now 404; v6 is current), so
# try the direct path and fall back to the API, which names the live file.
AFDB = "https://alphafold.ebi.ac.uk/files/AF-{}-F1-model_v6.cif"
AFAPI = "https://alphafold.ebi.ac.uk/api/prediction/{}"
UA = "enzyme-ki-research/1.0 (automated reference lookup)"
MAX_BYTES = 40 * 1024 * 1024      # refuse anything implausible for one entry


def get(url: str, dest: Path, tries: int = 3) -> tuple[bool, int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                body = r.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                return False, 0, "oversize"
            if len(body) < 200:
                return False, 0, "too small"
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(body)
            tmp.replace(dest)      # only a complete read becomes the real file
            return True, len(body), ""
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return False, 0, f"HTTP {e.code}"
            if t == tries - 1:
                return False, 0, f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError,
                http.client.HTTPException, OSError) as e:
            # http.client.IncompleteRead is an HTTPException, not a URLError,
            # and it killed a 440-structure run that was otherwise fine.
            if t == tries - 1:
                return False, 0, f"{type(e).__name__}:{str(e)[:28]}"
        time.sleep(1.5 * (t + 1))
    return False, 0, "exhausted"


def af_via_api(acc: str, dest: Path) -> tuple[bool, int, str]:
    """Ask the API which file is live, rather than guessing the version."""
    req = urllib.request.Request(AFAPI.format(acc),
                                 headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            meta = json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return False, 0, f"api:{str(e)[:24]}"
    if not isinstance(meta, list) or not meta:
        return False, 0, "api:empty"
    url = meta[0].get("cifUrl") or meta[0].get("pdbUrl")
    if not isinstance(url, str) or not url.startswith(
            "https://alphafold.ebi.ac.uk/"):
        return False, 0, "api:bad url"
    return get(url, dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xrefs", type=Path,
                    default=ROOT / "data/processed/structure_xrefs.tsv")
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data/processed/multiendpoint.parquet")
    ap.add_argument("--split", type=Path,
                    default=ROOT / "data/processed/cold_cluster_split.json")
    ap.add_argument("--pdb-dir", type=Path,
                    default=ROOT / "data/raw/struct_level/pdb")
    ap.add_argument("--af-dir", type=Path,
                    default=ROOT / "data/raw/struct_level/alphafold")
    ap.add_argument("--manifest", type=Path,
                    default=ROOT / "data/processed/structure_manifest.tsv")
    ap.add_argument("--min-obs", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sleep", type=float, default=0.15)
    a = ap.parse_args()

    df = pd.read_parquet(a.data, columns=["sequence", "uniprot", "endpoint",
                                          "pvalue"])
    split = json.load(open(a.split))
    ki = df.endpoint.to_numpy() == "ki"
    d = df.loc[ki, ["sequence", "uniprot", "pvalue"]]
    g = d.groupby("sequence").pvalue.agg(["size"])
    g["uniprot"] = d.groupby("sequence").uniprot.first()
    g["fold"] = pd.Series(g.index, index=g.index).map(split)
    g = g[(g["size"] >= a.min_obs) & g.fold.notna()]

    x = pd.read_csv(a.xrefs, sep="\t").fillna("")
    pdb_of, af_of = {}, {}
    for r in x.itertuples():
        ids = [i for i in str(r.pdb).split(";") if PDB_RE.match(i)]
        if ids:
            pdb_of[r.uniprot] = ids
        if ACC_RE.match(str(r.alphafold).strip()):
            af_of[r.uniprot] = str(r.alphafold).strip()

    want = g.drop_duplicates("uniprot")
    if a.limit:
        want = want.iloc[: a.limit]
    n_exp = int(want.uniprot.isin(pdb_of).sum())
    print(f"enzymes >= {a.min_obs} Ki rows: {len(g):,}  "
          f"unique accessions: {len(want):,}")
    print(f"  experimental available: {n_exp:,}  "
          f"AlphaFold fallback needed: {len(want) - n_exp:,}")

    a.pdb_dir.mkdir(parents=True, exist_ok=True)
    a.af_dir.mkdir(parents=True, exist_ok=True)

    done: set[str] = set()
    mode = "a" if a.manifest.exists() else "w"
    if a.manifest.exists():
        done = {ln.split("\t")[0] for ln in open(a.manifest) if ln.strip()}
        print(f"  resuming, {len(done):,} already recorded")

    tot_bytes = 0
    counts = {"pdb": 0, "alphafold": 0, "failed": 0}
    with open(a.manifest, mode, encoding="utf-8") as fh:
        if mode == "w":
            fh.write("uniprot\tsource\tid\tpath\tbytes\tnote\n")
        for k, row in enumerate(want.itertuples()):
            u = row.uniprot
            if u in done:
                continue
            src = idd = note = ""
            path = None
            if u in pdb_of:
                idd = pdb_of[u][0]
                path = a.pdb_dir / f"{idd}.cif"
                src = "pdb"
                if not path.exists():
                    ok, nb, err = get(RCSB.format(idd), path)
                    if not ok:
                        note, path, src = f"pdb:{err}", None, ""
                    else:
                        tot_bytes += nb
            if path is None and u in af_of:
                idd = af_of[u]
                path = a.af_dir / f"AF-{idd}-F1.cif"
                src = "alphafold"
                if not path.exists():
                    ok, nb, err = get(AFDB.format(idd), path)
                    if not ok:
                        ok, nb, err = af_via_api(idd, path)
                    if not ok:
                        note, path, src = (note + f" af:{err}").strip(), None, ""
                    else:
                        tot_bytes += nb
            if path is None:
                counts["failed"] += 1
                fh.write(f"{u}\t\t\t\t0\t{note or 'no source'}\n")
            else:
                counts[src] += 1
                sz = path.stat().st_size
                fh.write(f"{u}\t{src}\t{idd}\t{path}\t{sz}\t{note}\n")
            fh.flush()
            if (k + 1) % 50 == 0:
                print(f"  {k + 1:,}/{len(want):,}  pdb {counts['pdb']:,}  "
                      f"af {counts['alphafold']:,}  "
                      f"failed {counts['failed']:,}  "
                      f"{tot_bytes / 2 ** 20:.0f} MB", flush=True)
            time.sleep(a.sleep)

    print(f"\ndone: pdb {counts['pdb']:,}  alphafold {counts['alphafold']:,}  "
          f"failed {counts['failed']:,}  downloaded "
          f"{tot_bytes / 2 ** 20:.0f} MB")
    print(f"manifest {a.manifest}")


if __name__ == "__main__":
    main()
