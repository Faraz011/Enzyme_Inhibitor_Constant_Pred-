#!/usr/bin/env python
"""Measure structure AVAILABILITY for our enzymes, without downloading any.

Why this is a live question rather than a closed one. The protein-channel
failures in 14.3, 16.3 and 18.13 all concern predicting individual pKi values,
and the published negatives on structure (PLABench's crystal-vs-3.72A result,
HonestAffinity's pocket tiers) are about the same task. 18.15 found a different
and much narrower sub-problem -- predict an unseen enzyme's mean affinity LEVEL
-- which is worth R2 +0.4368 as an oracle and which annotations alone reach
R2 +0.170 on. Nobody has tested structure on THAT. Pocket volume, buriedness
and hydrophobicity are plausible determinants of how potent an enzyme's ligands
can get, and they are not recoverable from GO terms.

But this project holds only 226 structures, all carbonic anhydrase isoforms
from the PLBD work, against 3,404 Ki enzymes. So the question is first whether
structures EXIST for our enzymes, which UniProt cross-references answer at the
cost of a few small requests. Nothing is downloaded here.

Sends nothing but public UniProt accessions, with a generic client name.
Response is treated as untrusted: only strict-pattern identifiers are kept.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

STREAM = "https://rest.uniprot.org/uniprotkb/stream"
ACC_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$"
                    r"|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")
PDB_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
UA = "enzyme-ki-research/1.0 (automated reference lookup)"


def fetch(accs: list[str], tries: int = 4) -> list[tuple[str, str, str]]:
    q = " OR ".join(f"accession:{a}" for a in accs)
    url = STREAM + "?" + urllib.parse.urlencode({
        "query": q, "fields": "accession,xref_pdb,xref_alphafolddb,length",
        "format": "tsv"})
    req = urllib.request.Request(
        url, headers={"User-Agent": UA, "Accept": "text/plain"})
    body = ""
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                body = r.read().decode("utf-8", "replace")
            break
        except (urllib.error.URLError, TimeoutError) as e:
            if t == tries - 1:
                print(f"    !! batch failed after {tries}: {e}")
                return []
            time.sleep(2 ** t)

    out = []
    lines = body.splitlines()
    for ln in lines[1:]:
        p = ln.split("\t")
        if len(p) < 3:
            continue
        acc = p[0].strip()
        if not ACC_RE.match(acc):
            continue
        pdbs = [x for x in re.split(r"[;,\s]+", p[1]) if PDB_RE.match(x)]
        af = [x for x in re.split(r"[;,\s]+", p[2]) if ACC_RE.match(x)]
        out.append((acc, ";".join(pdbs), ";".join(af)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", type=Path,
                    default=ROOT / "data/processed/accessions.txt")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/structure_xrefs.tsv")
    ap.add_argument("--batch", type=int, default=90,
                    help="UniProt rejects a query with more than 100 "
                         "OR conditions (HTTP 400), so keep this "
                         "under 100")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    accs = [x.strip() for x in open(a.accessions) if ACC_RE.match(x.strip())]
    if a.limit:
        accs = accs[: a.limit]
    print(f"querying {len(accs):,} accessions in batches of {a.batch}")

    done: set[str] = set()
    mode = "a" if a.out.exists() else "w"
    if a.out.exists():
        done = {ln.split("\t")[0] for ln in open(a.out) if ln.strip()}
        print(f"  resuming, {len(done):,} already recorded")
    todo = [x for x in accs if x not in done]

    with open(a.out, mode, encoding="utf-8") as fh:
        if mode == "w":
            fh.write("uniprot\tpdb\talphafold\n")
        for i in range(0, len(todo), a.batch):
            chunk = todo[i: i + a.batch]
            rows = fetch(chunk)
            for acc, pdbs, af in rows:
                fh.write(f"{acc}\t{pdbs}\t{af}\n")
            fh.flush()
            print(f"  {min(i + a.batch, len(todo)):,}/{len(todo):,}  "
                  f"+{len(rows)} rows")
            time.sleep(0.3)

    d = pd.read_csv(a.out, sep="\t").fillna("")
    d["n_pdb"] = pd.to_numeric(d.pdb.astype(str).apply(
        lambda s: 0 if not s or s == "nan" else len(s.split(";"))),
        errors="coerce").fillna(0).astype(int)
    d["has_af"] = d.alphafold.astype(str).str.len() > 2
    print(f"\nresolved {len(d):,} accessions")
    print(f"  with >=1 experimental PDB entry: {int((d.n_pdb > 0).sum()):,} "
          f"({(d.n_pdb > 0).mean():.1%})")
    print(f"  with an AlphaFold DB model:      {int(d.has_af.sum()):,} "
          f"({d.has_af.mean():.1%})")
    print(f"  median PDB entries where present: "
          f"{d.loc[d.n_pdb > 0, 'n_pdb'].median():.0f}")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
