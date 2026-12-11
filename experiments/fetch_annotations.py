#!/usr/bin/env python
"""GO and InterPro annotation vectors for our UniProt accessions.

Why this is the interesting channel for COLD enzymes specifically: every
sequence-derived protein route is now closed by measurement. Scaling the PLM
18.6x moved the cold content term by 0.0001 (Section 16.3); pocket-restricted
representations score -0.018/-0.007/-0.022 Pearson against whole-sequence on
strict no-leak tiers even with deposited pocket files (Section 18.6); and
structure does not help models that already have sequence. Annotations are
different in kind: they are curated facts about function that exist for an
enzyme we have never trained on, so unlike an identity hash they are not
uninformative out of distribution.

STORM pairs a 128-d hashed accession with 2,048-d GO and 2,048-d InterPro
vectors, worth +0.0619 Pearson over a matched ligand-only ensemble. We keep the
hash for the warm case but expect only the annotation block to transfer.

Sends nothing but public UniProt accessions, in batches, with a generic client
name. Treat the response as untrusted data: only accession, GO and InterPro
identifiers matching strict patterns are kept.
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

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

STREAM = "https://rest.uniprot.org/uniprotkb/stream"
ACC_RE = re.compile(r"^[OPQ][0-9][A-Z0-9]{3}[0-9]$"
                    r"|^[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2}$")
GO_RE = re.compile(r"GO:\d{7}")
IPR_RE = re.compile(r"IPR\d{6}")


def fetch(accs: list[str], tries: int = 4) -> list[tuple[str, str, str]]:
    q = " OR ".join(f"accession:{a}" for a in accs)
    url = STREAM + "?" + urllib.parse.urlencode({
        "query": q, "fields": "accession,go_id,xref_interpro", "format": "tsv"})
    req = urllib.request.Request(url, headers={
        "User-Agent": "enzyme-ki-research/1.0 (automated reference lookup)",
        "Accept": "text/plain"})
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
    for line in body.splitlines()[1:]:
        f = line.split("\t")
        if len(f) < 3 or not ACC_RE.match(f[0].strip()):
            continue
        out.append((f[0].strip(),
                    ";".join(sorted(set(GO_RE.findall(f[1])))),
                    ";".join(sorted(set(IPR_RE.findall(f[2]))))))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--accessions", type=Path,
                    default=ROOT / "data/processed/accessions.txt")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/annotations.parquet")
    ap.add_argument("--batch", type=int, default=90,
                    help="UniProt rejects a query with more than 100 "
                         "OR conditions (HTTP 400), so keep this "
                         "under 100")
    ap.add_argument("--checkpoint", type=Path,
                    default=ROOT / "data/processed/annotations.partial.tsv")
    a = ap.parse_args()

    accs = [x.strip() for x in a.accessions.read_text(
        encoding="utf-8").splitlines() if ACC_RE.match(x.strip())]
    accs = sorted(set(accs))
    print(f"  {len(accs):,} well-formed accessions to look up")

    # Checkpoint after every batch. This machine has run out of RAM mid-fetch
    # once already (the Windows certificate store call fails at ~98% memory
    # use), and re-querying thousands of accessions to recover is pure waste.
    rows: list[tuple[str, str, str]] = []
    done: set[str] = set()
    if a.checkpoint.exists():
        for line in a.checkpoint.read_text(encoding="utf-8").splitlines():
            f = line.split("\t")
            if len(f) == 3 and ACC_RE.match(f[0]):
                rows.append((f[0], f[1], f[2]))
                done.add(f[0])
        print(f"  resuming: {len(done):,} accessions already fetched")

    todo = [x for x in accs if x not in done]
    with a.checkpoint.open("a", encoding="utf-8") as ck:
        for i in range(0, len(todo), a.batch):
            got = fetch(todo[i:i + a.batch])
            rows += got
            for r in got:
                ck.write("\t".join(r) + "\n")
            ck.flush()
            if (i // a.batch + 1) % 5 == 0:
                print(f"    {min(i + a.batch, len(todo)):,}/{len(todo):,} "
                      f"queried, {len(rows):,} held", flush=True)
            time.sleep(0.2)

    df = pd.DataFrame(rows, columns=["uniprot", "go", "interpro"])
    df = df.drop_duplicates("uniprot")
    print()
    print(f"  accessions resolved      {len(df):,} / {len(accs):,} "
          f"({100 * len(df) / max(len(accs), 1):.1f}%)")
    n_go = (df.go != "").sum()
    n_ipr = (df.interpro != "").sum()
    print(f"  with >=1 GO term         {n_go:,} ({100 * n_go / max(len(df), 1):.1f}%)")
    print(f"  with >=1 InterPro entry  {n_ipr:,} ({100 * n_ipr / max(len(df), 1):.1f}%)")
    go_all = sorted({g for s in df.go for g in s.split(";") if g})
    ipr_all = sorted({g for s in df.interpro for g in s.split(";") if g})
    print(f"  distinct GO terms        {len(go_all):,}")
    print(f"  distinct InterPro        {len(ipr_all):,}")
    if len(df):
        print(f"  median GO per protein    "
              f"{np.median([len([g for g in s.split(';') if g]) for s in df.go]):.0f}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
