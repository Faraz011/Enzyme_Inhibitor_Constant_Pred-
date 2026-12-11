#!/usr/bin/env python
"""Build the multi-endpoint training table and the UniProt accession map.

Section 18.8's plan needs two things the current pipeline does not produce:

  1. ALL FOUR ENDPOINTS in one table (Ki, IC50, Kd, EC50) with an endpoint
     label kept per row, never pooled. Section 14.4 measured the Ki-IC50
     offset at sd 1.071, which exceeds our whole model error, so pooling the
     VALUES is ruled out. The published alternative (Boltz-2) keeps a single
     head but adds an endpoint code plus a within-assay pairwise-difference
     loss: the Cheng-Prusoff correction term is constant inside one assay and
     cancels in the difference, so the extra rows teach the model chemistry
     without importing the offset.

  2. UniProt accessions per sequence. These unlock GO and InterPro annotation
     vectors, which are the only protein signal in STORM's recipe that can
     transfer to an enzyme we have never trained on: an identity hash of an
     unseen accession is by construction uninformative, but its functional
     annotations are not. Section 18.6 closed every sequence-derived route
     (bigger PLM, pocket pooling, structure), so annotations are the remaining
     untested protein channel.

Also records an assay key. BindingDB has no assay id, so the publication is
the closest available proxy for "one assay"; this is the same key Section 15.2
used, and its limits are known and recorded there.

Run with -I and pass the archive path as an argument: it is downloaded data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import audit                                             # noqa: E402
from audit import numeric, open_table, resolve_columns    # noqa: E402

ENDPOINTS = ["ki", "ic50", "kd", "ec50"]
MAX_SEQ = 1022          # ESM-2 context, matches the rest of the project
MIN_P, MAX_P = 2.0, 12.0


def find_uniprot(header: list[str]) -> tuple[str | None, str | None]:
    """SwissProt primary id of chain 1, then TrEMBL as the fallback.

    Chain 1 only: the project excludes multi-chain targets, so later chains
    are never the binding entity for a row we keep.
    """
    sp = tr = None
    for h in header:
        n = audit.norm(h)
        if "swissprot" in n and "primary id" in n and "chain 1" in n:
            sp = sp or h
        if "trembl" in n and "primary id" in n and "chain 1" in n:
            tr = tr or h
    return sp, tr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--chunk", type=int, default=40000)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data/processed/multiendpoint.parquet")
    a = ap.parse_args()

    audit.CHUNK = int(a.chunk)
    header, reader = open_table(a.archive)
    cols = resolve_columns(header)
    sp_col, tr_col = find_uniprot(header)
    print(f"  uniprot columns: swissprot={sp_col!r}  trembl={tr_col!r}")

    want = [cols[k] for k in ("smiles", "sequence", "doi", "pmid", "source",
                              "temp", "ph", "target", "organism")
            if k in cols]
    want += [cols[e] for e in ENDPOINTS if e in cols]
    if "sequence2" in cols:
        want.append(cols["sequence2"])
    for c in (sp_col, tr_col):
        if c:
            want.append(c)
    want = list(dict.fromkeys(want))

    keep: list[pd.DataFrame] = []
    n_raw = n_multichain = 0
    for i, ch in enumerate(reader(usecols=want), 1):
        n_raw += len(ch)
        seq = ch[cols["sequence"]].fillna("").str.strip().str.upper()
        smi = ch[cols["smiles"]].fillna("").str.strip()

        ok = (seq != "") & (smi != "") & (seq.str.len() <= MAX_SEQ)
        if "sequence2" in cols:
            multi = ch[cols["sequence2"]].fillna("").str.strip() != ""
            n_multichain += int((ok & multi).sum())
            ok &= ~multi

        # one row per (row, endpoint) that actually carries a value
        parts = []
        for e in ENDPOINTS:
            if e not in cols:
                continue
            v = numeric(ch[cols[e]])
            m = ok & v.notna() & (v > 0)
            if not m.any():
                continue
            p = 9.0 - np.log10(v[m].to_numpy(dtype=float))   # nM -> p-units
            good = (p >= MIN_P) & (p <= MAX_P)
            idx = v[m].index[good]
            if len(idx) == 0:
                continue
            part = pd.DataFrame({
                "smiles": smi.loc[idx].to_numpy(),
                "sequence": seq.loc[idx].to_numpy(),
                "endpoint": e,
                "pvalue": p[good].astype(np.float32),
            }, index=idx)
            for name, key in (("doi", "doi"), ("pmid", "pmid"),
                              ("source", "source"), ("target", "target"),
                              ("organism", "organism")):
                if key in cols:
                    part[name] = ch[cols[key]].loc[idx].fillna("").to_numpy()
            for name, key in (("T_C", "temp"), ("pH_raw", "ph")):
                if key in cols:
                    part[name] = numeric(ch[cols[key]]).loc[idx].to_numpy()
            part["uniprot"] = ""
            for c in (sp_col, tr_col):
                if c:
                    u = ch[c].loc[idx].fillna("").str.strip().str.split(",").str[0]
                    part["uniprot"] = part["uniprot"].where(
                        part["uniprot"] != "", u.to_numpy())
            parts.append(part)

        if parts:
            keep.append(pd.concat(parts, ignore_index=True))
        if i % 10 == 0:
            held = sum(len(k) for k in keep)
            print(f"    {n_raw:,} rows read   {held:,} endpoint rows held",
                  flush=True)

    df = pd.concat(keep, ignore_index=True)
    del keep

    # the assay proxy: publication, else source, else a per-row singleton
    pub = np.where(df.doi.to_numpy() != "", "doi:" + df.doi.astype(str),
                   np.where(df.pmid.to_numpy() != "",
                            "pmid:" + df.pmid.astype(str), ""))
    df["assay"] = np.where(pub != "", pub,
                           "none:" + np.arange(len(df)).astype(str))

    print()
    print(f"  raw rows read            {n_raw:,}")
    print(f"  dropped, multi-chain     {n_multichain:,}")
    print(f"  endpoint rows kept       {len(df):,}")
    print()
    for e in ENDPOINTS:
        m = df.endpoint == e
        if m.any():
            print(f"    {e:<6} {int(m.sum()):>9,} rows "
                  f"{df.loc[m, 'sequence'].nunique():>7,} sequences "
                  f"mean p {df.loc[m, 'pvalue'].mean():.3f} "
                  f"sd {df.loc[m, 'pvalue'].std():.3f}")
    print()
    has_u = df.uniprot != ""
    print(f"  rows with a UniProt id   {int(has_u.sum()):,} "
          f"({100 * has_u.mean():.1f}%)")
    print(f"  distinct accessions      {df.loc[has_u, 'uniprot'].nunique():,}")
    print(f"  distinct sequences       {df.sequence.nunique():,}")
    print(f"  distinct assays          {df.assay.nunique():,}")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(a.out, index=False)
    print(f"\n  wrote {a.out}")

    # the accession list for the annotation fetch, newline-delimited
    acc = sorted(set(df.loc[has_u, "uniprot"]) - {""})
    acc_path = a.out.with_name("accessions.txt")
    acc_path.write_text("\n".join(acc), encoding="utf-8")
    print(f"  wrote {acc_path}  ({len(acc):,} accessions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
