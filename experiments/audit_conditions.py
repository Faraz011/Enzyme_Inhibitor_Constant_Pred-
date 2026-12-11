#!/usr/bin/env python
"""Which rows anywhere in BindingDB can feed EVERY layer of the framework?

Section 5 of the framework needs, per row: T, pH, a buffer identity, the
compound pKa and the metal-site pKa -- and, to be identifiable at all, the
SAME pair measured at two or more distinct temperatures and pH values.
results/condition_coverage.json measured that for Ki alone and found 0.96%
of condition-bearing pairs. This widens the question:

  * all four endpoints, not just Ki. Kd is the label our model already
    predicts, and a Kd row is directly comparable to an ITC Kd.
  * ENDPOINT-POOLED pairs. A pair with one Ki at 25 C and one Kd at 37 C is
    two distinct temperatures for the van 't Hoff layer, provided the assay
    layer (component 6) bridges the two endpoints -- which is exactly what
    it already does for ITC and TSA.
  * the carbonic anhydrase subset. The protonation linkage term is not
    generic: pKa_Zn and dHa_Zn describe a zinc-bound water deprotonating.
    That term is meaningful for a metalloenzyme and meaningless elsewhere,
    so CA rows are the only ones the existing physics layer can accept
    without being rewritten.

Run with -I: this reads a 595 MB download.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import audit as A  # noqa: E402  the reader, column resolver and numeric parser

ENDPOINTS = ("ki", "kd", "ic50", "ec50")
CA_PAT = "carbonic anhydrase"


def pid(smiles: str, seq: str) -> bytes:
    """8-byte pair id: the full strings are too big to keep 10^5 of."""
    h = hashlib.blake2b(digest_size=8)
    h.update(smiles.encode("utf-8", "replace"))
    h.update(b"\x00")
    h.update(seq.encode("utf-8", "replace"))
    return h.digest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", type=Path, help="BindingDB .tsv or .zip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()

    header, reader = A.open_table(a.table)
    cols = A.resolve_columns(header)
    need = {k: cols[k] for k in (*ENDPOINTS, "ph", "temp", "smiles",
                                 "sequence", "target", "organism")
            if k in cols}
    print(f"  resolved: { {k: v for k, v in need.items()} }", flush=True)

    tot = defaultdict(int)
    # pair -> set of rounded conditions, per endpoint and pooled
    T_of: dict = defaultdict(lambda: defaultdict(set))
    H_of: dict = defaultdict(lambda: defaultdict(set))
    ca_seqs: set = set()
    ca_ligs: set = set()
    ca_rows = []

    for i, ch in enumerate(reader(usecols=list(need.values()))):
        if a.max_chunks and i >= a.max_chunks:
            break
        tot["rows_read"] += len(ch)
        smi = ch[need["smiles"]].fillna("")
        seq = ch[need["sequence"]].fillna("") if "sequence" in need else pd.Series([""] * len(ch))
        T = A.numeric(ch[need["temp"]]) if "temp" in need else pd.Series(np.nan, index=ch.index)
        H = A.numeric(ch[need["ph"]]) if "ph" in need else pd.Series(np.nan, index=ch.index)
        tname = ch[need["target"]].fillna("").str.lower() if "target" in need else pd.Series([""] * len(ch))
        is_ca = tname.str.contains(CA_PAT, na=False)
        tot["ca_rows_any_endpoint"] += int(is_ca.sum())

        for ep in ENDPOINTS:
            if ep not in need:
                continue
            v = A.numeric(ch[need[ep]])
            ok = v.notna() & (v > 0) & smi.ne("") & seq.ne("")
            tot[f"{ep}_rows"] += int(ok.sum())
            tot[f"{ep}_with_T"] += int((ok & T.notna()).sum())
            tot[f"{ep}_with_pH"] += int((ok & H.notna()).sum())
            tot[f"{ep}_with_both"] += int((ok & T.notna() & H.notna()).sum())
            tot[f"{ep}_ca_rows"] += int((ok & is_ca).sum())
            tot[f"{ep}_ca_with_both"] += int((ok & is_ca & T.notna() & H.notna()).sum())

            sub = ok & (T.notna() | H.notna())
            if sub.any():
                idx = ch.index[sub]
                for j in idx:
                    k = pid(smi[j], seq[j])
                    if not np.isnan(T[j]):
                        T_of[k][ep].add(round(float(T[j]) * 2) / 2)
                        T_of[k]["_pooled"].add(round(float(T[j]) * 2) / 2)
                    if not np.isnan(H[j]):
                        H_of[k][ep].add(round(float(H[j]), 1))
                        H_of[k]["_pooled"].add(round(float(H[j]), 1))

            caok = ok & is_ca
            if caok.any():
                ca_seqs.update(seq[caok].unique())
                ca_ligs.update(smi[caok].unique())
                d = pd.DataFrame(dict(endpoint=ep, value=v[caok], T=T[caok],
                                      pH=H[caok], smiles=smi[caok],
                                      sequence=seq[caok]))
                ca_rows.append(d)
        print(f"    chunk {i}: {tot['rows_read']:,} rows, "
              f"{len(T_of):,} T-bearing pairs, {len(H_of):,} pH-bearing pairs",
              flush=True)

    def multi(store, ep):
        n2 = sum(1 for v in store.values() if len(v.get(ep, ())) >= 2)
        n3 = sum(1 for v in store.values() if len(v.get(ep, ())) >= 3)
        bearing = sum(1 for v in store.values() if v.get(ep))
        return dict(pairs_bearing=bearing, pairs_ge2=n2, pairs_ge3=n3,
                    frac_of_bearing_ge2=(n2 / bearing) if bearing else 0.0)

    out = dict(table=str(a.table), rows_read=tot["rows_read"],
               counts={k: int(v) for k, v in sorted(tot.items())},
               temperature={ep: multi(T_of, ep) for ep in (*ENDPOINTS, "_pooled")},
               pH={ep: multi(H_of, ep) for ep in (*ENDPOINTS, "_pooled")})

    if ca_rows:
        ca = pd.concat(ca_rows, ignore_index=True)
        ca["pair"] = ca.smiles + "|" + ca.sequence
        g = ca.groupby("pair")
        out["carbonic_anhydrase"] = dict(
            rows=len(ca),
            by_endpoint=ca.endpoint.value_counts().to_dict(),
            unique_sequences=len(ca_seqs), unique_ligands=len(ca_ligs),
            unique_pairs=int(g.ngroups),
            rows_with_T=int(ca["T"].notna().sum()),
            rows_with_pH=int(ca["pH"].notna().sum()),
            rows_with_both=int((ca["T"].notna() & ca["pH"].notna()).sum()),
            pairs_ge2_distinct_T=int((g["T"].nunique() >= 2).sum()),
            pairs_ge2_distinct_pH=int((g["pH"].nunique() >= 2).sum()),
            pairs_ge2_endpoints=int((g["endpoint"].nunique() >= 2).sum()),
            T_values=sorted(ca["T"].dropna().round(1).unique().tolist())[:40],
            pH_values=sorted(ca["pH"].dropna().round(1).unique().tolist())[:40],
        )
        ca.to_parquet(a.out.with_suffix(".ca.parquet"), index=False)
        print(f"  wrote {a.out.with_suffix('.ca.parquet')}  ({len(ca):,} CA rows)")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
