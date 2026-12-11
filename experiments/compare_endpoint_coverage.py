"""Which BindingDB endpoint carries the most usable condition metadata?

Phase 0 found the Ki subset has 5.3% temperature coverage and only 283 pairs
with >= 2 distinct temperatures across 38 sequences - far too thin to train a
thermodynamic decomposition (results/PHASE0B_FINDINGS.md §10).

But Ki is not the only endpoint, and condition reporting is method-dependent:
ITC and SPR experiments essentially always record temperature, and they report
**Kd**, not Ki. If the Kd subset has materially better multi-temperature
coverage then the thermodynamic layer may be buildable there instead - a
defensible change of target, since Kd is a true thermodynamic dissociation
constant whereas an enzyme Ki can fold in mechanism-dependent terms.

This scans the export once and reports the same coverage numbers for Ki, Kd,
IC50 and EC50 side by side.

Usage:
    python -I experiments/compare_endpoint_coverage.py data/raw/BindingDB_All_202611_tsv.zip
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit import numeric, resolve_columns  # noqa: E402

ENDPOINTS = ["Ki (nM)", "Kd (nM)", "IC50 (nM)", "EC50 (nM)"]
CHUNK = 500_000


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path)
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "endpoint_coverage.json")
    args = ap.parse_args()

    z = zipfile.ZipFile(args.path)
    member = [n for n in z.namelist() if n.lower().endswith((".tsv", ".txt"))][0]
    with zipfile.ZipFile(args.path).open(member) as fh:
        header = pd.read_csv(fh, sep="\t", nrows=0, dtype=str).columns.tolist()
    cols = resolve_columns(header)

    seq, smi = cols["sequence"], cols["smiles"]
    want = [c for c in ENDPOINTS if c in header] + [cols["temp"], cols["ph"], seq, smi]
    print(f"  scanning {args.path.name} for {len([c for c in ENDPOINTS if c in header])} endpoints")

    parts = {e: [] for e in ENDPOINTS if e in header}
    seen = 0
    reader = pd.read_csv(
        zipfile.ZipFile(args.path).open(member), sep="\t", dtype=str,
        usecols=lambda c: c in want, chunksize=CHUNK,
        on_bad_lines="skip", encoding_errors="replace",
    )
    for ch in reader:
        seen += len(ch)
        print(f"    {seen:,} rows", flush=True)
        for e in parts:
            sub = ch[ch[e].notna()]
            if not len(sub):
                continue
            parts[e].append(pd.DataFrame({
                "val": numeric(sub[e]),
                "T": numeric(sub[cols["temp"]]),
                "pH": numeric(sub[cols["ph"]]),
                "seq": sub[seq],
                "smi": sub[smi],
            }))

    report = {}
    for e, chunks in parts.items():
        if not chunks:
            continue
        df = pd.concat(chunks, ignore_index=True)
        df = df[df["val"].notna() & (df["val"] > 0)]
        g = df.groupby(["smi", "seq"], dropna=False)
        n_pairs = g.ngroups
        hasT = df[df["T"].notna()]
        gT = hasT.groupby(["smi", "seq"], dropna=False)["T"].nunique()
        multi = int((gT >= 2).sum())
        rows_multi = hasT.groupby(["smi", "seq"], dropna=False)["T"].transform("nunique")
        seqs_multi = hasT[rows_multi >= 2]["seq"].nunique()
        report[e] = {
            "rows": int(len(df)),
            "unique_pairs": int(n_pairs),
            "frac_with_T": float(df["T"].notna().mean()),
            "frac_with_pH": float(df["pH"].notna().mean()),
            "pairs_with_any_T": int(hasT.groupby(["smi", "seq"], dropna=False).ngroups),
            "pairs_ge2_distinct_T": multi,
            "pairs_ge3_distinct_T": int((gT >= 3).sum()),
            "sequences_in_multiT_pairs": int(seqs_multi),
            "records_in_multiT_pairs": int((rows_multi >= 2).sum()),
        }

    print("\n" + "=" * 94)
    print("ENDPOINT COMPARISON")
    print("=" * 94)
    hdr = (f"{'endpoint':<12}{'rows':>10}{'pairs':>10}{'%T':>8}{'%pH':>8}"
           f"{'pairs>=2T':>11}{'seqs in them':>14}{'recs in them':>14}")
    print(hdr)
    print("-" * 94)
    for e, v in report.items():
        print(f"{e:<12}{v['rows']:>10,}{v['unique_pairs']:>10,}"
              f"{100 * v['frac_with_T']:>7.2f}%{100 * v['frac_with_pH']:>7.2f}%"
              f"{v['pairs_ge2_distinct_T']:>11,}"
              f"{v['sequences_in_multiT_pairs']:>14,}"
              f"{v['records_in_multiT_pairs']:>14,}")
    print("-" * 94)

    best = max(report, key=lambda e: report[e]["pairs_ge2_distinct_T"])
    print(f"\n  most multi-T pairs: {best} "
          f"({report[best]['pairs_ge2_distinct_T']:,} pairs, "
          f"{report[best]['sequences_in_multiT_pairs']:,} sequences)")
    print("  A thermodynamic decomposition needs enough *sequences* to train a\n"
          "  generalizing encoder, not just enough pairs. Judge on that column.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
