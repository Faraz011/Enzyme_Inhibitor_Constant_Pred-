"""Phase 0 audit for PLBD — the counterpart to audit.py for BindingDB.

Why PLBD matters for the physics route. The BindingDB audit (findings §10)
killed the thermodynamic layer because dH had to be *inferred* from Ki measured
at several temperatures, and only 283 pairs over 38 sequences qualified. PLBD
removes that problem at the root: its ITC table carries
**dHb,obs [kJ/mol] measured calorimetrically**, so dH is a LABEL, not an
inference. No van 't Hoff, no flat direction, no identifiability trap.

PLBD also stores, per measurement, the pH, the temperature, and the buffer —
and separately the protonation pKa and dHa of both compound and protein. That
is the full Dixon-Webb protonation-linkage physics with ground truth for every
intermediate quantity, which is more than the original plan ever assumed it
could get.

The database is a live RestfulDB server (https://plbd.org/db/main) that serves
HTML only — the .csv and .json suffixes 404 — so tables are parsed from HTML.

Usage:
    # fetch first:
    #   curl -s -L https://plbd.org/db/main/experiment_itc -o itc.html
    python -I src/audit_plbd.py itc.html --table itc
    python -I src/audit_plbd.py tsa.html --table tsa
"""

from __future__ import annotations

import argparse
import html as htmlmod
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

BASE = "https://plbd.org/db/main"
# Be gentle. rows=12000 returned "Lost connection to MySQL server during
# query" - a 500 from their database - and rows=3000 was silently truncated to
# 454. Small pages with a pause between them are both reliable and polite.
PAGE_ROWS = 250
PAGE_DELAY_S = 1.0


def safe(s: str) -> str:
    """Printable on a cp1252 console.

    Column labels contain Δ and °, and `python -I` ignores PYTHONIOENCODING,
    so printing them raw raises UnicodeEncodeError on Windows.
    """
    return str(s).encode("ascii", "replace").decode("ascii")

TAG = re.compile(r"<[^>]+>")
ROW = re.compile(r"(?s)<tr[^>]*>(.*?)</tr>")
CELL = re.compile(r"(?s)<t[dh][^>]*>(.*?)</t[dh]>")


def clean(s: str) -> str:
    s = TAG.sub(" ", s)
    s = htmlmod.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


def parse_table(path: Path) -> pd.DataFrame:
    return parse_html(path.read_text(encoding="utf-8", errors="replace"))


def parse_html(raw: str) -> pd.DataFrame:
    rows = [[clean(c.group(1)) for c in CELL.finditer(r.group(1))]
            for r in ROW.finditer(raw)]
    rows = [r for r in rows if r]
    if not rows:
        raise SystemExit("no table rows found in the HTML")
    header, body = rows[0], rows[1:]
    width = len(header)
    body = [r for r in body if len(r) == width]
    df = pd.DataFrame(body, columns=header)
    # RestfulDB repeats the column name inside each cell ("pH 7.0"); strip it
    for c in df.columns:
        lab = c.strip()
        if lab:
            df[c] = df[c].str.replace(rf"^{re.escape(lab)}\s*", "", regex=True)
    return df


def fetch_table(table: str, max_rows: int = 5000,
                cache: Path | None = None) -> pd.DataFrame:
    """Page through a PLBD table politely and concatenate the pages."""
    frames, offset = [], 0
    while offset < max_rows:
        url = f"{BASE}/{table}?rows={PAGE_ROWS}&offset={offset}"
        print(f"    GET offset={offset} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "research-audit"})
        with urllib.request.urlopen(req, timeout=120) as r:  # noqa: S310
            body = r.read().decode("utf-8", "replace")
        if "Internal Server Error" in body or "<table" not in body:
            print("    server returned no table; stopping")
            break
        if cache:
            cache.mkdir(parents=True, exist_ok=True)
            (cache / f"{table}_{offset}.html").write_text(body, encoding="utf-8")
        df = parse_html(body)
        if df.empty:
            break
        frames.append(df)
        got = len(df)
        print(f"      {got} rows", flush=True)
        if got < PAGE_ROWS:
            break
        offset += PAGE_ROWS
        time.sleep(PAGE_DELAY_S)
    if not frames:
        raise SystemExit(f"no rows retrieved for {table}")
    out = pd.concat(frames, ignore_index=True)
    # pages can overlap if the server reorders; de-duplicate on the ID column
    if "ID" in out.columns:
        out = out.drop_duplicates(subset=["ID"]).reset_index(drop=True)
    return out


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False)
         .str.extract(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", expand=False),
        errors="coerce")


def _squash(s: str) -> str:
    """Lowercase with all whitespace removed.

    Column labels come from HTML with <sub>/<sup> markup, so stripping tags
    inserts spaces: "K<sub>b,obs</sub>" becomes "K b,obs" and
    "&Delta;H<sub>b,obs</sub>" becomes "Δ H b,obs". Matching has to ignore
    that spacing or every thermodynamic column is missed - which silently
    reported 0% enthalpy coverage on a table that is almost entirely
    enthalpies.
    """
    return re.sub(r"\s+", "", s).lower()


def find(df: pd.DataFrame, *needles: str) -> str | None:
    for c in df.columns:
        low = _squash(c)
        if all(_squash(n) in low for n in needles):
            return c
    return None


def describe(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {"count": 0}
    return {"count": int(s.size), "min": float(s.min()),
            "median": float(s.median()), "max": float(s.max()),
            "mean": float(s.mean()), "sd": float(s.std()),
            "n_distinct": int(s.nunique())}


def audit(df: pd.DataFrame, kind: str, out: Path, source: str) -> dict:
    print(f"  {len(df):,} rows x {len(df.columns)} columns")

    c_cmpd = find(df, "compound") or find(df, "cmpd", "name")
    c_pbatch = find(df, "protein", "batch")
    c_ph = find(df, "ph")
    c_temp = find(df, "t [") or find(df, "temp")
    c_buf = find(df, "buffer")
    c_rel = find(df, "reliab")
    c_dh = find(df, "hb,obs") or find(df, "dh")
    c_k = find(df, "kb,obs") or find(df, "kd")
    c_struct = find(df, "primary", "group")

    for name, c in [("compound", c_cmpd), ("protein batch", c_pbatch),
                    ("pH", c_ph), ("T", c_temp), ("buffer", c_buf),
                    ("dH", c_dh), ("K", c_k), ("reliability", c_rel)]:
        print(f"    {name:15s} -> {safe(c) if c else '<ABSENT>'}")

    rep: dict = {"source": source, "kind": kind, "rows": int(len(df))}

    T = num(df[c_temp]) if c_temp else pd.Series(dtype=float)
    pH = num(df[c_ph]) if c_ph else pd.Series(dtype=float)
    dH = num(df[c_dh]) if c_dh else pd.Series(dtype=float)

    rep["has_T"] = float(T.notna().mean()) if len(T) else 0.0
    rep["has_pH"] = float(pH.notna().mean()) if len(pH) else 0.0
    rep["has_dH"] = float(dH.notna().mean()) if len(dH) else 0.0
    rep["T"] = describe(T)
    rep["pH"] = describe(pH)
    rep["dH_kJ_per_mol"] = describe(dH)

    if c_cmpd:
        rep["unique_compounds"] = int(df[c_cmpd].replace("", np.nan).nunique())
    if c_pbatch:
        rep["unique_protein_batches"] = int(
            df[c_pbatch].replace("", np.nan).nunique())
    if c_buf:
        vc = df[c_buf].replace("", np.nan).value_counts().head(8)
        rep["buffers"] = {str(k): int(v) for k, v in vc.items()}
        rep["unique_buffers"] = int(df[c_buf].replace("", np.nan).nunique())
    if c_rel:
        vc = df[c_rel].replace("", np.nan).value_counts().head(8)
        rep["reliability"] = {str(k): int(v) for k, v in vc.items()}

    # --- the numbers that decide the physics route --------------------
    if c_cmpd and c_pbatch:
        g = pd.DataFrame({"cmpd": df[c_cmpd], "prot": df[c_pbatch],
                          "T": T, "pH": pH, "dH": dH})
        g = g[g["cmpd"].ne("") & g["prot"].ne("")]
        pairs = g.groupby(["cmpd", "prot"])
        n_pairs = int(pairs.ngroups)
        nT = pairs["T"].nunique()
        npH = pairs["pH"].nunique()
        sizes = pairs.size()
        rep["pairs"] = {
            "unique_pairs": n_pairs,
            "pairs_ge2_records": int((sizes >= 2).sum()),
            "pairs_ge2_distinct_T": int((nT >= 2).sum()),
            "pairs_ge3_distinct_T": int((nT >= 3).sum()),
            "pairs_ge2_distinct_pH": int((npH >= 2).sum()),
            "frac_pairs_ge2_distinct_T": float((nT >= 2).mean()),
            "frac_pairs_ge2_distinct_pH": float((npH >= 2).mean()),
            "pairs_with_dH": int(pairs["dH"].count().gt(0).sum()),
            "max_records_per_pair": int(sizes.max()),
        }

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?",
                    help="a saved HTML page; omit to fetch from plbd.org")
    ap.add_argument("--fetch", metavar="TABLE",
                    help="PLBD table to page through, e.g. experiment_itc")
    ap.add_argument("--max-rows", type=int, default=5000)
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--table", default="itc", choices=["itc", "tsa", "other"])
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results" / "plbd_audit.json")
    args = ap.parse_args()

    if args.fetch:
        df = fetch_table(args.fetch, args.max_rows, args.cache)
        source = f"plbd.org/db/main/{args.fetch}"
    elif args.path and args.path.exists():
        df = parse_table(args.path)
        source = args.path.name
    else:
        print("ERROR: give a saved HTML path or --fetch TABLE", file=sys.stderr)
        return 2

    r = audit(df, args.table, args.out, source)

    print("\n" + "=" * 66)
    print(f"PLBD AUDIT - {args.table.upper()}")
    print("=" * 66)
    print(f"  rows                       {r['rows']:,}")
    for k in ("unique_compounds", "unique_protein_batches", "unique_buffers"):
        if k in r:
            print(f"  {k:26s} {r[k]:,}")
    print(f"  with temperature           {r['has_T']:.2%}")
    print(f"  with pH                    {r['has_pH']:.2%}")
    print(f"  with calorimetric dH       {r['has_dH']:.2%}")
    for k, lab in (("T", "T [C]"), ("pH", "pH"), ("dH_kJ_per_mol", "dH kJ/mol")):
        d = r[k]
        if d.get("count"):
            print(f"  {lab:12s} n={d['count']:>6,}  min {d['min']:>8.2f}  "
                  f"median {d['median']:>8.2f}  max {d['max']:>8.2f}  "
                  f"distinct {d['n_distinct']}")
    if "pairs" in r:
        p = r["pairs"]
        print("-" * 66)
        print(f"  unique (compound, protein) pairs   {p['unique_pairs']:,}")
        print(f"  pairs with >=2 records            {p['pairs_ge2_records']:,}")
        print(f"  pairs with >=2 distinct T         {p['pairs_ge2_distinct_T']:,}"
              f"  ({p['frac_pairs_ge2_distinct_T']:.2%})")
        print(f"  pairs with >=3 distinct T         {p['pairs_ge3_distinct_T']:,}")
        print(f"  pairs with >=2 distinct pH        {p['pairs_ge2_distinct_pH']:,}"
              f"  ({p['frac_pairs_ge2_distinct_pH']:.2%})")
        print(f"  max records for one pair          {p['max_records_per_pair']:,}")
    if "buffers" in r:
        print("-" * 66)
        print(f"  buffers: {r['buffers']}")
    print("=" * 66)
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
