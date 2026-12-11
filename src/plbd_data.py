"""Assemble the PLBD modelling table for the physics route.

Joins PLBD's ITC observations to everything the protonation-linkage physics
needs, and to PLBD's own *intrinsic* enthalpies, which serve as an answer key.

    experiment_itc                 Kb,obs, dHb,obs, pH, T, buffer  (1,217 rows)
      -> compound                  SMILES                          (831)
      -> protein_batch -> protein  sequence, UniProt, isozyme       (185 / 50)
      -> best_compound_protonation_pka / _dah    pKa_c, dHa_c      (437 / 130)
      -> best_protein_protonation_pka / _dah     pKa_Zn, dHa_Zn    (62 / 58)
      -> best_buffer_protonation                 pKa_buf, dHa_buf  (18)
      -> dbh_int_itc_all_cas       dH_int answer key, wide by isozyme (112)

Every PLBD reference cell looks like "VD12-70 (id = 2380)", so ids are parsed
out of the text rather than relying on label strings.

Protonation values are tabulated per temperature (mostly 25 and 37 C) while
ITC runs span 7-43 C, so values are matched on exact temperature where
possible and otherwise on the nearest tabulated temperature, with the gap
recorded in `*_T_gap` columns so a strict subset can be selected later.

Usage:
    python -I src/plbd_data.py --cache <dir-with-plbd_tables> --out data/processed/plbd.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REF = re.compile(r"\(id\s*=\s*(\d+)\)")
NUM = re.compile(r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)")
# PLBD protein names carry the systematic isozyme NUMBER, which is
# unambiguous: "Carbonic anhydrase 9; CA IXm" -> 9 -> "CA IX". Parse that,
# not the roman numeral in the short name. Short names are written a dozen
# ways (CA IXm, chCA IX(6 mut.), 6xHis-CA VII, CA VIe, CA VA-6xHis) and a
# roman-numeral regex either misses them -- chCA has no word boundary before
# CA -- or matches its own empty first alternative and silently labels
# CA VI, CA VII and CA IX all as "CA ". The number never varies.
ISOZYME_NUM = re.compile(r"carbonic\s+anhydrase\s+(\d+)\s*([AB]?)", re.I)
ROMAN = {1: "I", 2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII",
         8: "VIII", 9: "IX", 10: "X", 11: "XI", 12: "XII", 13: "XIII",
         14: "XIV", 15: "XV"}


def ref_id(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.extract(REF, expand=False),
                         errors="coerce")


def num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype(str).str.replace(",", "", regex=False)
         .str.extract(NUM, expand=False), errors="coerce")


def _squash(x: str) -> str:
    return re.sub(r"\s+", "", x).lower()


def col(df: pd.DataFrame, *needles: str) -> str | None:
    for c in df.columns:
        if all(_squash(n) in _squash(c) for n in needles):
            return c
    return None


def ref_col(df: pd.DataFrame, *needles: str) -> str | None:
    """Pick the matching column that actually carries "(id = N)" references.

    Several PLBD tables have both a label column and a reference column whose
    names both match a plain substring search - e.g. "Protein label" holding
    "P-0001" and "Protein" holding "Carbonic anhydrase 1 (id = 1)". Taking the
    first match silently joins on a column with no ids and yields zero rows,
    which is how the protein protonation join first came back empty.
    """
    cands = [c for c in df.columns
             if all(_squash(n) in _squash(c) for n in needles)]
    for c in cands:
        if df[c].astype(str).str.contains(r"\(id\s*=\s*\d+\)", regex=True,
                                          na=False).any():
            return c
    return cands[0] if cands else None


def load(cache: Path, name: str) -> pd.DataFrame:
    p = cache / f"{name}.csv"
    if not p.exists():
        raise SystemExit(f"missing {p}. Fetch it with src/audit_plbd.py --fetch {name}")
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def isozyme_of(name: str) -> str | None:
    """Biological isozyme for a PLBD protein name, e.g. "CA IX"; None if not a CA.

    Resolved from the systematic number, so every construct of one isozyme
    -- 6xHis-tagged, chimeric, murine, the m/e/ym variants -- maps to the same
    target. Construct identity is already carried by prot_id, and the
    per-protein random effect is what absorbs construct differences; this
    column is the grouping a per-isozyme model is built on.

    PLBD writes one isozyme two ways where the systematic name and the short
    name disagree ("Carbonic anhydrase 5B; CA VAm", 4 rows). The systematic
    number wins: it is the curated field and it is never abbreviated.
    """
    if not isinstance(name, str):
        return None
    m = ISOZYME_NUM.search(name)
    if not m:
        return None
    n = int(m.group(1))
    if n not in ROMAN:
        return None
    return "CA " + ROMAN[n] + m.group(2).upper()


def nearest_by_T(
    target: pd.DataFrame, key: str, T_col: str,
    table: pd.DataFrame, t_key: str, t_T: str, value_cols: dict[str, str],
    prefix: str,
) -> pd.DataFrame:
    """Attach tabulated values matched on key, choosing the nearest temperature.

    Returns `target` with `prefix`-named value columns plus `<prefix>_T_gap`,
    the absolute temperature difference in C between the experiment and the
    tabulated value that was used.
    """
    tab = table[[t_key, t_T] + list(value_cols)].copy()
    tab = tab.rename(columns={t_key: "_k", t_T: "_T", **value_cols})
    tab = tab.dropna(subset=["_k"])
    out_cols = list(value_cols.values())

    best: dict[tuple, tuple] = {}
    for k, T, *vals in tab[["_k", "_T"] + out_cols].itertuples(index=False):
        if pd.isna(k):
            continue
        best.setdefault(k, []).append((T, vals))

    rows = []
    for k, T in zip(target[key], target[T_col]):
        cands = best.get(k)
        if not cands or pd.isna(T):
            rows.append([np.nan] * len(out_cols) + [np.nan])
            continue
        usable = [(abs((cT if not pd.isna(cT) else 1e9) - T), cT, v)
                  for cT, v in cands]
        gap, cT, vals = min(usable, key=lambda x: x[0])
        rows.append(list(vals) + [gap if gap < 1e8 else np.nan])

    add = pd.DataFrame(rows, columns=out_cols + [f"{prefix}_T_gap"],
                       index=target.index)
    return pd.concat([target, add], axis=1)


def _observations(raw: pd.DataFrame, technique: str) -> pd.DataFrame:
    """Canonical observation columns from one PLBD experiment table.

    experiment_itc and experiment_tsa carry the same identity, condition and
    affinity fields under the same header names, so one mapping serves both.
    TSA has no calorimetric enthalpy column and no n factor; both become NaN.
    Those rows are KEPT -- itc_data builds m_dh from isfinite(dH_obs), so the
    enthalpy term of the loss is masked off for them while the affinity term
    and the whole physics forward pass still run, because TSA does record
    temperature, pH and buffer.

    Reference columns go through ref_col, not col: the TSA table has both
    "Buffer" and "Buffer conc [mM]", and only the first carries "(id = N)".
    """
    dh_c = col(raw, "hb,obs")
    n_c = col(raw, "nfactor")
    if n_c and "dilution" in _squash(n_c):
        # "Dilution factor" squashes to "dilutionfactor", which CONTAINS
        # "nfactor", so a plain substring search picks the titration dilution
        # factor as the binding stoichiometry. TSA has no n factor column.
        n_c = None
    out = pd.DataFrame({
        "exp_id": raw[col(raw, "ID")],
        "technique": technique,
        "cmpd_id": ref_id(raw[ref_col(raw, "compound")]),
        "pbatch_id": ref_id(raw[ref_col(raw, "protein", "batch")]),
        "buffer_id": ref_id(raw[ref_col(raw, "buffer")]),
        "pH": num(raw[col(raw, "pH")]),
        "T_C": num(raw[col(raw, "t[")]),
        "Kb_obs": num(raw[col(raw, "kb,obs")]),
        "dH_obs": num(raw[dh_c]) if dh_c else np.nan,
        "reliability": raw[col(raw, "reliab")],
        "n_factor": num(raw[n_c]) if n_c else np.nan,
    })
    out["T_K"] = out["T_C"] + 273.15

    # PLBD headers carry non-ASCII (the enthalpy column is "<delta> H b,obs
    # [kJ/mol]", temperature is "T [<degree>C]"), and a Windows console is
    # cp1252, so printing them raw aborts the build with UnicodeEncodeError.
    def ascii_(x):
        return str(x).encode("ascii", "replace").decode("ascii")
    print(f"  {technique:4s} {len(out):6d} rows  "
          f"cmpd={ascii_(ref_col(raw, 'compound')):22s} "
          f"T={ascii_(col(raw, 't[')):10s} "
          f"K={ascii_(col(raw, 'kb,obs')):18s} dH={ascii_(dh_c)}")
    return out


def build(cache: Path, with_tsa: bool = True) -> tuple[pd.DataFrame, dict]:
    itc = load(cache, "experiment_itc")
    cmpd = load(cache, "compound")
    pbatch = load(cache, "protein_batch")
    prot = load(cache, "protein")
    cpka = load(cache, "best_compound_protonation_pka")
    cdah = load(cache, "best_compound_protonation_dah")
    ppka = load(cache, "best_protein_protonation_pka")
    pdah = load(cache, "best_protein_protonation_dah")
    bprot = load(cache, "best_buffer_protonation")

    s: dict = {"itc_rows": len(itc)}

    # ---- observations -------------------------------------------------
    # ITC carries the enthalpy the physics layer needs; TSA carries roughly
    # eight times as many affinity measurements over four times the compounds
    # and no enthalpy at all. They are concatenated BEFORE every enrichment
    # join below, so SMILES, sequence and the protonation constants are
    # resolved once for both techniques.
    print("resolved observation columns:")
    frames = [_observations(itc, "ITC")]
    if with_tsa:
        try:
            tsa = load(cache, "experiment_tsa")
        except SystemExit:
            print("  experiment_tsa.csv absent -- building ITC only")
            tsa = None
        if tsa is not None:
            frames.append(_observations(tsa, "TSA"))
            s["tsa_rows"] = len(tsa)
    df = pd.concat(frames, ignore_index=True)

    # ---- compound: SMILES ---------------------------------------------
    c = pd.DataFrame({
        "cmpd_id": num(cmpd[col(cmpd, "ID")]),
        "smiles": cmpd[col(cmpd, "smiles")],
        "cmpd_name": cmpd[col(cmpd, "name")],
    }).drop_duplicates("cmpd_id")
    df = df.merge(c, on="cmpd_id", how="left")

    # ---- protein: batch -> protein -> sequence ------------------------
    pb = pd.DataFrame({
        "pbatch_id": num(pbatch[col(pbatch, "ID")]),
        "prot_id": ref_id(pbatch[col(pbatch, "protein")]),
    }).drop_duplicates("pbatch_id")
    pr = pd.DataFrame({
        "prot_id": num(prot[col(prot, "ID")]),
        "sequence": prot[col(prot, "sequence")].str.replace(r"\s+", "", regex=True),
        "uniprot": prot[col(prot, "uniprot")],
        "prot_name": prot[col(prot, "name")],
    }).drop_duplicates("prot_id")
    df = df.merge(pb, on="pbatch_id", how="left").merge(pr, on="prot_id", how="left")
    df["isozyme"] = df["prot_name"].map(isozyme_of)

    # ---- protonation, matched on nearest temperature ------------------
    cpka2 = pd.DataFrame({"k": ref_id(cpka[ref_col(cpka, "compound")]),
                          "T": num(cpka[col(cpka, "t[")]),
                          "v": num(cpka[col(cpka, "pka")])})
    df = nearest_by_T(df, "cmpd_id", "T_C", cpka2, "k", "T",
                      {"v": "pKa_cmpd"}, "pKa_cmpd")

    cdah2 = pd.DataFrame({"k": ref_id(cdah[ref_col(cdah, "compound")]),
                          "T": num(cdah[col(cdah, "t[")]),
                          "v": num(cdah[col(cdah, "ha[kj/mol]")])})
    df = nearest_by_T(df, "cmpd_id", "T_C", cdah2, "k", "T",
                      {"v": "dHa_cmpd"}, "dHa_cmpd")

    ppka2 = pd.DataFrame({"k": ref_id(ppka[ref_col(ppka, "protein")]),
                          "T": num(ppka[col(ppka, "t[")]),
                          "v": num(ppka[col(ppka, "pka,zn")])})
    df = nearest_by_T(df, "prot_id", "T_C", ppka2, "k", "T",
                      {"v": "pKa_Zn"}, "pKa_Zn")

    pdah2 = pd.DataFrame({"k": ref_id(pdah[ref_col(pdah, "protein")]),
                          "T": num(pdah[col(pdah, "t[")]),
                          "v": num(pdah[col(pdah, "ha,zn[kj/mol]")])})
    df = nearest_by_T(df, "prot_id", "T_C", pdah2, "k", "T",
                      {"v": "dHa_Zn"}, "dHa_Zn")

    b2 = pd.DataFrame({"k": ref_id(bprot[col(bprot, "buffer")]),
                       "T": num(bprot[col(bprot, "t[")]),
                       "pka": num(bprot[col(bprot, "pka")]),
                       "dha": num(bprot[col(bprot, "ha[kj/mol]")])})
    df = nearest_by_T(df, "buffer_id", "T_C", b2, "k", "T",
                      {"pka": "pKa_buf", "dha": "dHa_buf"}, "buf")

    # ---- answer key: PLBD's own intrinsic dH, wide -> long ------------
    key = load(cache, "dbh_int_itc_all_cas")
    id_cols = [c for c in key.columns if "kJ/mol" not in c]
    val_cols = [c for c in key.columns if "kJ/mol" in c]
    long = key.melt(id_vars=[c for c in id_cols if c in ("Cmpd ID", "T [°C]")
                             or col(key, "cmpdid") == c or col(key, "t[") == c],
                    value_vars=val_cols, var_name="iso_col", value_name="dH_int_key")
    long["cmpd_id"] = ref_id(long[col(key, "cmpdid")])
    long["T_C"] = num(long[col(key, "t[")])
    long["isozyme"] = long["iso_col"].str.replace(r"\s*\[kJ/mol\]", "", regex=True)\
                                     .str.strip().str.upper()
    long["dH_int_key"] = num(long["dH_int_key"])
    long = long.dropna(subset=["cmpd_id", "dH_int_key"])[
        ["cmpd_id", "isozyme", "T_C", "dH_int_key"]]
    s["answer_key_values"] = int(len(long))

    df = df.merge(long, on=["cmpd_id", "isozyme", "T_C"], how="left")

    # ---- derived ------------------------------------------------------
    df["Kd_obs_M"] = 1.0 / df["Kb_obs"]
    df["pKd_obs"] = -np.log10(df["Kd_obs_M"])

    s.update({
        "rows": int(len(df)),
        "rows_by_technique": df["technique"].value_counts().to_dict(),
        "compounds_by_technique": df.groupby("technique")["cmpd_id"]
                                    .nunique().to_dict(),
        "with_dH_obs": int(df["dH_obs"].notna().sum()),
        "with_smiles": int(df["smiles"].ne("").sum()),
        "with_sequence": int(df["sequence"].ne("").sum()),
        "with_pKa_cmpd": int(df["pKa_cmpd"].notna().sum()),
        "with_dHa_cmpd": int(df["dHa_cmpd"].notna().sum()),
        "with_pKa_Zn": int(df["pKa_Zn"].notna().sum()),
        "with_dHa_Zn": int(df["dHa_Zn"].notna().sum()),
        "with_dHa_buf": int(df["dHa_buf"].notna().sum()),
        "with_answer_key": int(df["dH_int_key"].notna().sum()),
        "unique_compounds": int(df["cmpd_id"].nunique()),
        "unique_proteins": int(df["prot_id"].nunique()),
        "unique_isozymes": int(df["isozyme"].nunique()),
        "complete_for_physics": int(
            (df[["dH_obs", "pH", "T_C", "pKa_cmpd", "pKa_Zn", "dHa_cmpd",
                 "dHa_Zn", "dHa_buf"]].notna().all(axis=1)).sum()),
    })
    return df, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True,
                    help="directory containing plbd_tables/*.csv")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "data" / "processed" / "plbd_itc.parquet")
    ap.add_argument("--summary", type=Path,
                    default=ROOT / "results" / "plbd_join_summary.json")
    ap.add_argument("--no-tsa", action="store_true",
                    help="build from experiment_itc only (the pre-2026-12 "
                         "behaviour), ignoring experiment_tsa")
    ap.add_argument("--force", action="store_true",
                    help="allow overwriting an existing --out")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(
            f"{args.out} exists and every published result was built on it. "
            f"Write the merged table elsewhere "
            f"(--out .../plbd_merged.parquet) or pass --force to overwrite.")

    cache = args.cache / "plbd_tables" if (args.cache / "plbd_tables").exists() \
        else args.cache
    df, s = build(cache, with_tsa=not args.no_tsa)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(s, indent=2), encoding="utf-8")

    print("=" * 62)
    print("PLBD JOIN SUMMARY")
    print("=" * 62)
    for k, v in s.items():
        if isinstance(v, dict):
            inner = "  ".join(f"{kk}={vv:,}" for kk, vv in sorted(v.items()))
            print(f"  {k:26s} {inner}")
        else:
            print(f"  {k:26s} {v:,}")
    print("=" * 62)
    print(f"  table   -> {args.out}")
    print(f"  summary -> {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
