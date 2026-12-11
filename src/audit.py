"""Phase 0 - BindingDB audit and decision gate.

Implements stage2-ki-bindingdb-plan.md §3 and experiment-plan.md §3.
Nothing downstream is decidable until this runs.

Handles the practical issues the plans flag:
  - irregular whitespace in BindingDB headers ("BindingDB Target Chain  Sequence")
  - censored values (">100", "<0.5", "~5") kept as a flag, never silently stripped
  - the 567 MB export not fitting in memory (Risk 7) -> chunked reading
  - reads a .zip directly, or an already-extracted .tsv

Usage:
    python -I src/audit.py data/raw/BindingDB_All_202611_tsv.zip
    python -I src/audit.py data/raw/BindingDB_PDSPKi_202611_tsv.zip --out data/audit_report.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK = 500_000

WANTED = {
    "ki": "Ki (nM)",
    "ic50": "IC50 (nM)",
    "kd": "Kd (nM)",
    "ec50": "EC50 (nM)",
    "ph": "pH",
    "temp": "Temp (C)",
    "smiles": "Ligand SMILES",
    "doi": "Article DOI",
    "pmid": "PMID",
    "source": "Curation/DataSource",
    "reactant": "BindingDB Reactant_set_id",
    # binding kinetics - relevant to candidate project #1 in the research
    # brief (kon/koff/residence time), which assumed SPR instrument access
    # was required. BindingDB carries these columns directly.
    "koff": "koff (s-1)",
    "kon": "kon (M-1-s-1)",
    # for the temporal split (stage2 §4)
    "pubdate": "Date of publication",
    "target": "Target Name",
    "organism": "Target Source Organism According to Curator or DataSource",
}


def norm(name: str) -> str:
    """Collapse irregular whitespace so header lookups are robust."""
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def resolve_columns(header: list[str]) -> dict:
    """Map logical names -> actual header strings present in the file."""
    by_norm = {norm(h): h for h in header}
    cols = {}
    for key, want in WANTED.items():
        hit = by_norm.get(norm(want))
        if hit is not None:
            cols[key] = hit
    # Target chain sequence: header spelling varies, and the export repeats
    # the whole target block up to 50 times for multimeric targets
    # ("... Sequence 1" .. "... Sequence 50"). Chain 1 is the primary chain;
    # chain 2 being non-empty marks a multi-chain target, which stage2 §4
    # excludes from v1.
    seqcols = [h for h in header
               if "target chain" in norm(h) and "sequence" in norm(h)]
    if seqcols:
        cols["sequence"] = seqcols[0]
        if len(seqcols) > 1:
            cols["sequence2"] = seqcols[1]
        cols["_n_chain_cols"] = len(seqcols)
    # substrate concentration / Km, for the Cheng-Prusoff bridge (expect absent)
    for h in header:
        n = norm(h)
        if "km" in n and "nm" in n:
            cols.setdefault("km", h)
        if "substrate" in n and ("conc" in n or "nm" in n):
            cols.setdefault("substrate_conc", h)
    return cols


#   leading sign, digits with optional decimal point, optional exponent
_NUM_RE = r"([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"


def numeric(s: pd.Series) -> pd.Series:
    """Parse a BindingDB numeric field, tolerating operators AND unit suffixes.

    This must extract the first number in the string rather than cast the whole
    string. BindingDB writes temperatures as "25.00 C" - with a trailing unit -
    so a plain pd.to_numeric() returns NaN for EVERY temperature and makes the
    column look 100% empty. That bug reported 0% temperature coverage instead
    of the true 5.3%, which would have retired the thermodynamic layer for the
    wrong reason. See tests/test_audit.py::test_numeric_strips_unit_suffixes.

    Handled: ">100", "<0.5", "~3", "25.00 C", "1,000", "1.5e-3".
    Note: a range such as "20-25" yields its lower bound, 20.
    """
    txt = s.astype(str).str.strip().str.replace(",", "", regex=False)
    return pd.to_numeric(txt.str.extract(_NUM_RE, expand=False), errors="coerce")


def censored(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str[0].isin(["<", ">", "~"])


def censor_op(s: pd.Series) -> pd.Series:
    """The censoring operator, or "" - needed for a Tobit likelihood.

    A boolean flag is not enough: the direction decides which tail of the
    Gaussian the observation contributes. In Ki (nM),

        ">100"  -> true Ki is ABOVE 100   -> pKi_true <= reported  (pKi left-censored)
        "<0.5"  -> true Ki is BELOW 0.5   -> pKi_true >= reported  (pKi right-censored)

    so the direction flips when nM is converted to pKi. "~" marks an
    approximate value rather than a bound and is treated as uncensored.
    """
    first = s.astype(str).str.strip().str[0]
    return first.where(first.isin(["<", ">", "~"]), "")


def open_table(path: Path):
    """Yield (header, chunk_iterator_factory) for a .tsv or a .zip of one."""
    if path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(path)
        members = [m for m in zf.namelist() if m.lower().endswith((".tsv", ".txt"))]
        if not members:
            raise SystemExit(f"no .tsv inside {path}: {zf.namelist()[:10]}")
        member = members[0]
        print(f"  reading '{member}' from {path.name}")

        def reader(usecols=None):
            # a fresh handle per pass; ZipFile members are not seekable twice
            z = zipfile.ZipFile(path)
            return pd.read_csv(
                z.open(member), sep="\t", low_memory=False,
                on_bad_lines="skip", chunksize=CHUNK, usecols=usecols,
                dtype=str, encoding="utf-8", encoding_errors="replace",
            )

        with zf.open(member) as fh:
            header = pd.read_csv(
                fh, sep="\t", nrows=0, dtype=str,
                encoding="utf-8", encoding_errors="replace",
            ).columns.tolist()
        return header, reader

    def reader(usecols=None):
        return pd.read_csv(
            path, sep="\t", low_memory=False, on_bad_lines="skip",
            chunksize=CHUNK, usecols=usecols, dtype=str,
            encoding="utf-8", encoding_errors="replace",
        )

    header = pd.read_csv(
        path, sep="\t", nrows=0, dtype=str,
        encoding="utf-8", encoding_errors="replace",
    ).columns.tolist()
    return header, reader


def describe(s: pd.Series) -> dict:
    s = s.dropna()
    if s.empty:
        return {"count": 0}
    q = s.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    return {
        "count": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std()),
        "min": float(s.min()),
        "p1": float(q.loc[0.01]),
        "p25": float(q.loc[0.25]),
        "median": float(q.loc[0.5]),
        "p75": float(q.loc[0.75]),
        "p99": float(q.loc[0.99]),
        "max": float(s.max()),
    }


def audit(path: Path, out_json: Path, keep_parquet: Path | None = None) -> dict:
    header, reader = open_table(path)
    cols = resolve_columns(header)

    print(f"  {len(header)} columns in file")
    missing = [k for k in ("ki", "smiles", "sequence", "ph", "temp") if k not in cols]
    if missing:
        print(f"  !! missing expected columns: {missing}")
        print(f"     first 25 headers: {header[:25]}")
    for k in ("ki", "ic50", "ph", "temp", "sequence", "smiles", "km", "substrate_conc"):
        print(f"    {k:16s} -> {cols.get(k, '<ABSENT>')!r}")

    # _n_chain_cols is a count, not a header name
    usecols = sorted({v for v in cols.values() if isinstance(v, str)})
    ki_parts, ic50_parts = [], []
    total_rows = 0

    for n, chunk in enumerate(reader(usecols=usecols), 1):
        total_rows += len(chunk)
        print(f"    chunk {n}: {total_rows:,} rows seen", flush=True)

        if "ki" in cols:
            k = chunk[chunk[cols["ki"]].notna()].copy()
            if len(k):
                def raw(key, frame=k):
                    return frame[cols[key]] if key in cols else np.nan

                out = pd.DataFrame({
                    "smiles": raw("smiles"),
                    "sequence": raw("sequence"),
                    "censored": censored(k[cols["ki"]]),
                    "censor_op": censor_op(k[cols["ki"]]),
                    "Ki_nM": numeric(k[cols["ki"]]),
                    "T_C": numeric(k[cols["temp"]]) if "temp" in cols else np.nan,
                    "pH": numeric(k[cols["ph"]]) if "ph" in cols else np.nan,
                    "source": raw("source"),
                    "doi": raw("doi"),
                    "pmid": raw("pmid"),
                    "pubdate": raw("pubdate"),
                    "target": raw("target"),
                    "organism": raw("organism"),
                    "koff": numeric(k[cols["koff"]]) if "koff" in cols else np.nan,
                    "kon": numeric(k[cols["kon"]]) if "kon" in cols else np.nan,
                    "multichain": (k[cols["sequence2"]].notna()
                                   if "sequence2" in cols else False),
                })
                ki_parts.append(out)

        if "ic50" in cols:
            c = chunk[chunk[cols["ic50"]].notna()]
            if len(c):
                ic50_parts.append(pd.DataFrame({
                    "IC50_nM": numeric(c[cols["ic50"]]),
                    "T_C": numeric(c[cols["temp"]]) if "temp" in cols else np.nan,
                    "pH": numeric(c[cols["ph"]]) if "ph" in cols else np.nan,
                    "km": numeric(c[cols["km"]]) if "km" in cols else np.nan,
                    "substrate_conc": (numeric(c[cols["substrate_conc"]])
                                       if "substrate_conc" in cols else np.nan),
                }))

    ki = pd.concat(ki_parts, ignore_index=True) if ki_parts else pd.DataFrame()
    ic50 = pd.concat(ic50_parts, ignore_index=True) if ic50_parts else pd.DataFrame()

    report: dict = {
        "source_file": path.name,
        "source_bytes": path.stat().st_size,
        "total_source_rows": int(total_rows),
        "columns_found": {k: v for k, v in cols.items()},
        "columns_missing": missing,
    }

    if ki.empty:
        report["error"] = "no Ki rows parsed"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    raw_ki_rows = len(ki)
    ki = ki[ki["Ki_nM"].notna() & (ki["Ki_nM"] > 0)].copy()
    ki["pKi"] = 9.0 - np.log10(ki["Ki_nM"])

    g = ki.groupby(["smiles", "sequence"], dropna=False)
    n_pairs = int(g.ngroups)
    sizes = g.size()
    nT = g["T_C"].nunique()
    npH = g["pH"].nunique()

    pairs_ge2_T = int((nT >= 2).sum())
    pairs_ge3_T = int((nT >= 3).sum())
    pairs_ge2_pH = int((npH >= 2).sum())

    report.update({
        "ki_rows_with_value": int(raw_ki_rows),
        "ki_rows_usable": int(len(ki)),
        "censored_frac": float(ki["censored"].mean()),
        "has_T": float(ki["T_C"].notna().mean()),
        "has_pH": float(ki["pH"].notna().mean()),
        "has_both": float((ki["T_C"].notna() & ki["pH"].notna()).mean()),
        "unique_pairs": n_pairs,
        "pairs_ge2_records": int((sizes >= 2).sum()),
        "pairs_ge2_distinct_T": pairs_ge2_T,
        "pairs_ge3_distinct_T": pairs_ge3_T,
        "pairs_ge2_distinct_pH": pairs_ge2_pH,
        "frac_pairs_ge2_records": float((sizes >= 2).mean()),
        "frac_pairs_ge2_distinct_T": pairs_ge2_T / n_pairs if n_pairs else 0.0,
        "frac_pairs_ge3_distinct_T": pairs_ge3_T / n_pairs if n_pairs else 0.0,
        "frac_pairs_ge2_distinct_pH": pairs_ge2_pH / n_pairs if n_pairs else 0.0,
        "max_records_per_pair": int(sizes.max()),
        "median_records_per_pair": float(sizes.median()),
        "unique_sequences": int(ki["sequence"].nunique()),
        "unique_ligands": int(ki["smiles"].nunique()),
        "pKi": describe(ki["pKi"]),
        "pKi_outside_1_14_frac": float(((ki.pKi < 1) | (ki.pKi > 14)).mean()),
        "T_C": describe(ki["T_C"]),
        "pH": describe(ki["pH"]),
        "seq_len": describe(ki["sequence"].dropna().str.len()),
        "seqs_over_1022aa_frac": float(
            (ki["sequence"].dropna().str.len() > 1022).mean()),
        # multi-chain targets: stage2 §4 keeps single-chain only for v1
        "n_target_chain_columns": int(cols.get("_n_chain_cols", 0)),
        "multichain_frac": float(ki["multichain"].fillna(False).mean()),
        # binding kinetics - bears on candidate project #1 in the brief
        "has_koff": float(ki["koff"].notna().mean()),
        "has_kon": float(ki["kon"].notna().mean()),
        "rows_with_koff_and_kon": int((ki["koff"].notna() & ki["kon"].notna()).sum()),
        # for the temporal split
        "has_pubdate": float(ki["pubdate"].notna().mean()),
        "unique_targets": int(ki["target"].nunique()),
        "unique_organisms": int(ki["organism"].nunique()),
    })

    if not ic50.empty:
        report["ic50"] = {
            "rows": int(len(ic50)),
            "has_T": float(ic50["T_C"].notna().mean()),
            "has_pH": float(ic50["pH"].notna().mean()),
            "has_Km": float(ic50["km"].notna().mean()) if "km" in ic50 else 0.0,
            "has_substrate_conc": (float(ic50["substrate_conc"].notna().mean())
                                   if "substrate_conc" in ic50 else 0.0),
        }
        both = report["ic50"]["has_Km"] > 0 and report["ic50"]["has_substrate_conc"] > 0
        report["ic50"]["cheng_prusoff_bridge_viable"] = bool(both)

    # --- replicate depth --------------------------------------------------
    # Repeat measurements of the SAME pair at the SAME (T, pH) condition, from
    # different papers. Phase 0b (results/PHASE0B_FINDINGS.md §4) found this is
    # the only lever that works at fixed temperature coverage: 3 replicates
    # lift per-pair dH0 recovery from r=0.65 to r=0.84 at the real noise floor.
    # Restricted to rows where T and pH are both recorded, otherwise every
    # missing-condition row for a pair would collapse into one spurious cell.
    cond = ki[ki["T_C"].notna() & ki["pH"].notna()]
    if len(cond):
        cells = cond.groupby(["smiles", "sequence", "T_C", "pH"], dropna=False).size()
        report["replicate_depth"] = {
            "rows_with_T_and_pH": int(len(cond)),
            "n_condition_cells": int(cells.size),
            "cells_ge2": int((cells >= 2).sum()),
            "cells_ge3": int((cells >= 3).sum()),
            "frac_cells_ge2": float((cells >= 2).mean()),
            "frac_cells_ge3": float((cells >= 3).mean()),
            "median_cell_depth": float(cells.median()),
            "max_cell_depth": int(cells.max()),
            "records_in_cells_ge3": int(cells[cells >= 3].sum()),
        }
    else:
        report["replicate_depth"] = {"rows_with_T_and_pH": 0}

    # --- decision gate (stage2 §3, revised by Phase 0b) -------------------
    frac = report["frac_pairs_ge2_distinct_T"]
    if frac >= 0.05:
        # Branch A (adding dCp) is deliberately NOT offered: Phase 0b showed
        # dCp is unidentifiable at the 0.44-log noise floor at any temperature
        # coverage (r <= 0.24 per-pair, 0.11 with a shared encoder), and a
        # 2-parameter fit matches or beats it on held-out truth.
        branch = "B"
        build = "2-parameter model, dCp = 0 (linear van 't Hoff)"
        if frac > 0.15:
            build += ("  [coverage would have allowed Branch A; retired on the "
                      "Phase 0b dCp identifiability result]")
    else:
        branch, build = "C", ("thermodynamic layer NOT identifiable - predict dG with "
                              "T as an input feature; keep pH layer only")
    # pH layer gate (PHASE0B_FINDINGS §5): the Dixon-Webb layer only helps if
    # the observed pH range brackets the pKa values. Below ~3 units of spread
    # it nearly doubles dG error, so it is off by default.
    ph_desc = report["pH"]
    ph_span = (ph_desc.get("p99", 0.0) - ph_desc.get("p1", 0.0)
               if ph_desc.get("count") else 0.0)
    enable_pH = bool(ph_span >= 3.0)

    report["decision_gate"] = {
        "frac_pairs_ge2_distinct_T": frac,
        "frac_pairs_ge3_distinct_T": report["frac_pairs_ge3_distinct_T"],
        "branch": branch,
        "build": build,
        "multi_T_pairs_available_for_L_multi": pairs_ge2_T,
        "replicate_pairs_available_for_weak_L_multi": int((sizes >= 2).sum()),
        "pH_p1_to_p99_span": float(ph_span),
        "enable_pH_layer": enable_pH,
        "pH_layer_rationale": (
            f"pH p1-p99 span = {ph_span:.2f} units; "
            + (">= 3.0, so the Dixon-Webb layer is worth enabling"
               if enable_pH else
               "< 3.0, so ship v1 WITHOUT the Dixon-Webb layer and keep pH as "
               "a masked feature (PHASE0B_FINDINGS section 5)")
        ),
        "note": ("Branch A retired by results/PHASE0B_FINDINGS.md §3. "
                 "Check replicate_depth.frac_cells_ge3 as well: it drives "
                 "whether dH0/dS0 are separately recoverable at all."),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if keep_parquet is not None:
        keep_parquet.parent.mkdir(parents=True, exist_ok=True)
        try:
            ki.to_parquet(keep_parquet, index=False)
            print(f"  filtered Ki table -> {keep_parquet}")
        except Exception as e:  # pyarrow absent
            alt = keep_parquet.with_suffix(".csv.gz")
            ki.to_csv(alt, index=False, compression="gzip")
            print(f"  parquet unavailable ({e.__class__.__name__}); wrote {alt}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="BindingDB .tsv or .zip")
    ap.add_argument("--out", type=Path, default=Path("data/audit_report.json"))
    ap.add_argument("--keep", type=Path, default=Path("data/processed/ki_raw.parquet"))
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} does not exist.", file=sys.stderr)
        print("Download BindingDB first - see README 'Data' section.", file=sys.stderr)
        return 2

    print(f"Auditing {args.path} ...")
    r = audit(args.path, args.out, args.keep)
    if "error" in r:
        print(f"FAILED: {r['error']}")
        return 1

    print("\n" + "=" * 62)
    print("PHASE 0 AUDIT - the five numbers")
    print("=" * 62)
    for k in ["ki_rows_usable", "censored_frac", "has_T", "has_pH", "has_both",
              "unique_pairs", "pairs_ge2_records", "pairs_ge2_distinct_T",
              "pairs_ge3_distinct_T", "pairs_ge2_distinct_pH",
              "unique_sequences", "unique_ligands"]:
        v = r[k]
        print(f"  {k:26s} {v:,.4f}" if isinstance(v, float) else f"  {k:26s} {v:,}")

    print("  -- incidental coverage --")
    for k in ["has_koff", "has_kon", "rows_with_koff_and_kon", "has_pubdate",
              "multichain_frac", "seqs_over_1022aa_frac", "unique_targets",
              "unique_organisms"]:
        v = r.get(k)
        if v is None:
            continue
        print(f"  {k:26s} {v:,.4f}" if isinstance(v, float) else f"  {k:26s} {v:,}")

    rd = r.get("replicate_depth", {})
    if rd.get("rows_with_T_and_pH"):
        print("  -- replicate depth (same pair, same T and pH) --")
        for k in ["n_condition_cells", "cells_ge2", "cells_ge3",
                  "frac_cells_ge3", "max_cell_depth"]:
            v = rd[k]
            print(f"  {k:26s} {v:,.4f}" if isinstance(v, float)
                  else f"  {k:26s} {v:,}")

    print("-" * 62)
    dg = r["decision_gate"]
    print(f"  multi-T coverage (>=2 T):  {dg['frac_pairs_ge2_distinct_T']:.2%}")
    print(f"  multi-T coverage (>=3 T):  {dg['frac_pairs_ge3_distinct_T']:.2%}")
    print(f"  BRANCH {dg['branch']}: {dg['build']}")
    print(f"  pH layer: {'ENABLE' if dg['enable_pH_layer'] else 'DISABLE'} "
          f"-- {dg['pH_layer_rationale']}")
    print("=" * 62)
    print(f"\n  report -> {args.out}")
    print("  Record the branch in README.md and do not revisit it without re-auditing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
