"""Phase 1 - cleaning pipeline. Implements the rules table in stage2 §4.

Design rule: this script never destroys information. Censored values are
flagged, not dropped; imputed conditions carry a mask; the raw table written by
audit.py stays untouched. Every filtering decision is recorded in the returned
summary so it can be reported and reversed.

    | Issue              | Rule                                              |
    | censored (>100)    | flagged, kept (see --drop-censored)               |
    | units              | pKi = 9 - log10(Ki_nM)                            |
    | implausible        | drop pKi outside [1, 14]                          |
    | missing T          | impute 298.15 K, set T_observed = False           |
    | missing pH         | impute 7.4, set pH_observed = False               |
    | duplicates         | same pair + T + pH + source -> median aggregate   |
    | multi-chain        | single-chain only for v1                          |
    | sequence length    | flag > 1022 aa (ESM-2 context), record count       |
    | non-standard resid | map to X                                          |
    | SMILES             | canonicalise with RDKit, strip salts, drop bad    |

RDKit is optional: without it, canonicalisation is skipped and the summary says
so, rather than silently passing raw SMILES off as canonical.

Usage:
    python -I src/preprocess.py data/processed/ki_raw.parquet \
        --out data/processed/ki_clean.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

T0_K = 298.15
DEFAULT_T_C = 25.0
DEFAULT_PH = 7.4
ESM2_CONTEXT = 1022
# pKi agreement below this across distinct publications is value propagation,
# not independent remeasurement (PHASE0B_FINDINGS §11)
PROPAGATION_TOL = 0.01
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")

try:  # optional
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
    HAVE_RDKIT = True
except ImportError:  # pragma: no cover
    HAVE_RDKIT = False


def clean_sequence(s: str) -> str | None:
    """Uppercase, strip whitespace, map non-standard residues to X."""
    if not isinstance(s, str) or not s.strip():
        return None
    s = re.sub(r"\s+", "", s).upper()
    if not s:
        return None
    return "".join(c if c in STANDARD_AA else "X" for c in s)


def canonical_smiles(s: str) -> str | None:
    """Canonicalise and strip salts by keeping the largest fragment."""
    if not isinstance(s, str) or not s.strip():
        return None
    if not HAVE_RDKIT:
        return s.strip()
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:  # salt / co-crystal: keep the largest fragment
        mol = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def preprocess(
    df: pd.DataFrame,
    drop_censored: bool = False,
    pki_lo: float = 1.0,
    pki_hi: float = 14.0,
) -> tuple[pd.DataFrame, dict]:
    n0 = len(df)
    s: dict = {"rows_in": n0, "rdkit_available": HAVE_RDKIT}

    # --- multi-chain: single-chain only for v1 ---------------------------
    if "multichain" in df:
        mc = df["multichain"].fillna(False).astype(bool)
        s["dropped_multichain"] = int(mc.sum())
        df = df[~mc].copy()
    else:
        s["dropped_multichain"] = 0

    # --- censoring -------------------------------------------------------
    df["censored"] = df.get("censored", pd.Series(False, index=df.index)).fillna(False)
    s["censored_rows"] = int(df["censored"].astype(bool).sum())
    s["censored_frac"] = float(df["censored"].astype(bool).mean()) if len(df) else 0.0
    if drop_censored:
        df = df[~df["censored"].astype(bool)].copy()
        s["dropped_censored"] = s["censored_rows"]
    else:
        s["dropped_censored"] = 0

    # --- units: nM -> pKi ------------------------------------------------
    df["Ki_nM"] = pd.to_numeric(df["Ki_nM"], errors="coerce")
    bad = df["Ki_nM"].isna() | (df["Ki_nM"] <= 0)
    s["dropped_nonpositive_Ki"] = int(bad.sum())
    df = df[~bad].copy()
    df["pKi"] = 9.0 - np.log10(df["Ki_nM"])

    # --- implausible values ----------------------------------------------
    out_of_range = (df["pKi"] < pki_lo) | (df["pKi"] > pki_hi)
    s["dropped_pKi_out_of_range"] = int(out_of_range.sum())
    df = df[~out_of_range].copy()

    # --- conditions: impute AND mask, never silently -----------------------
    # Coerce to float64 first: pandas 3 refuses to write a float into an
    # int64 column, which an all-integer pH or temperature column would be.
    for c in ("T_C", "pH"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce").astype("float64")
    df["T_observed"] = df["T_C"].notna()
    df["pH_observed"] = df["pH"].notna()
    s["T_observed_frac"] = float(df["T_observed"].mean()) if len(df) else 0.0
    s["pH_observed_frac"] = float(df["pH_observed"].mean()) if len(df) else 0.0
    df["T_C"] = df["T_C"].fillna(DEFAULT_T_C)
    df["pH"] = df["pH"].fillna(DEFAULT_PH)
    df["T_K"] = df["T_C"] + 273.15

    # implausible conditions -> treat as unobserved rather than trusting them
    bad_T = (df["T_K"] < 253.15) | (df["T_K"] > 373.15)
    bad_pH = (df["pH"] < 0) | (df["pH"] > 14)
    s["implausible_T_reset"] = int(bad_T.sum())
    s["implausible_pH_reset"] = int(bad_pH.sum())
    # assigned column by column: a mixed float/bool row assignment is fragile
    df.loc[bad_T, "T_K"] = T0_K
    df.loc[bad_T, "T_observed"] = False
    df.loc[bad_pH, "pH"] = DEFAULT_PH
    df.loc[bad_pH, "pH_observed"] = False

    # --- sequences --------------------------------------------------------
    df["sequence"] = df["sequence"].map(clean_sequence)
    missing_seq = df["sequence"].isna()
    s["dropped_missing_sequence"] = int(missing_seq.sum())
    df = df[~missing_seq].copy()
    df["seq_len"] = df["sequence"].str.len()
    df["seq_over_context"] = df["seq_len"] > ESM2_CONTEXT
    s["seqs_over_esm2_context"] = int(df["seq_over_context"].sum())
    s["seqs_over_esm2_context_frac"] = float(df["seq_over_context"].mean())

    # --- SMILES -----------------------------------------------------------
    df["smiles"] = df["smiles"].map(canonical_smiles)
    bad_smi = df["smiles"].isna()
    s["dropped_unparseable_smiles"] = int(bad_smi.sum())
    df = df[~bad_smi].copy()

    # --- deduplicate: same pair + T + pH + source + PUBLICATION -> median --
    #
    # The publication identifier is load-bearing. stage2 §4 says to merge on
    # "same pair + same T + same pH + same source", but when T and pH are
    # missing they are imputed to identical values, so that key silently
    # merges independent measurements from DIFFERENT papers into one median.
    # That is precisely the error experiment-plan §1 criticises CatPred for
    # ("deduplicated to one value per pair, which destroyed whatever replicate
    # structure BRENDA had"), and PHASE0B_FINDINGS §4 shows replicate depth is
    # the strongest lever we have. Two papers measuring the same pair are
    # replicates, not duplicates.
    #
    # Rows with no usable publication id are given a unique sentinel, so the
    # default is to preserve them rather than merge on missing metadata.
    before = len(df)
    keys = ["smiles", "sequence", "T_K", "pH"]
    if "source" in df:
        keys.append("source")

    pub_col = next((c for c in ("doi", "pmid") if c in df), None)
    if pub_col is not None:
        pub = df[pub_col].astype("string").str.strip()
        unusable = pub.isna() | pub.eq("") | pub.str.lower().isin(["nan", "none"])
        pub = pub.mask(unusable, pd.Series(
            [f"__unidentified_{i}" for i in range(len(df))], index=df.index,
            dtype="string"))
        df["_pub"] = pub
        keys.append("_pub")
        s["rows_without_publication_id"] = int(unusable.sum())

    agg = {"pKi": "median", "Ki_nM": "median",
           "censored": "any", "T_observed": "any", "pH_observed": "any",
           "seq_len": "first", "seq_over_context": "first"}
    for extra in ("doi", "pmid", "pubdate", "target", "organism", "censor_op"):
        if extra in df and extra not in keys:
            agg[extra] = "first"
    df = df.groupby(keys, dropna=False, as_index=False).agg(agg)
    df = df.drop(columns=["_pub"], errors="ignore")
    s["rows_merged_by_dedup"] = int(before - len(df))

    # --- pair ids and the L_multi mask ------------------------------------
    df["pair_id"] = df.groupby(["smiles", "sequence"], dropna=False).ngroup()

    # Distinct conditions must be counted over OBSERVED values only. Counting
    # the imputed column instead inflates this badly: a pair with one record at
    # 30 C and one with no temperature (imputed to 25 C) looks like two
    # temperatures, and L_multi would then be told to fit one parameter set to
    # a fabricated default. On the full export that bug reported 4,594
    # multi-condition pairs where only ~600 exist.
    df["_T_obs"] = df["T_K"].where(df["T_observed"].astype(bool))
    df["_pH_obs"] = df["pH"].where(df["pH_observed"].astype(bool))
    g = df.groupby("pair_id")
    n_T = g["_T_obs"].transform("nunique")  # nunique skips NaN
    n_pH = g["_pH_obs"].transform("nunique")
    n_rec = g["pKi"].transform("size")
    # L_multi applies to pairs resolved at >= 2 distinct *measured* conditions;
    # the weak form (plain replicates) is tracked separately.
    df["multi_mask"] = ((n_T >= 2) | (n_pH >= 2)).astype(float)
    df["replicate_mask"] = (n_rec >= 2).astype(float)
    df = df.drop(columns=["_T_obs", "_pH_obs"])

    # --- value propagation (PHASE0B_FINDINGS §11) -------------------------
    # 46% of pairs appearing in >=2 publications report pKi identical to seven
    # decimal places: one measurement reached via two references, not two
    # measurements. Flagged so the sigma-head is not rewarded for predicting
    # near-zero noise on pairs that only look consistent, and so calibration
    # targets are drawn from genuine remeasurements.
    if "doi" in df:
        withdoi = df[df["doi"].notna()]
        if len(withdoi):
            per_pub = withdoi.groupby(["pair_id", "doi"])["pKi"].median()
            spread = per_pub.groupby("pair_id").agg(lambda x: x.max() - x.min())
            npub = withdoi.groupby("pair_id")["doi"].nunique()
            df["n_publications"] = (df["pair_id"].map(npub)
                                    .fillna(0).astype(int))
            prop = (npub >= 2) & (spread <= PROPAGATION_TOL)
            df["value_propagated"] = (df["pair_id"].map(prop)
                                      .fillna(False).astype(bool))
        else:
            df["n_publications"] = 0
            df["value_propagated"] = False
        df["genuine_replicate"] = ((df["n_publications"] >= 2)
                                   & ~df["value_propagated"])
        s["pairs_ge2_publications"] = int(
            (df.groupby("pair_id")["n_publications"].first() >= 2).sum())
        s["pairs_value_propagated"] = int(
            df.groupby("pair_id")["value_propagated"].first().sum())
        s["pairs_genuine_replicate"] = int(
            df.groupby("pair_id")["genuine_replicate"].first().sum())

    # --- censoring direction, in pKi space, for a Tobit likelihood --------
    # In Ki (nM): ">" means the true Ki is larger, so pKi_true <= reported.
    # The direction therefore FLIPS on conversion to pKi.
    #   -1 : pKi is an upper bound (true value lies below)
    #   +1 : pKi is a lower bound (true value lies above)
    #    0 : uncensored (includes "~", which marks approximation, not a bound)
    if "censor_op" in df:
        op = df["censor_op"].fillna("").astype(str)
        df["censor_dir"] = np.select([op.eq(">"), op.eq("<")], [-1, 1], default=0
                                     ).astype(int)
        s["censored_upper_bound_rows"] = int((df["censor_dir"] == -1).sum())
        s["censored_lower_bound_rows"] = int((df["censor_dir"] == 1).sum())
    else:
        df["censor_dir"] = 0

    s.update({
        "rows_out": int(len(df)),
        "unique_pairs": int(df["pair_id"].nunique()),
        "unique_sequences": int(df["sequence"].nunique()),
        "unique_ligands": int(df["smiles"].nunique()),
        "rows_in_multi_condition_pairs": int(df["multi_mask"].sum()),
        "rows_in_replicate_pairs": int(df["replicate_mask"].sum()),
        "pairs_multi_condition": int(
            df.loc[df.multi_mask > 0, "pair_id"].nunique()),
        "pKi_mean": float(df["pKi"].mean()),
        "pKi_std": float(df["pKi"].std()),
        "retention_frac": float(len(df) / n0) if n0 else 0.0,
    })
    return df, s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, help="parquet or csv.gz written by audit.py")
    ap.add_argument("--out", type=Path, default=Path("data/processed/ki_clean.parquet"))
    ap.add_argument("--summary", type=Path,
                    default=Path("data/processed/preprocess_summary.json"))
    ap.add_argument("--drop-censored", action="store_true",
                    help="drop censored rows instead of flagging them")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} does not exist. Run src/audit.py first.",
              file=sys.stderr)
        return 2
    if not HAVE_RDKIT:
        print("WARNING: RDKit not installed - SMILES will NOT be canonicalised "
              "or salt-stripped. Install it before trusting ligand identity:\n"
              "    pip install rdkit\n")

    df = (pd.read_parquet(args.path) if args.path.suffix == ".parquet"
          else pd.read_csv(args.path))
    clean, summary = preprocess(df, drop_censored=args.drop_censored)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(args.out, index=False)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 60)
    print("PREPROCESS SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:34s} {v:,.4f}" if isinstance(v, float)
              else f"  {k:34s} {v}")
    print("=" * 60)
    print(f"  clean table -> {args.out}")
    print(f"  summary     -> {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
