#!/usr/bin/env python
"""Carbonic-anhydrase-only Ki table, with splits that this subset can support.

Why restrict at all: the framework's protonation linkage term is built on a
zinc-bound water (pKa_Zn, dHa_Zn). Off a metalloenzyme that term is undefined,
so the pan-enzyme Ki model in results/ladder_random.json cannot ever use it.
Within carbonic anhydrase it is at least meaningful, and the family carries
48,484 of BindingDB's cleaned Ki rows -- 4.7x our whole PLBD table.

Which splits survive here, measured rather than assumed:

  random        yes, pair-grouped
  cold_iso      yes, and it is the point: hold out a whole isozyme
  fewshot_iso   yes: cold_iso plus a compound-grouped 40% of CA IX in train
  scaffold      yes, reusing the Murcko scaffold already in ki_splits
  temperature   NO. 1,560 rows carry T, and outside 20-30 C there are 78
                of them (64 at 4 C, 14 at 37 C). Not a test set.
  pH            NO. 2,065 rows carry pH, and 1,831 of those are 7.4 or 7.5.

The hard rule from stage2-ki-bindingdb-plan.md section 4 holds throughout:
every row of a (sequence, SMILES) pair lands in ONE fold.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")

TEST_ISO = "CA IX"        # the project's target enzyme
VAL_ISO = "CA XII"        # carved validation isozyme, as in the _ve splits
FEWSHOT_FRAC = 0.40      # itc_data.FEWSHOT_TRAIN_FRAC
SEED = 0


def group_split(df: pd.DataFrame, key: str, rng: np.random.Generator,
                frac=(0.8, 0.1, 0.1)) -> pd.Series:
    """Assign train/val/test by whole groups of `key`."""
    groups = df[key].dropna().unique()
    rng.shuffle(groups)
    n = len(groups)
    a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
    lab = {}
    for g in groups[:a]:
        lab[g] = "train"
    for g in groups[a:b]:
        lab[g] = "val"
    for g in groups[b:]:
        lab[g] = "test"
    return df[key].map(lab)


def main() -> int:
    rng = np.random.default_rng(SEED)
    d = pd.read_parquet(ROOT / "data/processed/ki_splits.parquet")
    m = pd.read_parquet(ROOT / "results/ca_sequence_map.parquet")
    by_seq = dict(zip(m.loc[m.assigned, "sequence"], m.loc[m.assigned, "isozyme"]))

    is_ca = (d.target.fillna("").str.lower().str.contains("carbonic anhydrase")
             | d.sequence.isin(by_seq))
    ca = d[is_ca].copy()
    ca["isozyme"] = ca.sequence.map(by_seq)
    print(f"  CA Ki rows {len(ca):,}  pairs {ca.pair_key.nunique():,}  "
          f"ligands {ca.smiles.nunique():,}  sequences {ca.sequence.nunique()}")
    print(f"  pKi mean {ca.pKi.mean():.3f} sd {ca.pKi.std():.3f}  "
          f"censored {100 * ca.censored.mean():.1f}%")

    # ---- random, pair-grouped
    ca["split_random"] = group_split(ca, "pair_key", rng)

    # ---- scaffold, reusing the Murcko scaffold column
    ca["split_scaffold"] = group_split(ca, "scaffold", rng)

    # ---- cold isozyme: the target out entirely, a second one as validation.
    # Rows whose sequence did not map to one of our isozymes are DROPPED from
    # this split, not parked in training: several are non-human carbonic
    # anhydrases, and a rodent CA IX sitting in training would leak the very
    # thing the split holds out.
    iso = ca.isozyme
    cold = pd.Series(pd.NA, index=ca.index, dtype="object")
    cold[iso.notna() & (iso != TEST_ISO) & (iso != VAL_ISO)] = "train"
    cold[iso.eq(VAL_ISO)] = "val"
    cold[iso.eq(TEST_ISO)] = "test"
    ca["split_cold_iso"] = cold

    # ---- few-shot isozyme: as cold_iso, except CA IX keeps a COMPOUND-grouped
    # 40% of its ligands in training, the same fraction and the same grouping
    # rule itc_data.enzyme_rules uses for the PLBD few-shot splits. Grouping on
    # the ligand is what stops a compound appearing on CA IX in both folds; the
    # same compound measured on OTHER isozymes stays in training on purpose,
    # since that is the transfer being tested.
    # THE VALIDATION ISOZYME IS HELD OUT THE SAME WAY THE TARGET IS. src/loeo.py
    # states the rule and the reason: "a penalty chosen on a zero intercept is
    # not the penalty a fitted one wants". Carving CA XII out entirely, as
    # split_cold_iso does, leaves its offset at exactly 0 while the target's is
    # fitted, so validation then measures a regime the model will never be used
    # in and penalises the enzyme effect by construction. Measured: with CA XII
    # fully held out, validation loss ROSE monotonically from epoch 3 once the
    # offsets switched on (1.86 -> 2.27) while training loss fell, and epoch
    # selection returned a pre-offset model.
    def keep_frac(mask, rng_offset):
        ligs = ca.loc[mask, "smiles"].dropna().unique().copy()
        np.random.default_rng(SEED + rng_offset).shuffle(ligs)
        n = int(round(FEWSHOT_FRAC * len(ligs)))
        return set(ligs[:n]), n, len(ligs)

    fs = pd.Series(pd.NA, index=ca.index, dtype="object")
    tgt, vl = iso.eq(TEST_ISO), iso.eq(VAL_ISO)
    fs[iso.notna() & ~tgt & ~vl] = "train"
    t_keep, t_n, t_tot = keep_frac(tgt, 11)
    v_keep, v_n, v_tot = keep_frac(vl, 23)
    fs[tgt & ca.smiles.isin(t_keep)] = "train"
    fs[tgt & ~ca.smiles.isin(t_keep)] = "test"
    fs[vl & ca.smiles.isin(v_keep)] = "train"
    fs[vl & ~ca.smiles.isin(v_keep)] = "val"
    ca["split_fewshot_iso"] = fs
    print(f"  few-shot: {TEST_ISO} keeps {t_n}/{t_tot} ligands "
          f"({int((tgt & ca.smiles.isin(t_keep)).sum())} rows) in train; "
          f"{VAL_ISO} keeps {v_n}/{v_tot} "
          f"({int((vl & ca.smiles.isin(v_keep)).sum())} rows), same treatment")

    summary = dict(rows=int(len(ca)), pairs=int(ca.pair_key.nunique()),
                   ligands=int(ca.smiles.nunique()),
                   sequences=int(ca.sequence.nunique()),
                   pKi_mean=float(ca.pKi.mean()), pKi_sd=float(ca.pKi.std()),
                   censored_frac=float(ca.censored.mean()),
                   rows_with_T=int(ca.T_observed.sum()),
                   rows_with_pH=int(ca.pH_observed.sum()),
                   by_isozyme=ca.isozyme.value_counts(dropna=False)
                   .rename(index=str).to_dict(),
                   test_isozyme=TEST_ISO, val_isozyme=VAL_ISO,
                   fewshot_frac=FEWSHOT_FRAC, seed=SEED)

    for c in ("split_random", "split_scaffold", "split_cold_iso",
              "split_fewshot_iso"):
        vc = ca[c].value_counts(dropna=False).rename(index=str).to_dict()
        summary[c] = vc
        print(f"  {c:<18} {vc}")
        # leakage check: no pair may straddle folds
        g = ca.dropna(subset=[c]).groupby("pair_key")[c].nunique()
        straddle = int((g > 1).sum())
        summary[c + "_straddling_pairs"] = straddle
        if straddle:
            print(f"    !! {straddle} pairs straddle folds in {c}")

    out = ROOT / "data/processed/ca_ki_splits.parquet"
    ca.to_parquet(out, index=False)
    (ROOT / "results/ca_ki_summary.json").write_text(
        json.dumps(summary, indent=1), encoding="utf-8")
    print(f"  wrote {out} and results/ca_ki_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
