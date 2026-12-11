"""Tests for the five splits.

The load-bearing property is that a (sequence, SMILES) pair never straddles
folds in the random / cold-target / scaffold splits - otherwise the replicate
structure L_multi depends on leaks across the boundary
(stage2 §4, PHASE0B_FINDINGS §4 and §8).
"""

import pandas as pd
import pytest

from splits import HAVE_RDKIT, build, enforce_pair_integrity

# two scaffolds: benzene-ring amides vs a pyridine series
LIGANDS = ["c1ccccc1C(=O)N", "c1ccccc1C(=O)NC", "c1ccncc1C(=O)N", "c1ccncc1C(=O)NC"]
SEQS = ["MKV" + "A" * 20, "MKW" + "C" * 20, "MKY" + "D" * 20, "MKF" + "E" * 20]


def make(n_per_pair=3):
    rows = []
    for si, seq in enumerate(SEQS):
        for li, lig in enumerate(LIGANDS):
            for k in range(n_per_pair):
                rows.append({
                    "smiles": lig, "sequence": seq, "pKi": 6.0 + 0.1 * k,
                    "T_K": [298.15, 313.15, 288.15][k],
                    "pH": [7.0, 8.5, 6.0][k],
                    "T_observed": True, "pH_observed": True,
                })
    return pd.DataFrame(rows)


def test_pair_never_straddles_folds():
    res = build(make(), seed=0)
    df = res["frame"]
    for col in ["split_random", "split_cold_target"]:
        counts = df.groupby("pair_key")[col].nunique()
        assert (counts == 1).all(), f"{col} split a pair across folds"


def test_enforce_pair_integrity_raises_on_violation():
    df = make(n_per_pair=2)
    df["pair_key"] = df["smiles"] + "||" + df["sequence"]
    df["bad"] = ["train", "test"] * (len(df) // 2)
    with pytest.raises(AssertionError, match="straddle folds"):
        enforce_pair_integrity(df, "bad")


def test_cold_target_holds_out_whole_sequences():
    res = build(make(), seed=0)
    df = res["frame"]
    per_seq = df.groupby("sequence")["split_cold_target"].nunique()
    assert (per_seq == 1).all(), "a sequence appeared in more than one fold"


@pytest.mark.skipif(not HAVE_RDKIT, reason="needs rdkit")
def test_scaffold_split_groups_by_murcko():
    res = build(make(), seed=0)
    df = res["frame"]
    # the four ligands reduce to two Murcko scaffolds
    assert df["scaffold"].nunique() == 2
    per_scaffold = df.groupby("scaffold")["split_scaffold"].nunique()
    assert (per_scaffold == 1).all()


def test_temperature_split_uses_window_and_excludes_unobserved():
    df = make()
    df.loc[df.index[:4], "T_observed"] = False
    res = build(df, seed=0)
    out = res["frame"]

    # unobserved rows are excluded, never silently trained on
    assert out.loc[out.index[:4], "split_temperature"].isna().all()

    obs = out[out["T_observed"].astype(bool)]
    train = obs[obs["split_temperature"] == "train"]
    test = obs[obs["split_temperature"] == "test"]
    assert train["T_K"].between(293.15, 303.15).all()
    assert not test["T_K"].between(293.15, 303.15).any()


def test_ph_split_uses_window():
    res = build(make(), seed=0)
    out = res["frame"]
    obs = out[out["pH_observed"].astype(bool)]
    train = obs[obs["split_pH"] == "train"]
    test = obs[obs["split_pH"] == "test"]
    assert train["pH"].between(6.5, 7.5).all()
    assert not test["pH"].between(6.5, 7.5).any()


def test_condition_splits_may_straddle_pairs_by_design():
    """A pair measured at 25 C and 40 C must appear in both train and test for
    the temperature-extrapolation split - that is the whole point of it."""
    res = build(make(), seed=0)
    df = res["frame"]
    counts = df[df["split_temperature"].notna()].groupby("pair_key")[
        "split_temperature"].nunique()
    assert (counts > 1).any(), "no pair spans the temperature boundary"


def test_summary_reports_every_split():
    res = build(make(), seed=0)
    s = res["summary"]
    for c in ["split_random", "split_cold_target", "split_temperature", "split_pH"]:
        assert c in s
        assert "excluded" in s[c]
    assert s["pairs"] == len(SEQS) * len(LIGANDS)
