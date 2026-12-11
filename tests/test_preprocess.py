"""Tests for the Phase 1 cleaning pipeline.

The headline test is `test_replicates_from_different_papers_survive_dedup`.
Merging on "pair + T + pH + source" alone destroys replicate structure whenever
T and pH are missing (they get imputed to identical values), which is the exact
failure experiment-plan §1 attributes to CatPred-DB and which
PHASE0B_FINDINGS §4 shows is the most costly thing we could get wrong.
"""

import numpy as np
import pandas as pd
import pytest

from preprocess import DEFAULT_PH, ESM2_CONTEXT, preprocess

SEQ = "MKVAAAAAAA"


def row(smiles="CCO", sequence=SEQ, ki=1.0, t=None, ph=None,
        doi=None, source="ChEMBL", censored=False, multichain=False):
    return {"smiles": smiles, "sequence": sequence, "Ki_nM": ki,
            "T_C": t, "pH": ph, "doi": doi, "source": source,
            "censored": censored, "multichain": multichain}


def frame(rows):
    return pd.DataFrame(rows)


def test_replicates_from_different_papers_survive_dedup():
    """Same pair, no conditions recorded, two different papers -> 2 rows."""
    df = frame([
        row(ki=1.0, doi="10.1000/a"),
        row(ki=3.0, doi="10.1000/b"),
    ])
    clean, s = preprocess(df)
    assert len(clean) == 2, "independent replicates were merged"
    assert s["rows_merged_by_dedup"] == 0
    # and they must be recognised as a replicate pair for L_multi
    assert clean["replicate_mask"].sum() == 2


def test_true_duplicates_from_one_paper_are_merged():
    """Same pair, same condition, same paper -> one median row."""
    df = frame([
        row(ki=1.0, t=25, ph=7.4, doi="10.1000/a"),
        row(ki=3.0, t=25, ph=7.4, doi="10.1000/a"),
    ])
    clean, s = preprocess(df)
    assert len(clean) == 1
    assert s["rows_merged_by_dedup"] == 1
    # pKi of 1 nM is 9.0, of 3 nM is ~8.52; median of the two pKi values
    assert clean["pKi"].iloc[0] == pytest.approx((9.0 + (9 - np.log10(3))) / 2)


def test_rows_without_publication_id_are_preserved():
    df = frame([row(ki=1.0, doi=None), row(ki=5.0, doi=None)])
    clean, s = preprocess(df)
    assert len(clean) == 2
    assert s["rows_without_publication_id"] == 2


def test_distinct_conditions_are_never_merged():
    df = frame([
        row(ki=1.0, t=20, ph=7.4, doi="10.1000/a"),
        row(ki=2.0, t=30, ph=7.4, doi="10.1000/a"),
        row(ki=4.0, t=30, ph=6.0, doi="10.1000/a"),
    ])
    clean, _ = preprocess(df)
    assert len(clean) == 3
    # >=2 distinct T and >=2 distinct pH -> all rows carry the L_multi mask
    assert clean["multi_mask"].sum() == 3


def test_multi_mask_ignores_imputed_conditions():
    """A pair with one measured temperature and one missing one is NOT a
    multi-condition pair. Counting distinct values after imputation inflated
    this from ~600 to 4,594 pairs on the full export, and would have told
    L_multi to fit a parameter set to a fabricated 25 C default."""
    df = frame([
        row(ki=1.0, t=30, ph=None, doi="a"),   # temperature measured
        row(ki=2.0, t=None, ph=None, doi="b"),  # temperature imputed to 25
    ])
    clean, _ = preprocess(df)
    assert len(clean) == 2
    assert clean["multi_mask"].sum() == 0, "imputed condition counted as real"
    # it is still a replicate pair, which is what actually supervises here
    assert clean["replicate_mask"].sum() == 2


def test_multi_mask_set_for_two_measured_temperatures():
    df = frame([
        row(ki=1.0, t=20, ph=None, doi="a"),
        row(ki=2.0, t=35, ph=None, doi="b"),
    ])
    clean, _ = preprocess(df)
    assert clean["multi_mask"].sum() == 2


def test_multi_mask_set_for_two_measured_pH():
    df = frame([
        row(ki=1.0, t=None, ph=6.0, doi="a"),
        row(ki=2.0, t=None, ph=8.0, doi="b"),
    ])
    clean, _ = preprocess(df)
    assert clean["multi_mask"].sum() == 2


def test_pki_conversion_and_range_filter():
    df = frame([
        row(ki=1.0, doi="a"),        # pKi 9
        row(ki=1e9, doi="b"),        # pKi 0 -> out of [1, 14]
        row(ki=1e-6, doi="c"),       # pKi 15 -> out of range
    ])
    clean, s = preprocess(df)
    assert s["dropped_pKi_out_of_range"] == 2
    assert clean["pKi"].iloc[0] == pytest.approx(9.0)


def test_imputation_sets_mask_flags():
    df = frame([row(doi="a", t=None, ph=None), row(doi="b", t=30, ph=6.5)])
    clean, s = preprocess(df)
    assert s["T_observed_frac"] == pytest.approx(0.5)
    assert s["pH_observed_frac"] == pytest.approx(0.5)
    imputed = clean[~clean["T_observed"]]
    assert len(imputed) == 1
    assert imputed["pH"].iloc[0] == pytest.approx(DEFAULT_PH)


def test_implausible_conditions_are_reset_and_unmasked():
    df = frame([row(doi="a", t=5000, ph=99)])
    clean, s = preprocess(df)
    assert s["implausible_T_reset"] == 1
    assert s["implausible_pH_reset"] == 1
    assert clean["T_observed"].iloc[0] == False  # noqa: E712
    assert clean["pH_observed"].iloc[0] == False  # noqa: E712


def test_censored_flagged_by_default_dropped_on_request():
    df = frame([row(ki=1.0, doi="a", censored=True), row(ki=2.0, doi="b")])
    clean, s = preprocess(df)
    assert len(clean) == 2 and s["dropped_censored"] == 0
    assert s["censored_frac"] == pytest.approx(0.5)

    clean2, s2 = preprocess(frame([
        row(ki=1.0, doi="a", censored=True), row(ki=2.0, doi="b")]),
        drop_censored=True)
    assert len(clean2) == 1 and s2["dropped_censored"] == 1


def test_multichain_rows_dropped():
    df = frame([row(doi="a", multichain=True), row(doi="b", multichain=False)])
    clean, s = preprocess(df)
    assert s["dropped_multichain"] == 1
    assert len(clean) == 1


def test_nonstandard_residues_mapped_to_X():
    df = frame([row(doi="a", sequence="MKVBZJU")])
    clean, _ = preprocess(df)
    assert clean["sequence"].iloc[0] == "MKVXXXX"


def test_long_sequences_flagged_not_dropped():
    long_seq = "M" + "A" * (ESM2_CONTEXT + 10)
    df = frame([row(doi="a", sequence=long_seq)])
    clean, s = preprocess(df)
    assert s["seqs_over_esm2_context"] == 1
    assert len(clean) == 1, "long sequences must be flagged, not dropped"
    assert clean["seq_over_context"].iloc[0]


def test_nonpositive_ki_dropped():
    df = frame([row(ki=0.0, doi="a"), row(ki=-5.0, doi="b"), row(ki=1.0, doi="c")])
    clean, s = preprocess(df)
    assert s["dropped_nonpositive_Ki"] == 2
    assert len(clean) == 1
