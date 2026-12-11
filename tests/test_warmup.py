"""Tests for the two switches that fix gap (g) of docs/FRAMEWORK.md.

Gap (g) is a coupling between the closed-form enzyme intercept table and the
gradient-trained trunk. The table re-solves to its exact optimum at every
refresh; the trunk only takes a step. With the refresh live from epoch 0 the
offsets therefore claim the per-enzyme signal before the trunk can learn it,
and section 5.3 measures the result: the median stopping epoch collapses from
480 with the effect off to 20 at `lam_enz=10`, with HIGHER validation loss, so
it is a stall rather than a metric being gamed. The test rows of the enzyme
splits are then served by a trunk that never trained, with an offset of
exactly zero.

`warmup_enz` holds the table at zero until the trunk has converged, and
suspends the stopping-epoch search over the same window -- without that
second part an epoch chosen during warm-up would restore an offsets-off model
and the "on" arm would be inert while still being labelled on.

`enz_select="zero"` scores validation with the offsets switched off. The
validation sets of both enzyme splits hold essentially none of the held-out
enzyme (0 of 176 rows on `enzyme_holdout`), so a stopping epoch picked on the
table-fed validation loss is picked in a regime the test rows are never in.

These runs are short on purpose: they assert the mechanics of the two
switches, not the accuracy they buy. The accuracy is in section 5.4.
"""

from pathlib import Path

import pytest

import itc_data
from train_itc import train_one

SPLIT = "enzyme_holdout"
RUNG = "A_direct"


@pytest.fixture(scope="module")
def data():
    p = Path(itc_data.ROOT) / "data" / "processed" / "plbd_merged.parquet"
    if not p.exists():
        pytest.skip("plbd_merged.parquet not built")
    return itc_data.load(p, verbose=False)


def fit(data, **kw):
    kw.setdefault("epochs", 40)
    kw.setdefault("enz_effect", True)
    return train_one(data, RUNG, SPLIT, 0, **kw)


def test_the_defaults_are_the_fixed_path(data):
    """Section 5.4 measured the unfixed path as pathological, so it must not
    be what a caller gets by not asking. The 40-epoch run here clamps the
    warm-up, which is why the recorded value is 39 and not 300."""
    r = fit(data)
    assert r["enz"]["warmup_enz"] == 39
    assert r["enz"]["enz_select"] == "zero"


def test_the_pre_fix_path_is_still_reachable(data):
    """Sections 5.2 and 5.3 have to stay reproducible, so the old behaviour
    must still be addressable -- explicitly, by name."""
    r = fit(data, warmup_enz=0, enz_select="table")
    assert r["enz"]["warmup_enz"] == 0
    assert r["enz"]["enz_select"] == "table"
    # the "table" selector minimises the only validation loss it computes,
    # so there is no second number to report
    assert r["enz"]["val_loss_table"] != r["enz"]["val_loss_table"]  # NaN
    # with no warm-up the first refresh is at epoch 0, from an untrained
    # trunk, and the stopping epoch may be chosen there
    assert r["best_epoch"] >= 0


def test_warmup_suspends_the_stopping_epoch_search(data):
    """The guarantee the flag makes: nothing inside the warm-up window can be
    selected, so the restored model always has a refreshed table."""
    r = fit(data, epochs=120, warmup_enz=100)
    assert r["enz"]["warmup_enz"] == 100
    assert r["best_epoch"] >= 100, r["best_epoch"]


def test_warmup_is_clamped_so_a_state_is_always_selected(data):
    """A warm-up longer than the run would select nothing and silently keep
    the final weights with best_epoch = -1."""
    r = fit(data, epochs=30, warmup_enz=10_000)
    assert r["enz"]["warmup_enz"] == 29
    assert r["best_epoch"] == 29


def test_warmup_does_nothing_when_the_effect_is_off(data):
    """There is no table to hold at zero, so the window must not silently
    delay selection for the off arm."""
    r = fit(data, epochs=40, warmup_enz=1000, enz_effect=False)
    assert r["enz_effect"] is False
    assert "enz" not in r
    assert 0 <= r["best_epoch"] <= 39


def test_zero_selector_reports_both_validation_losses(data):
    """`val_loss` is the criterion that was minimised; `val_loss_table` is
    what the other selector would have minimised at the same epoch. They have
    to differ, or the switch is not doing anything."""
    r = fit(data, epochs=60, warmup_enz=40, enz_select="zero")
    assert r["enz"]["enz_select"] == "zero"
    vt = r["enz"]["val_loss_table"]
    assert vt == vt, "table validation loss not recorded"
    assert abs(vt - r["val_loss"]) > 1e-6, (vt, r["val_loss"])


def test_the_two_selectors_can_choose_different_epochs(data):
    """Not a guarantee for every run -- but if they never differed, the
    switch would be cosmetic. Same seed, same everything else."""
    a = fit(data, epochs=200, warmup_enz=100, enz_select="table")
    b = fit(data, epochs=200, warmup_enz=100, enz_select="zero")
    assert (a["best_epoch"], a["val_loss"]) != (b["best_epoch"], b["val_loss"])


def test_unknown_selector_is_rejected(data):
    with pytest.raises(ValueError, match="enz_select"):
        fit(data, epochs=10, enz_select="validation")


# --------------------------------------------------------------------------
# the carved validation enzyme -- gap (h)
# --------------------------------------------------------------------------

VE_SPLITS = ("enzyme_holdout_ve", "enzyme_fewshot_ve")


def test_the_ve_splits_exist(data):
    for s in VE_SPLITS:
        assert s in data.splits, s


def test_validation_enzyme_has_no_rows_in_the_holdout_variant(data):
    """The point of the whole exercise. If a single row of the validation
    enzyme stays in training -- an auxiliary row included, which is the easy
    one to miss -- its intercept is no longer zero and validation stops
    measuring the regime the test rows are in."""
    import numpy as np
    iso = data.df["iso"].to_numpy()
    s = data.splits["enzyme_holdout_ve"]
    tr = np.asarray(s["train"])
    assert int((iso[tr] == itc_data.VAL_ENZYME).sum()) == 0
    va = np.asarray(s["val"])
    assert int((iso[va] == itc_data.VAL_ENZYME).sum()) > 0


def test_validation_enzyme_is_few_shot_in_the_fewshot_variant(data):
    """Mirroring, not copying: there the TEST enzyme keeps a fraction of its
    compounds, so the validation enzyme has to as well, or selection happens
    in the zero-shot regime while the test rows are in the few-shot one."""
    import numpy as np
    iso = data.df["iso"].to_numpy()
    s = data.splits["enzyme_fewshot_ve"]
    tr, va = np.asarray(s["train"]), np.asarray(s["val"])
    n_tr = int((iso[tr] == itc_data.VAL_ENZYME).sum())
    n_va = int((iso[va] == itc_data.VAL_ENZYME).sum())
    assert 0 < n_tr, "the validation enzyme should keep a few training rows"
    assert 0 < n_va, "and still have rows left to validate on"


def test_the_two_held_out_enzymes_never_overlap(data):
    assert itc_data.VAL_ENZYME != itc_data.FEWSHOT_ENZYME


def test_no_compound_pair_straddles_train_and_test_in_the_ve_splits(data):
    integ = itc_data.split_integrity(data.df, data.splits)
    for s in VE_SPLITS:
        assert integ[s] == 0, (s, integ[s])


def test_the_ve_splits_keep_the_same_test_rows(data):
    """The variants change where selection happens, not what is scored, so
    their test sets must be bit-identical to the originals or the numbers are
    not comparable with sections 5.2 to 5.5."""
    import numpy as np
    for a, b in (("enzyme_holdout", "enzyme_holdout_ve"),
                 ("enzyme_fewshot", "enzyme_fewshot_ve")):
        assert np.array_equal(np.asarray(data.splits[a]["test"]),
                              np.asarray(data.splits[b]["test"])), (a, b)


def test_two_enzymes_are_unseen_in_the_holdout_variant(data):
    """End to end, and the assertion that carries the guarantee.

    `shrunk_intercepts` returns exactly 0 for an enzyme with no training rows
    (test_hier.test_unseen_group_gets_exactly_zero), so counting the unseen
    enzymes is the same as checking that both the test enzyme and the
    validation enzyme have a zero intercept. The original split leaves one
    unseen; this variant has to leave two.
    """
    a = train_one(data, "A_direct", "enzyme_holdout", 0, epochs=30,
                  enz_effect=True)["enz"]
    b = train_one(data, "A_direct", "enzyme_holdout_ve", 0, epochs=30,
                  enz_effect=True)["enz"]
    assert a["n_enzymes"] == b["n_enzymes"]
    assert a["n_enzymes"] - a["n_seen_in_train"] == 1
    # >= 2, not == 2: re-carving validation on the smaller eligible set also
    # sweeps up `prot68`, a one-ITC-row HSP 90 with no auxiliary rows, which
    # therefore has no training rows either. Harmless -- its intercept is 0
    # and it contributes one validation row -- but it makes the count 3.
    assert b["n_enzymes"] - b["n_seen_in_train"] >= 2

    # and the two that matter by name, at the data level
    import numpy as np
    from train_itc import enz_codes
    codes, n_all = enz_codes(data)
    iso = data.df["iso"].to_numpy()
    tr = np.asarray(data.splits["enzyme_holdout_ve"]["train"])
    unseen = {iso[codes == c][0]
              for c in set(range(n_all)) - set(codes[tr].tolist())}
    assert itc_data.FEWSHOT_ENZYME in unseen
    assert itc_data.VAL_ENZYME in unseen
