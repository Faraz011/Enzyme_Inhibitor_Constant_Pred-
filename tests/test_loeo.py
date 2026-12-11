"""Tests for the leave-one-enzyme-out selection cells of section 5.7.

A LOEO cell exists to choose `lam_enz` without reading a test label, so its
construction is the only thing standing between the protocol and selection
on the test set. Three properties carry that:

  * the real target leaves training in every donor cell, so the model whose
    penalty is being chosen has never seen CA IX;
  * the test rows are the donor's and nothing else, so no CA IX label is
    ever scored;
  * the donor is held out the same WAY the target is -- entirely in the
    holdout family, 40% of compounds kept in the few-shot family -- because
    a penalty chosen against a zero intercept is not the one a fitted
    intercept wants.

These are asserted on the real frame rather than a fixture, since the whole
question is whether the cells line up with the ten splits `make_splits`
already defines.
"""

from pathlib import Path

import numpy as np
import pytest

import itc_data
import loeo as loeo_src

import sys
sys.path.insert(0, str(Path(itc_data.ROOT) / "experiments"))
import loeo_select as loeo        # noqa: E402

TARGET = itc_data.FEWSHOT_ENZYME


@pytest.fixture(scope="module")
def data():
    p = Path(itc_data.ROOT) / "data" / "processed" / "plbd_merged.parquet"
    if not p.exists():
        pytest.skip("plbd_merged.parquet not built")
    return itc_data.load(p, verbose=False)


@pytest.fixture(scope="module")
def iso(data):
    return data.df["iso"].to_numpy()


@pytest.fixture(scope="module")
def is_itc(data):
    return (data.df.technique.to_numpy() == "ITC")


# --- the extracted helpers still build the shipped splits ----------------

def test_enzyme_rules_reproduces_the_shipped_enzyme_splits(data):
    r = itc_data.enzyme_rules(data.df, TARGET, 0)
    for key, name in (("holdout", "enzyme_holdout"),
                      ("fewshot", "enzyme_fewshot")):
        shipped = np.asarray(data.splits[name]["test"])
        rebuilt = itc_data.assemble_split(data.df, r[key], 0)["test"]
        assert np.array_equal(rebuilt, shipped), name


def test_assemble_split_reproduces_the_shipped_ve_variants(data):
    r = itc_data.enzyme_rules(data.df, TARGET, 0)
    rv = itc_data.enzyme_rules(data.df, itc_data.VAL_ENZYME, 0, rng_offset=13)
    for key, name in (("holdout", "enzyme_holdout_ve"),
                      ("fewshot", "enzyme_fewshot_ve")):
        got = itc_data.assemble_split(data.df, r[key], 0, rv[key])
        for part in ("train", "val", "test"):
            assert np.array_equal(got[part],
                                  np.asarray(data.splits[name][part])), \
                f"{name}/{part}"


def test_enzyme_rules_rejects_an_enzyme_with_no_rows(data):
    with pytest.raises(KeyError):
        itc_data.enzyme_rules(data.df, "not an enzyme", 0)


def test_the_fewshot_rule_keeps_a_compound_grouped_fraction(data, is_itc):
    for target in (TARGET,) + loeo.DONORS:
        r = itc_data.enzyme_rules(data.df, target, 0,
                                  rng_offset=loeo.DONOR_RNG_OFFSET)
        cmpd = data.df.cmpd_id.astype(str).to_numpy()
        kept = set(cmpd[r["holdout"] & ~r["fewshot"] & is_itc])
        held = set(cmpd[r["fewshot"] & is_itc])
        assert not (kept & held), f"{target}: a compound is on both sides"
        frac = len(kept) / r["n_compounds"]
        assert abs(frac - itc_data.FEWSHOT_TRAIN_FRAC) < 0.02, target


# --- register_split, which stats_for needs ------------------------------

def test_register_split_supplies_the_stats_that_stats_for_demands(data):
    name = "unit|register"
    with pytest.raises(KeyError):
        data.stats_for(name)
    rule = data.df["iso"].to_numpy() == "CA I"
    itc_data.register_split(data, name, rule, 0)
    st = data.stats_for(name)
    assert set(st) == {"pkd_mean", "pkd_sd", "dh_mean", "dh_sd"}
    assert np.isfinite(list(st.values())).all()
    del data.splits[name], data.stats_by_split[name]


def test_registered_stats_come_from_itc_train_rows_only(data, is_itc):
    name = "unit|stats"
    rule = data.df["iso"].to_numpy() == "CA I"
    itc_data.register_split(data, name, rule, 0)
    tr = np.asarray(data.splits[name]["train"])
    y = data.df.pKd_obs.to_numpy(np.float64, na_value=np.nan)
    want = np.nanmean(y[tr & is_itc])
    assert data.stats_for(name)["pkd_mean"] == pytest.approx(want)
    # the aux rows carry a +0.301 offset, so including them would move it
    both = np.nanmean(y[tr])
    assert abs(both - want) > 1e-6
    del data.splits[name], data.stats_by_split[name]


def test_register_split_test_override_replaces_the_rules_test_rows(data,
                                                                  iso):
    name = "unit|override"
    rule = (iso == "CA I") | (iso == "CA VI")
    itc_data.register_split(data, name, rule, 0, test=(iso == "CA VI"))
    te = np.asarray(data.splits[name]["test"])
    assert (te & (iso != "CA VI")).sum() == 0
    # and the override does not put the other held-out enzyme back in train
    tr = np.asarray(data.splits[name]["train"])
    assert (tr & (iso == "CA I")).sum() == 0
    del data.splits[name], data.stats_by_split[name]


# --- the donor cells ----------------------------------------------------

@pytest.mark.parametrize("family", sorted(loeo.FAMILIES))
@pytest.mark.parametrize("donor", loeo.DONORS)
def test_the_target_never_reaches_a_donor_cells_test_rows(data, iso, is_itc,
                                                          family, donor):
    name = loeo.donor_cell(data, family, donor, 0)
    s = data.splits[name]
    te = np.asarray(s["test"])
    assert te.sum() > 0
    assert (te & (iso != donor)).sum() == 0, "test must be donor-only"
    assert (te & ~is_itc).sum() == 0, "test must be ITC-only"
    assert (te & np.asarray(s["train"])).sum() == 0
    assert (te & np.asarray(s["val"])).sum() == 0


@pytest.mark.parametrize("donor", loeo.DONORS)
def test_the_holdout_family_removes_both_enzymes_entirely(data, iso, donor):
    name = loeo.donor_cell(data, "enzyme_holdout", donor, 0)
    tr = np.asarray(data.splits[name]["train"])
    # auxiliary rows included, or neither intercept would be exactly zero
    assert (tr & (iso == TARGET)).sum() == 0
    assert (tr & (iso == donor)).sum() == 0


@pytest.mark.parametrize("donor", loeo.DONORS)
def test_the_fewshot_family_leaves_both_enzymes_a_toehold(data, iso, is_itc,
                                                          donor):
    name = loeo.donor_cell(data, "enzyme_fewshot", donor, 0)
    tr = np.asarray(data.splits[name]["train"])
    for who in (TARGET, donor):
        n_tr = int((tr & (iso == who) & is_itc).sum())
        n_all = int(((iso == who) & is_itc).sum())
        assert 0 < n_tr < n_all, f"{who}: {n_tr} of {n_all}"


@pytest.mark.parametrize("family", sorted(loeo.FAMILIES))
@pytest.mark.parametrize("donor", loeo.DONORS)
def test_no_pair_straddles_a_donor_cell(data, family, donor):
    name = loeo.donor_cell(data, family, donor, 0)
    s = data.splits[name]
    pair = data.df.pair
    assert not (set(pair[np.asarray(s["train"])])
                & set(pair[np.asarray(s["test"])]))


def test_the_donor_draw_does_not_disturb_the_targets(data, iso, is_itc):
    """Registering every donor cell must leave the shipped splits alone."""
    before = {n: {p: np.asarray(s[p]).copy() for p in s}
              for n, s in data.splits.items()}
    for family in loeo.FAMILIES:
        for donor in loeo.DONORS:
            loeo.donor_cell(data, family, donor, 0)
    for n, s in before.items():
        for p, m in s.items():
            assert np.array_equal(np.asarray(data.splits[n][p]), m), f"{n}/{p}"


# --- the carved donor cells, which measure the _ve regime at 30 cells ----

def test_the_cyclic_validation_enzyme_is_a_permutation(_=None):
    got = [loeo.cyclic_val_enzyme(d) for d in loeo.DONORS]
    assert sorted(got) == sorted(loeo.DONORS), "must be a rotation"
    assert all(v != d for v, d in zip(got, loeo.DONORS)), "no self-pairing"


@pytest.mark.parametrize("donor", loeo.DONORS)
def test_a_carved_cell_removes_three_enzymes_from_the_holdout_family(
        data, iso, donor):
    ve = loeo.cyclic_val_enzyme(donor)
    name = loeo.donor_cell(data, "enzyme_holdout", donor, 0, ve)
    tr = np.asarray(data.splits[name]["train"])
    for who in (TARGET, donor, ve):
        assert (tr & (iso == who)).sum() == 0, who


@pytest.mark.parametrize("donor", loeo.DONORS)
def test_the_carved_cells_validation_is_mostly_the_held_out_enzyme(
        data, iso, is_itc, donor):
    """The point of the carve: selection happens where the test rows are."""
    ve = loeo.cyclic_val_enzyme(donor)
    name = loeo.donor_cell(data, "enzyme_holdout", donor, 0, ve)
    va = np.asarray(data.splits[name]["val"])
    n_ve = int((va & (iso == ve)).sum())
    assert n_ve > 0
    assert n_ve / int(va.sum()) > 0.4, f"{n_ve} of {int(va.sum())}"
    # and validation stays ITC-only, or selection reads TSA's +0.301 offset
    assert (va & ~is_itc).sum() == 0


@pytest.mark.parametrize("family", sorted(loeo.FAMILIES))
@pytest.mark.parametrize("donor", loeo.DONORS)
def test_a_carved_cell_scores_only_the_donor(data, iso, family, donor):
    ve = loeo.cyclic_val_enzyme(donor)
    name = loeo.donor_cell(data, family, donor, 0, ve)
    s = data.splits[name]
    te = np.asarray(s["test"])
    assert te.sum() > 0
    assert (te & (iso != donor)).sum() == 0
    assert (te & np.asarray(s["val"])).sum() == 0


def test_the_validation_enzyme_cannot_be_the_donor_or_the_target(data):
    with pytest.raises(ValueError):
        loeo.donor_cell(data, "enzyme_holdout", "CA II", 0, "CA II")
    with pytest.raises(ValueError):
        loeo.donor_cell(data, "enzyme_holdout", "CA II", 0, TARGET)


def test_the_carved_cell_trains_on_less_than_the_plain_one(data):
    """Three enzymes out must cost rows, or the carve did nothing."""
    plain = loeo.donor_cell(data, "enzyme_holdout", "CA II", 0)
    carved = loeo.donor_cell(data, "enzyme_holdout", "CA II", 0,
                             loeo.cyclic_val_enzyme("CA II"))
    n_p = int(np.asarray(data.splits[plain]["train"]).sum())
    n_c = int(np.asarray(data.splits[carved]["train"]).sum())
    assert n_c < n_p
    # and the two cells score exactly the same rows, so their donor numbers
    # stay comparable
    assert np.array_equal(np.asarray(data.splits[plain]["test"]),
                          np.asarray(data.splits[carved]["test"]))


# --- the selector itself, which src/train_itc.py calls ------------------

def _stub(table):
    """A fit function that reports a chosen ratio per (donor, lam).

    `select_lam` only reads n, rmse and rmse_train_mean, so a stub makes
    the selection logic testable without training anything -- which is the
    point: the arithmetic that picks the penalty is worth pinning
    separately from the 15 fits that feed it.
    """
    calls = []

    def fit(split, lam):
        donor = split.split("|")[2]
        calls.append((split, lam))
        ratio = table[donor][lam]
        return {"test": {"pkd": {"n": 50, "rmse": ratio * 2.0,
                                 "rmse_train_mean": 2.0}}}
    fit.calls = calls
    return fit


def test_regime_of_covers_the_four_enzyme_splits_and_nothing_else():
    assert loeo_src.regime_of("enzyme_holdout") == "holdout"
    assert loeo_src.regime_of("enzyme_holdout_ve") == "holdout"
    assert loeo_src.regime_of("enzyme_fewshot") == "fewshot"
    assert loeo_src.regime_of("enzyme_fewshot_ve") == "fewshot"
    for other in ("random_pair", "T_holdout", "buffer_holdout", "nonsense"):
        assert loeo_src.regime_of(other) is None, other


def test_donor_cell_rejects_a_regime_that_is_not_one_of_the_two(data):
    with pytest.raises(ValueError):
        loeo_src.donor_cell(data, "enzyme_holdout", "CA II", 0)


def test_select_lam_picks_the_lowest_mean_ratio(data):
    donors = ("CA II", "CA XIII", "CA XII")
    table = {"CA II": {10.0: 0.90, 30.0: 0.80},
             "CA XIII": {10.0: 0.95, 30.0: 0.85},
             "CA XII": {10.0: 0.88, 30.0: 0.84}}
    fit = _stub(table)
    r = loeo_src.select_lam(data, "A_direct", "holdout", [10, 30], fit,
                            donors=donors)
    assert r["lam_enz"] == 30.0
    assert r["ratio"][30.0] == pytest.approx((0.80 + 0.85 + 0.84) / 3)
    assert r["ratio"][10.0] == pytest.approx((0.90 + 0.95 + 0.88) / 3)
    assert r["votes"] == {30.0: 3}
    assert r["n_donors"] == 3
    assert r["n_fits"] == 6 == len(fit.calls)
    assert set(r["per_donor"]) == set(donors)


def test_one_extreme_donor_can_outvote_the_majority_in_the_mean(data):
    """A mean is not a vote, and the result reports both.

    Here two donors of three prefer lam=30 and the third prefers lam=10 by
    0.38, which is enough to carry the average. That is the mean behaving
    correctly, not a bug -- and it is why `select_lam` hands back `votes`
    and the whole `per_donor` table beside the choice. Section 5.7 found
    the donors usually do NOT agree, so a caller that wants to know how
    thin a choice was can see it.
    """
    donors = ("CA II", "CA XIII", "CA XII")
    table = {"CA II": {10.0: 0.90, 30.0: 0.80},
             "CA XIII": {10.0: 0.95, 30.0: 0.85},
             "CA XII": {10.0: 0.50, 30.0: 0.84}}
    r = loeo_src.select_lam(data, "A_direct", "holdout", [10, 30],
                            _stub(table), donors=donors)
    assert r["lam_enz"] == 10.0
    assert r["votes"] == {30.0: 2, 10.0: 1}
    assert r["votes"][r["lam_enz"]] == 1, "the chosen penalty is a minority"
    assert r["per_donor"]["CA XII"][10.0] == 0.50


def test_select_lam_builds_carved_cells_by_default(data):
    table = {d: {10.0: 0.9} for d in loeo_src.DONORS}
    fit = _stub(table)
    loeo_src.select_lam(data, "A_direct", "holdout", [10], fit)
    assert all("|ve=" in sp for sp, _ in fit.calls)
    # and the validation enzyme is never the donor it validates
    for sp, _ in fit.calls:
        _, _, donor, ve = sp.split("|")
        assert ve != f"ve={donor}"


def test_select_lam_can_build_plain_cells_for_the_comparison(data):
    table = {d: {10.0: 0.9} for d in loeo_src.DONORS}
    fit = _stub(table)
    r = loeo_src.select_lam(data, "A_direct", "holdout", [10], fit,
                            carved=False)
    assert not any("|ve=" in sp for sp, _ in fit.calls)
    assert r["carved"] is False


def test_select_lam_refuses_an_empty_candidate_list(data):
    with pytest.raises(ValueError):
        loeo_src.select_lam(data, "A_direct", "holdout", [], _stub({}))


def test_select_lam_refuses_a_donor_that_scored_nothing(data):
    def fit(split, lam):
        return {"test": {"pkd": {"n": 0}}}
    with pytest.raises(RuntimeError):
        loeo_src.select_lam(data, "A_direct", "holdout", [10], fit,
                            donors=("CA II",))


def test_both_penalty_selectors_at_once_is_refused():
    """They choose the same scalar; silently letting one win would lie."""
    import subprocess
    r = subprocess.run(
        [sys.executable, "-E", "-P",
         str(Path(itc_data.ROOT) / "src" / "train_itc.py"),
         "--enz-effect", "--tune-lam-enz", "10", "--select-lam-loeo", "10",
         "--splits", "enzyme_holdout", "--rungs", "A_direct",
         "--epochs", "2", "--seeds", "0"],
        capture_output=True, text=True, timeout=600)
    assert r.returncode != 0
    assert "both choose" in (r.stdout + r.stderr)
