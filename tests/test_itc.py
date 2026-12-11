"""Tests for the PLBD ITC physics route.

The load-bearing ones are:

  test_module_has_no_learnable_parameters   the same guard src/physics.py has.
  test_physics_rungs_ignore_conditions      conditions must not reach the
      encoder. If they do, the condition holdouts stop being a test of the
      physics and become a test of memorisation, and every result below is
      meaningless. This is checked by perturbing T and pH and asserting the
      intrinsic predictions do not move.
  test_cross_buffer_identity                reproduces in code the exact
      cancellation that the 0.510 stoichiometry was measured with.
"""

from __future__ import annotations

import math

import pytest
import torch

import physics
import physics_itc as PI
from itc_model import ITCModel


# --------------------------------------------------------------------------
# the no-parameters guard
# --------------------------------------------------------------------------

def test_module_has_no_learnable_parameters():
    import inspect
    for name, obj in vars(PI).items():
        assert not isinstance(obj, torch.nn.Parameter), \
            f"physics_itc.{name} is a learnable Parameter"
        if inspect.isclass(obj) and issubclass(obj, torch.nn.Module):
            pytest.fail(f"physics_itc.{name} is an nn.Module")


# --------------------------------------------------------------------------
# protonation fractions
# --------------------------------------------------------------------------

def test_fraction_matches_literal_form():
    pH = torch.tensor([5.5, 6.5, 7.0, 7.4, 8.5])
    pKa = torch.tensor([6.0, 6.8, 6.8, 7.3, 7.3])
    literal = 1.0 / (1.0 + torch.pow(torch.tensor(10.0), pH - pKa))
    assert torch.allclose(PI.frac_protonated(pH, pKa), literal, atol=1e-6)


def test_fractions_are_complementary():
    pH = torch.linspace(3.0, 12.0, 25)
    pKa = torch.full_like(pH, 6.8)
    assert torch.allclose(
        PI.log_frac_protonated(pH, pKa).exp()
        + PI.log_frac_deprotonated(pH, pKa).exp(),
        torch.ones_like(pH), atol=1e-6)


def test_half_protonated_at_pka():
    pKa = torch.tensor([6.8])
    assert PI.frac_protonated(pKa, pKa).item() == pytest.approx(0.5)


def test_fraction_monotone_in_pH():
    pH = torch.linspace(3.0, 12.0, 50)
    f = PI.frac_protonated(pH, torch.full_like(pH, 7.0))
    assert torch.all(f[1:] <= f[:-1])


def test_stable_at_dataset_extremes():
    """pH 11.5 against a pKa 6.0 compound is a real row in this dataset."""
    pH = torch.tensor([11.5, 5.5])
    pKa = torch.tensor([6.0, 11.0])
    for fn in (PI.log_frac_protonated, PI.log_frac_deprotonated):
        v = fn(pH, pKa)
        assert torch.isfinite(v).all()


# --------------------------------------------------------------------------
# enthalpy linkage
# --------------------------------------------------------------------------

def _linkage(**over):
    kw = dict(
        pH=torch.tensor([7.0, 7.0]),
        pKa_cmpd=torch.tensor([6.0, 6.0]),
        dHa_cmpd=torch.tensor([-17.0, -17.0]),
        dHa_buf=torch.tensor([-22.0, -47.0]),
        pKa_Zn=torch.tensor([6.8, 6.8]),
        dHa_Zn=torch.tensor([-31.0, -31.0]),
        n_H=torch.tensor(0.51), n_Zn=torch.tensor(0.36),
    )
    kw.update(over)
    return kw


def test_masks_remove_terms_exactly():
    kw = _linkage()
    zero = PI.protonation_enthalpy(
        **kw, mask_cmpd=torch.zeros(2), mask_Zn=torch.zeros(2))
    assert torch.allclose(zero, torch.zeros(2))
    only_zn = PI.protonation_enthalpy(
        **kw, mask_cmpd=torch.zeros(2), mask_Zn=torch.ones(2))
    expect = kw["n_Zn"] * (1 - PI.frac_protonated(kw["pH"], kw["pKa_Zn"])) \
        * kw["dHa_Zn"]
    assert torch.allclose(only_zn, expect, atol=1e-6)


def test_linkage_is_linear_in_stoichiometry():
    a = PI.protonation_enthalpy(**_linkage(n_H=torch.tensor(1.0),
                                           n_Zn=torch.tensor(0.0)))
    b = PI.protonation_enthalpy(**_linkage(n_H=torch.tensor(2.0),
                                           n_Zn=torch.tensor(0.0)))
    assert torch.allclose(b, 2.0 * a, atol=1e-6)


def test_cross_buffer_identity():
    """Two rows alike but for the buffer: the difference is the buffer term.

    This is the cancellation the 0.510 stoichiometry was measured with -- same
    pair, same T, same pH, so dH_int and the compound ionisation term drop out
    and only f * (dHa_buf difference) survives. If this identity ever breaks,
    the measurement no longer supports the learned coefficient.
    """
    n_H = torch.tensor(0.51)
    kw = _linkage(n_H=n_H, n_Zn=torch.tensor(0.36))
    dH0 = torch.tensor([-30.0, -30.0])
    dCp = torch.zeros(2)
    T = torch.tensor([310.15, 310.15])
    out = PI.dH_observed(dH0=dH0, dCp=dCp, T=T, **kw)
    f = PI.frac_protonated(kw["pH"], kw["pKa_cmpd"])
    expect = n_H * f[0] * (kw["dHa_buf"][1] - kw["dHa_buf"][0])
    assert (out[1] - out[0]).item() == pytest.approx(expect.item(), abs=1e-5)


def test_kirchhoff_slope_is_dCp():
    dH0 = torch.tensor([-30.0])
    dCp = torch.tensor([-2.0])
    T1, T2 = torch.tensor([300.0]), torch.tensor([310.0])
    d = PI.dH_intrinsic(dH0, dCp, T2) - PI.dH_intrinsic(dH0, dCp, T1)
    assert d.item() == pytest.approx(-2.0 * 10.0, abs=1e-5)


# --------------------------------------------------------------------------
# affinity linkage and the thermodynamic chain
# --------------------------------------------------------------------------

def test_gibbs_round_trip():
    """dS0 derived from (dH0, pKd) must reproduce pKd through the chain."""
    dH0 = torch.tensor([-33.0, -50.0, -10.0])
    pKd = torch.tensor([7.15, 9.0, 5.0])
    dS0 = PI.dS0_from_dH_and_pKd(dH0, pKd)
    back = PI.pKd_from_ln_Kd(
        PI.ln_Kd_intrinsic(dH0, dS0, torch.zeros(3),
                           torch.full((3,), PI.T0)))
    assert torch.allclose(back, pKd, atol=1e-5)


def test_linkage_only_weakens_observed_affinity():
    """Observed affinity can never exceed intrinsic: only part of each partner
    is in its binding-competent form."""
    dH0 = torch.tensor([-33.0]); pKd = torch.tensor([8.0])
    dS0 = PI.dS0_from_dH_and_pKd(dH0, pKd)
    args = dict(dH0=dH0, dS0=dS0, dCp=torch.zeros(1),
                T=torch.tensor([310.15]), pH=torch.tensor([7.0]),
                pKa_cmpd=torch.tensor([6.0]), pKa_Zn=torch.tensor([6.8]))
    ln_int = PI.ln_Kd_intrinsic(dH0, dS0, torch.zeros(1), args["T"])
    ln_obs = PI.ln_Kd_observed(**args, m_c=torch.tensor(1.0),
                               m_z=torch.tensor(1.0))
    assert ln_obs.item() > ln_int.item()          # larger Kd = weaker binding
    assert PI.pKd_from_ln_Kd(ln_obs) < PI.pKd_from_ln_Kd(ln_int)


def test_van_t_hoff_slope_matches_analytic():
    """d ln Kd / d(1/T) = dH(T)/R, which is what lets a single-temperature
    enthalpy label extrapolate in temperature at all."""
    dH0 = torch.tensor([-40.0], requires_grad=True)
    dS0 = torch.tensor([-50.0])
    dCp = torch.tensor([-2.0])
    inv_T = torch.tensor([1.0 / 310.15], requires_grad=True)
    ln_kd = PI.ln_Kd_intrinsic(dH0, dS0, dCp, 1.0 / inv_T)
    (grad,) = torch.autograd.grad(ln_kd.sum(), inv_T)
    analytic = physics.dln_Ki_d_inv_T(dH0, dCp, torch.tensor([310.15]))
    assert grad.item() == pytest.approx(analytic.item(), rel=1e-4)


# --------------------------------------------------------------------------
# architecture invariants
# --------------------------------------------------------------------------

STATS = dict(pkd_mean=7.27, pkd_sd=0.90, dh_mean=-32.2, dh_sd=15.9)


def _batch(n=8, d_pair=16, d_cond=20, T=310.15, pH=7.0):
    g = torch.Generator().manual_seed(0)
    return (
        torch.rand(n, d_pair, generator=g),
        torch.rand(n, d_cond, generator=g),
        dict(T=torch.full((n,), T), pH=torch.full((n,), pH),
             pKa_cmpd=torch.full((n,), 6.0), dHa_cmpd=torch.full((n,), -17.0),
             pKa_Zn=torch.full((n,), 6.8), dHa_Zn=torch.full((n,), -31.0),
             dHa_buf=torch.full((n,), -22.0),
             mask_exch=torch.ones(n), mask_zn=torch.ones(n),
             mask_pka_cmpd=torch.ones(n), mask_pka_Zn=torch.ones(n)),
    )


@pytest.mark.parametrize("rung", ["C_physics_fixed", "D_physics_learned",
                                  "E_physics_dCp"])
def test_physics_rungs_ignore_conditions(rung):
    """Conditions must enter only through the closed form.

    The intrinsic predictions are a function of the pair alone, so perturbing
    temperature and pH must leave them bit-identical while moving the observed
    predictions. Without this, the condition holdouts prove nothing.
    """
    m = ITCModel(rung, 16, 20, STATS, dropout=0.0).eval()
    x, c, p = _batch()
    a = m(x, c, p)
    p2 = dict(p, T=p["T"] + 20.0, pH=p["pH"] + 1.0)
    b = m(x, torch.rand_like(c), p2)
    assert torch.equal(a["pkd_int"], b["pkd_int"])
    assert torch.equal(a["dH0"], b["dH0"])
    assert not torch.allclose(a["pkd"], b["pkd"])


@pytest.mark.parametrize("rung", ["A_direct", "B_direct_linkage"])
def test_direct_rungs_do_see_conditions(rung):
    d_cond = 2 if rung == "A_direct" else 20
    m = ITCModel(rung, 16, d_cond, STATS, dropout=0.0).eval()
    # a zero-initialised head outputs the mean regardless, so give it weights
    torch.nn.init.normal_(m.head.weight, std=0.5)
    x, c, p = _batch(d_cond=d_cond)
    a = m(x, c, p)
    b = m(x, c + 1.0, p)
    assert not torch.allclose(a["pkd"], b["pkd"])


def test_fixed_rung_has_no_stoichiometry_parameters():
    m = ITCModel("C_physics_fixed", 16, 20, STATS)
    names = {n for n, _ in m.named_parameters()}
    for k in ("n_H", "n_Zn", "m_c", "m_z"):
        assert k not in names
        assert float(getattr(m, k)) == 1.0
    assert m.physics_parameters() == []


def test_learned_rung_exposes_four_scalars():
    m = ITCModel("D_physics_learned", 16, 20, STATS)
    assert len(m.physics_parameters()) == 4
    assert all(p.requires_grad for p in m.physics_parameters())
    # initialised at the cross-buffer measurement, not at unity
    assert m.stoichiometry()["n_H"] == pytest.approx(0.51)


def test_untrained_model_predicts_the_training_mean():
    """Zero-initialised heads mean training starts from a thermodynamically
    consistent state rather than a random one."""
    for rung in ("A_direct", "D_physics_learned"):
        d_cond = 2 if rung == "A_direct" else 20
        m = ITCModel(rung, 16, d_cond, STATS, dropout=0.0).eval()
        x, c, p = _batch(d_cond=d_cond)
        out = m(x, c, p)
        if rung == "A_direct":
            assert torch.allclose(out["pkd"],
                                  torch.full((8,), STATS["pkd_mean"]))
            assert torch.allclose(out["dh"],
                                  torch.full((8,), STATS["dh_mean"]))
        else:
            assert torch.allclose(out["pkd_int"],
                                  torch.full((8,), STATS["pkd_mean"]))


def test_dCp_is_zero_unless_the_rung_enables_it():
    for rung in ("C_physics_fixed", "D_physics_learned"):
        m = ITCModel(rung, 16, 20, STATS, dropout=0.0).eval()
        x, c, p = _batch()
        assert torch.allclose(m(x, c, p)["dCp"], torch.zeros(8))
    m = ITCModel("E_physics_dCp", 16, 20, STATS, dropout=0.0).eval()
    assert m.head_dCp is not None


def test_gradients_reach_the_stoichiometries():
    m = ITCModel("D_physics_learned", 16, 20, STATS, dropout=0.0)
    x, c, p = _batch()
    out = m(x, c, p)
    (out["dh"].sum() + out["pkd"].sum()).backward()
    for k in ("n_H", "n_Zn", "m_c", "m_z"):
        g = getattr(m, k).grad
        assert g is not None and torch.isfinite(g).all() and g.abs() > 0


# --------------------------------------------------------------------------
# data and splits
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def data():
    import itc_data
    from pathlib import Path
    p = Path(itc_data.ROOT) / "data" / "processed" / "plbd_itc.parquet"
    if not p.exists():
        pytest.skip("plbd_itc.parquet not built")
    return itc_data.load(verbose=False)


def test_splits_partition_the_rows(data):
    for name, s in data.splits.items():
        tr, va, te = s["train"], s["val"], s["test"]
        assert not (tr & va).any(), name
        assert not (tr & te).any(), name
        assert not (va & te).any(), name
        assert (tr | va | te).all(), name


def test_pair_integrity_where_it_is_required(data):
    import itc_data
    rep = itc_data.split_integrity(data.df, data.splits)
    assert rep["random_pair"] == 0
    assert rep["cold_compound"] == 0
    # and deliberately NOT zero for the condition holdouts: a pair measured at
    # two temperatures is the signal those splits exist to probe
    assert rep["T_holdout"] > 0
    assert rep["pH_holdout"] > 0


def test_cold_compound_split_holds_out_whole_compounds(data):
    s = data.splits["cold_compound"]
    train = set(data.df.cmpd_id[s["train"] | s["val"]])
    assert not (train & set(data.df.cmpd_id[s["test"]]))


def test_condition_holdouts_are_disjoint_in_their_condition(data):
    s = data.splits["T_holdout"]
    assert set(data.df.T_C[s["train"] | s["val"]]) == {37}
    assert 37 not in set(data.df.T_C[s["test"]])
    s = data.splits["pH_holdout"]
    assert set(data.df.pH[s["train"] | s["val"]]) == {7.0}


def test_masks_are_zero_exactly_where_inputs_are_missing(data):
    df = data.df
    live = data.phys["mask_exch"].numpy().astype(bool)
    need = df.pKa_cmpd.notna() & df.dHa_cmpd.notna() & df.dHa_buf.notna()
    assert (live == need.to_numpy()).all()


def test_labels_are_finite_and_masked(data):
    for y, m in ((data.y_pkd, data.m_pkd), (data.y_dh, data.m_dh)):
        assert torch.isfinite(y).all()
        assert m.sum() > 0.9 * len(y)


def test_dataset_matches_the_audited_row_count(data):
    """1,217 ITC records in the audit; rows lacking both labels or a condition
    are dropped, and the count must not drift silently from there."""
    assert 1150 <= data.n <= 1217
    assert data.df.cmpd_id.nunique() >= 190


# --------------------------------------------------------------------------
# label-statistics leakage
#
# pkd_sd and dh_sd are the loss denominators, pkd_mean and dh_mean are the
# zero-init head offsets AND the constant baseline skill_vs_train_mean is
# scored against. An earlier version computed one dict over the whole frame
# before splitting, so all three saw the test labels. These guard the fix.
# --------------------------------------------------------------------------

def _recompute(data, mask, col):
    import numpy as np
    v = data.df[col].to_numpy(np.float64, na_value=np.nan)[mask]
    v = v[np.isfinite(v)]
    return float(v.mean()), float(v.std())


def test_there_is_no_dataset_wide_stats_attribute(data):
    """The global is gone, not merely unused: a stale consumer must crash."""
    assert not hasattr(data, "stats")
    with pytest.raises(KeyError):
        data.stats_for("not_a_split")


def test_label_stats_come_from_train_rows_only(data):
    for name, s in data.splits.items():
        st = data.stats_for(name)
        for key, col in (("pkd", "pKd_obs"), ("dh", "dH_obs")):
            mean, sd = _recompute(data, s["train"], col)
            assert st[f"{key}_mean"] == pytest.approx(mean, abs=1e-9), name
            assert st[f"{key}_sd"] == pytest.approx(sd, abs=1e-9), name


def test_label_stats_exclude_test_and_val_labels(data):
    """The load-bearing assertion. Recomputing with the held-out rows folded
    back in must give a DIFFERENT answer -- if it matched, those rows were in
    there all along."""
    for name, s in data.splits.items():
        st = data.stats_for(name)
        for key, col in (("pkd", "pKd_obs"), ("dh", "dH_obs")):
            for extra in ("test", "val"):
                _, sd = _recompute(data, s["train"] | s[extra], col)
                assert st[f"{key}_sd"] != pytest.approx(sd, abs=1e-6), \
                    f"{name}/{key}: {extra} rows are inside the statistics"


def test_stats_differ_across_splits(data):
    """Per-split statistics that are all identical would mean the per-split
    plumbing is wired to a single shared dict."""
    sds = {n: data.stats_for(n)["pkd_sd"] for n in data.splits}
    assert len(set(round(v, 6) for v in sds.values())) > 1, sds


# --------------------------------------------------------------------------
# merging an auxiliary technique (TSA)
#
# TSA measures affinity only -- no enthalpy -- at two temperatures (25, 37 C)
# and two pH values (7.0, 7.5), and it shares 169 of its compounds with ITC.
# Its labels disagree with ITC by +0.315 +/- 0.589 pKd on the 522 cells
# measured both ways, so it is training-only data: it must never reach a test
# or validation set, and it must obey the same condition restriction the ITC
# training rows obey. Admitting TSA rows naively would give T_holdout a second
# training temperature, pH_holdout a second training pH, and cold_compound a
# view of the compounds it holds out.
# --------------------------------------------------------------------------

def _frame():
    """The observation frame exactly as itc_data.load prepares it."""
    import itc_data
    import pandas as pd
    from pathlib import Path
    p = Path(itc_data.ROOT) / "data" / "processed" / "plbd_itc.parquet"
    if not p.exists():
        pytest.skip("plbd_itc.parquet not built")
    df = pd.read_parquet(p)
    df = df[(df.Kb_obs.notna() | df.dH_obs.notna())
            & df.T_K.notna() & df.pH.notna()].reset_index(drop=True)
    df["iso"] = df["isozyme"].fillna(df["prot_name"])
    df["pair"] = df.cmpd_id.astype(str) + "|" + df.iso
    return df


@pytest.fixture(scope="module")
def merged():
    """ITC rows plus fabricated TSA rows on TSA's real condition grid.

    Half the aux rows reuse ITC compounds (so the group-leak test has
    something to catch) and half carry compound ids that ITC never saw.
    """
    import numpy as np
    import pandas as pd
    itc = _frame()
    itc["technique"] = "ITC"
    rng = np.random.default_rng(0)
    aux = itc.sample(n=600, random_state=1).copy()
    aux["technique"] = "TSA"
    aux["dH_obs"] = np.nan                      # TSA has no enthalpy
    aux["n_factor"] = np.nan
    aux["T_C"] = rng.choice([25, 37], len(aux))
    aux["T_K"] = aux["T_C"] + 273.15
    aux["pH"] = rng.choice([7.0, 7.5], len(aux))
    aux["buffer_id"] = rng.choice([1.0, 2.0, 9.0], len(aux))
    half = len(aux) // 2
    aux.iloc[half:, aux.columns.get_loc("cmpd_id")] = \
        np.arange(900_000, 900_000 + len(aux) - half)
    df = pd.concat([itc, aux], ignore_index=True)
    df["iso"] = df["isozyme"].fillna(df["prot_name"])
    df["pair"] = df.cmpd_id.astype(str) + "|" + df.iso
    return df


def test_splits_are_unchanged_by_an_all_ITC_technique_column(merged):
    """The guarantee that keeps every published number comparable: a frame
    whose rows are all ITC must split exactly as a frame with no technique
    column at all."""
    import numpy as np
    from itc_data import make_splits
    df = _frame()
    with_col = df.copy()
    with_col["technique"] = "ITC"
    for seed in (0, 1, 2):
        a = make_splits(df, seed=seed, verbose=False)
        b = make_splits(with_col, seed=seed, verbose=False)
        assert set(a) == set(b)
        for name in a:
            for part in ("train", "val", "test"):
                assert np.array_equal(a[name][part], b[name][part]), \
                    f"seed {seed} {name}/{part} moved"


def test_aux_rows_never_reach_val_or_test(merged):
    from itc_data import make_splits
    is_itc = (merged.technique == "ITC").to_numpy()
    for name, s in make_splits(merged, seed=0, verbose=False).items():
        assert is_itc[s["test"]].all(), f"{name}: aux rows in test"
        assert is_itc[s["val"]].all(), f"{name}: aux rows in val"


def test_aux_rows_do_reach_train(merged):
    """The whole point of the merge -- if this fails the aux set is inert."""
    from itc_data import make_splits
    is_itc = (merged.technique == "ITC").to_numpy()
    for name, s in make_splits(merged, seed=0, verbose=False).items():
        assert (s["train"] & ~is_itc).sum() > 0, f"{name}: no aux rows train"


def test_condition_holdout_training_variance_stays_zero(merged):
    """T_holdout's claim is that a direct model cannot learn a temperature
    trend even in principle, because training temperature does not vary. An
    aux row at 25 C would quietly destroy that, and the headline physics
    result with it. Same for pH_holdout at 7.5."""
    from itc_data import make_splits, T_REF_C, PH_REF
    sp = make_splits(merged, seed=0, verbose=False)
    tr = sp["T_holdout"]["train"]
    assert set(merged.T_C[tr].unique()) == {T_REF_C}, \
        sorted(merged.T_C[tr].unique())
    tr = sp["pH_holdout"]["train"]
    assert set(merged.pH[tr].unique()) == {PH_REF}, \
        sorted(merged.pH[tr].unique())


def test_buffer_holdout_training_buffers_stay_main(merged):
    from itc_data import make_splits, MAIN_BUFFERS
    tr = make_splits(merged, seed=0, verbose=False)["buffer_holdout"]["train"]
    assert set(merged.buffer_id[tr].dropna().unique()) <= set(MAIN_BUFFERS)


def test_aux_rows_do_not_reveal_held_out_groups(merged):
    """169 TSA compounds are also ITC compounds, so a membership test on the
    aux rows is the only thing standing between cold_compound and a leak."""
    from itc_data import make_splits
    sp = make_splits(merged, seed=0, verbose=False)
    for name, g in (("cold_compound", merged.cmpd_id.astype(str)),
                    ("random_pair", merged.pair)):
        held = set(g[sp[name]["test"]])
        bled = set(g[sp[name]["train"]]) & held
        assert not bled, f"{name}: {len(bled)} held-out groups in train"


# --------------------------------------------------------------------------
# the technique offset
#
# TSA reads +0.301 pKd tighter than ITC. The offset absorbs that so the
# shared encoder does not learn an instrument artefact as chemistry. It
# applies to the OBSERVED affinity only: the intrinsic quantities and every
# relation built on them must not see it.
# --------------------------------------------------------------------------

ALL_RUNGS = ["A_direct", "B_direct_linkage", "C_physics_fixed",
             "D_physics_learned", "E_physics_dCp"]


@pytest.mark.parametrize("rung", ALL_RUNGS)
def test_without_aux_offset_the_model_is_unchanged(rung):
    """An ITC-only dataset must behave exactly as before: no parameter, and
    m_aux cannot move anything even if one is passed."""
    from itc_model import ITCModel
    px, cond, phys = _batch()
    d_cond = cond.shape[1]
    m = ITCModel(rung, 16, d_cond, STATS, dropout=0.0).eval()
    assert m.aux_offset is None
    with torch.no_grad():
        a = m(px, cond, phys)["pkd"]
        b = m(px, cond, phys, m_aux=torch.ones(len(px)))["pkd"]
    assert torch.equal(a, b)


@pytest.mark.parametrize("rung", ALL_RUNGS)
def test_aux_offset_shifts_observed_affinity_by_exactly_the_offset(rung):
    from itc_model import AUX_OFFSET_INIT, ITCModel
    px, cond, phys = _batch()
    m = ITCModel(rung, 16, cond.shape[1], STATS, dropout=0.0,
                 aux_offset=True).eval()
    assert m.aux_offset is not None
    assert float(m.aux_offset.detach()) == pytest.approx(AUX_OFFSET_INIT)
    n = len(px)
    with torch.no_grad():
        base = m(px, cond, phys, m_aux=torch.zeros(n))["pkd"]
        aux = m(px, cond, phys, m_aux=torch.ones(n))["pkd"]
        half = m(px, cond, phys,
                 m_aux=torch.tensor([1.0, 0.0] * (n // 2)))["pkd"]
    assert torch.allclose(aux - base, torch.full((n,), AUX_OFFSET_INIT),
                          atol=1e-6)
    # applied per row, not broadcast over the batch
    assert torch.allclose(half[0] - base[0], torch.tensor(AUX_OFFSET_INIT),
                          atol=1e-6)
    assert torch.allclose(half[1], base[1], atol=1e-7)


@pytest.mark.parametrize("rung", ["C_physics_fixed", "D_physics_learned",
                                  "E_physics_dCp"])
def test_aux_offset_never_reaches_the_intrinsic_quantities(rung):
    """The load-bearing guard. pkd_int, dH0, dS0 and dCp are what van't Hoff,
    Kirchhoff and the linkage terms are built on. A measurement offset leaking
    into them would corrupt the thermodynamics rather than describe the
    instrument."""
    from itc_model import ITCModel
    px, cond, phys = _batch()
    m = ITCModel(rung, 16, cond.shape[1], STATS, dropout=0.0,
                 aux_offset=True).eval()
    n = len(px)
    with torch.no_grad():
        a = m(px, cond, phys, m_aux=torch.zeros(n))
        b = m(px, cond, phys, m_aux=torch.ones(n))
    for k in ("pkd_int", "dH0", "dS0", "dCp"):
        assert torch.equal(a[k], b[k]), f"{rung}: offset leaked into {k}"
    # and the enthalpy channel is untouched -- TSA carries no enthalpy at all
    assert torch.equal(a["dh"], b["dh"])


def test_w_aux_of_one_leaves_the_loss_exactly_as_it_was():
    from itc_model import loss_fn
    g = torch.Generator().manual_seed(3)
    out = dict(pkd=torch.rand(16, generator=g) + 7,
               dh=torch.rand(16, generator=g) * 10 - 35)
    y_pkd, y_dh = torch.rand(16, generator=g) + 7, torch.rand(16, generator=g) - 35
    m_pkd, m_dh = torch.ones(16), torch.ones(16)
    m_aux = torch.tensor([1.0, 0.0] * 8)
    base = loss_fn(out, y_pkd, y_dh, m_pkd, m_dh, STATS)
    for kw in (dict(), dict(m_aux=m_aux), dict(m_aux=m_aux, w_aux=1.0)):
        assert loss_fn(out, y_pkd, y_dh, m_pkd, m_dh, STATS, **kw) \
            == pytest.approx(float(base))


def test_w_aux_down_weights_aux_rows_only():
    """With aux rows carrying all the error, shrinking w_aux must shrink the
    loss; with the error all on ITC rows it must not move."""
    from itc_model import loss_fn
    m_aux = torch.tensor([1.0, 0.0] * 8)
    y = torch.zeros(16)
    m_pkd, m_dh = torch.ones(16), torch.zeros(16)

    err_on_aux = dict(pkd=m_aux.clone(), dh=torch.zeros(16))
    hi = loss_fn(err_on_aux, y, y, m_pkd, m_dh, STATS, m_aux=m_aux, w_aux=1.0)
    lo = loss_fn(err_on_aux, y, y, m_pkd, m_dh, STATS, m_aux=m_aux, w_aux=0.08)
    assert float(lo) < float(hi)

    err_on_itc = dict(pkd=1.0 - m_aux, dh=torch.zeros(16))
    a = loss_fn(err_on_itc, y, y, m_pkd, m_dh, STATS, m_aux=m_aux, w_aux=1.0)
    b = loss_fn(err_on_itc, y, y, m_pkd, m_dh, STATS, m_aux=m_aux, w_aux=0.08)
    # the ITC rows keep their full weight; only the normaliser changes
    assert float(b) > float(a)


def test_offset_is_a_fixed_buffer_unless_asked_to_learn():
    """A learned offset is only weakly identified -- 536 of 729 TSA compounds
    have no ITC counterpart, so the encoder can absorb a global shift per
    compound and the offset decays to ~0. The measurement (SE 0.024) beats the
    fit, so the default is a fixed buffer that the optimiser cannot touch."""
    import torch.nn as nn
    from itc_model import AUX_OFFSET_INIT, ITCModel
    fixed = ITCModel("D_physics_learned", 16, 20, STATS, aux_offset=True)
    assert not isinstance(fixed.aux_offset, nn.Parameter)
    assert fixed.aux_offset in list(fixed.buffers())
    assert float(fixed.aux_offset) == pytest.approx(AUX_OFFSET_INIT)
    assert all(p is not fixed.aux_offset for p in fixed.parameters())

    learned = ITCModel("D_physics_learned", 16, 20, STATS, aux_offset=True,
                       learn_aux_offset=True)
    assert isinstance(learned.aux_offset, nn.Parameter)
    assert any(p is learned.aux_offset for p in learned.parameters())


def test_fixed_offset_survives_optimisation():
    """Gradient steps must not move it."""
    import torch
    from itc_model import AUX_OFFSET_INIT, ITCModel, loss_fn
    px, cond, phys = _batch()
    m = ITCModel("D_physics_learned", 16, cond.shape[1], STATS, dropout=0.0,
                 aux_offset=True)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    n = len(px)
    m_aux = torch.ones(n)
    y = torch.full((n,), 7.0)
    for _ in range(25):
        opt.zero_grad()
        out = m(px, cond, phys, m_aux=m_aux)
        loss_fn(out, y, torch.zeros(n), torch.ones(n), torch.zeros(n),
                STATS, m_aux=m_aux, w_aux=1.0).backward()
        opt.step()
    assert float(m.aux_offset) == pytest.approx(AUX_OFFSET_INIT)
