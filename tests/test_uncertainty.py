"""Tests for the censored likelihood and the calibration metrics.

The Tobit likelihood is where a sign error is both easy to make and invisible:
it would train the model to push censored predictions to the wrong side of the
assay limit, and nothing would crash. 13% of BindingDB Ki values are censored,
so these tests matter.
"""

import math

import numpy as np
import pytest
import torch
from scipy import stats

import calibration as C
from losses import hetero_nll, tobit_nll

DT = torch.float64


def t(x):
    return torch.tensor(x, dtype=DT)


# --------------------------- Tobit likelihood ----------------------------
def test_tobit_uncensored_matches_gaussian_nll():
    pred, obs, lv = t([6.0, 7.0]), t([6.5, 6.0]), t([0.0, -0.5])
    got = tobit_nll(pred, obs, lv, t([0, 0]))
    # hetero_nll drops the 0.5*log(2pi) constant; tobit keeps it
    want = hetero_nll(pred, obs, lv) + 0.5 * math.log(2 * math.pi)
    assert torch.allclose(got, want, atol=1e-12)


def test_tobit_upper_bound_uses_lower_tail():
    """censor_dir = -1 means pKi_true <= obs, i.e. P = Phi(z)."""
    pred, obs, lv = t(6.0), t(7.0), t(0.0)
    z = (obs - pred) * torch.exp(-0.5 * lv)
    got = tobit_nll(pred, obs, lv, t(-1))
    want = -math.log(stats.norm.cdf(float(z)))
    assert float(got) == pytest.approx(want, abs=1e-10)


def test_tobit_lower_bound_uses_upper_tail():
    """censor_dir = +1 means pKi_true >= obs, i.e. P = Phi(-z)."""
    pred, obs, lv = t(6.0), t(7.0), t(0.0)
    z = (obs - pred) * torch.exp(-0.5 * lv)
    got = tobit_nll(pred, obs, lv, t(1))
    want = -math.log(stats.norm.cdf(-float(z)))
    assert float(got) == pytest.approx(want, abs=1e-10)


def test_tobit_upper_bound_rewards_predicting_below_the_bound():
    """For an upper bound at pKi=7, predicting 5 must cost less than 9.

    This is the test that catches a flipped sign: ">100 nM" says the compound
    is WEAKER than the bound, so a low prediction is consistent with it.
    """
    lv = t(0.0)
    cheap = tobit_nll(t(5.0), t(7.0), lv, t(-1))
    dear = tobit_nll(t(9.0), t(7.0), lv, t(-1))
    assert float(cheap) < float(dear)


def test_tobit_lower_bound_rewards_predicting_above_the_bound():
    lv = t(0.0)
    cheap = tobit_nll(t(9.0), t(7.0), lv, t(1))
    dear = tobit_nll(t(5.0), t(7.0), lv, t(1))
    assert float(cheap) < float(dear)


def test_tobit_is_finite_in_the_far_tail():
    """log_ndtr must not underflow to -inf for a confident wrong prediction."""
    got = tobit_nll(t(14.0), t(1.0), t(-6.0), t(-1))
    assert torch.isfinite(got).all()
    got2 = tobit_nll(t(1.0), t(14.0), t(-6.0), t(1))
    assert torch.isfinite(got2).all()


def test_tobit_gradients_flow_to_prediction_and_variance():
    pred = t([6.0, 6.0, 6.0]).requires_grad_(True)
    lv = t([0.0, 0.0, 0.0]).requires_grad_(True)
    tobit_nll(pred, t([7.0, 7.0, 7.0]), lv, t([0, -1, 1])).sum().backward()
    assert torch.isfinite(pred.grad).all() and (pred.grad.abs() > 0).all()
    assert torch.isfinite(lv.grad).all()


def test_tobit_mixed_batch_selects_per_row():
    pred, obs, lv = t([6.0] * 3), t([7.0] * 3), t([0.0] * 3)
    got = tobit_nll(pred, obs, lv, t([0, -1, 1]))
    assert float(got[0]) == pytest.approx(
        float(tobit_nll(t(6.0), t(7.0), t(0.0), t(0))))
    assert float(got[1]) == pytest.approx(
        float(tobit_nll(t(6.0), t(7.0), t(0.0), t(-1))))
    assert float(got[2]) == pytest.approx(
        float(tobit_nll(t(6.0), t(7.0), t(0.0), t(1))))


# --------------------------- warm-up loss --------------------------------
def test_warmup_loss_penalises_uncensored_symmetrically():
    from train import warmup_loss
    out = {"pKi": t([7.0, 5.0])}
    got = warmup_loss(out, t([6.0, 6.0]), t([0, 0]))
    assert float(got) == pytest.approx(1.0)  # mean of 1^2 and (-1)^2


def test_warmup_loss_ignores_upper_bound_when_prediction_is_below():
    """dir=-1 says the true pKi is at or below the bound, so predicting lower
    than the bound is consistent with it and must cost nothing."""
    from train import warmup_loss
    assert float(warmup_loss({"pKi": t([3.0])}, t([5.0]), t([-1]))) == 0.0
    # predicting ABOVE the bound is a violation and must cost
    assert float(warmup_loss({"pKi": t([7.0])}, t([5.0]), t([-1]))) == pytest.approx(4.0)


def test_warmup_loss_ignores_lower_bound_when_prediction_is_above():
    from train import warmup_loss
    assert float(warmup_loss({"pKi": t([9.0])}, t([7.0]), t([1]))) == 0.0
    assert float(warmup_loss({"pKi": t([5.0])}, t([7.0]), t([1]))) == pytest.approx(4.0)


def test_warmup_loss_does_not_touch_the_variance_head():
    """The whole point of stage 1: no sigma in the graph, so there is no
    escape hatch from learning the mean."""
    from train import warmup_loss
    lv = t([0.0, 0.0]).requires_grad_(True)
    out = {"pKi": t([7.0, 5.0]).requires_grad_(True), "log_var": lv}
    warmup_loss(out, t([6.0, 6.0]), t([0, -1])).backward()
    assert lv.grad is None or float(lv.grad.abs().sum()) == 0.0


# --------------------------- calibration ---------------------------------
def test_coverage_is_correct_for_a_well_calibrated_gaussian():
    rng = np.random.default_rng(0)
    n = 40_000
    sigma = np.full(n, 0.5)
    pred = rng.normal(6.5, 1.5, n)
    obs = pred + rng.normal(0, sigma)
    assert C.coverage(pred, obs, sigma, 0.90) == pytest.approx(0.90, abs=0.01)
    assert C.coverage(pred, obs, sigma, 0.50) == pytest.approx(0.50, abs=0.01)
    assert C.ece(pred, obs, sigma) < 0.01


def test_overconfident_model_undercovers():
    rng = np.random.default_rng(1)
    n = 20_000
    pred = rng.normal(6.5, 1.0, n)
    obs = pred + rng.normal(0, 1.0, n)
    stated = np.full(n, 0.25)  # four times too confident
    assert C.coverage(pred, obs, stated, 0.90) < 0.5
    assert C.ece(pred, obs, stated) > 0.2


def test_spearman_detects_a_useful_sigma_and_a_useless_one():
    rng = np.random.default_rng(2)
    n = 8_000
    true_sigma = rng.uniform(0.1, 1.5, n)
    pred = np.zeros(n)
    obs = rng.normal(0, true_sigma)

    good = C.spearman_sigma_error(pred, obs, true_sigma)
    useless = C.spearman_sigma_error(pred, obs, np.full(n, 0.5))
    assert good > 0.3, "a sigma equal to the truth must rank errors"
    assert math.isnan(useless) or abs(useless) < 0.05


def test_rmse_by_confidence_is_monotone_when_sigma_is_informative():
    rng = np.random.default_rng(3)
    n = 20_000
    true_sigma = rng.uniform(0.1, 2.0, n)
    pred = np.zeros(n)
    obs = rng.normal(0, true_sigma)
    bins = C.rmse_by_confidence(pred, obs, true_sigma, n_bins=4)
    assert len(bins) == 4
    rmses = [b["rmse"] for b in bins]
    assert rmses == sorted(rmses), "RMSE must rise with predicted sigma"


def test_report_flags_monotonicity_and_includes_sharpness():
    rng = np.random.default_rng(4)
    n = 5_000
    sigma = rng.uniform(0.2, 1.0, n)
    pred = rng.normal(6, 1, n)
    obs = pred + rng.normal(0, sigma)
    r = C.report(pred, obs, sigma)
    assert r["n"] == n
    assert r["rmse_monotone_in_sigma"] is True
    assert r["sharpness"] == pytest.approx(sigma.mean(), abs=1e-9)
    assert "coverage_90" in r and "spearman_sigma_error" in r
    assert isinstance(C.format_report(r), str)


def test_constant_huge_sigma_is_calibrated_but_unsharp():
    """Guards the trap the module docstring warns about: coverage alone can be
    bought with a large constant sigma, so sharpness must be reported too."""
    rng = np.random.default_rng(5)
    n = 10_000
    pred = np.zeros(n)
    obs = rng.normal(0, 0.4, n)
    huge = np.full(n, 5.0)
    assert C.coverage(pred, obs, huge, 0.90) > 0.99   # "calibrated" upward
    assert C.sharpness(huge) > 10 * C.sharpness(np.full(n, 0.4))
