"""Tests for the hierarchical random effect -- framework components 3 and 4.

The test that matters is `test_slope_term_cannot_recover_an_offset`. The
original estimator was a random SLOPE only, on a feature matrix with every
constant column dropped, and both its callers' docstrings claimed it had a
per-group intercept. Nothing caught that, so the claim stood for the whole
experiment. This file makes the distinction executable: a per-group constant
in the data is recoverable by the intercept term and is NOT recoverable by the
slope term, however generous its penalty.
"""

import numpy as np
import pytest
import torch

import hier
from itc_model import loo_intercepts, shrunk_intercepts


# --------------------------------------------------------------------------
# the shrinkage estimator
# --------------------------------------------------------------------------

def test_unseen_group_gets_exactly_zero():
    """An enzyme with no rows must fall back to the pooled prediction.

    Not approximately: exactly. This is what lets a trained model serve a
    brand-new enzyme without fine-tuning, and what makes the n=0 column of
    the few-shot curve the pooled number rather than something arbitrary.
    """
    r = torch.tensor([1.0, 3.0, -2.0])
    e = torch.tensor([0, 0, 1])
    tab, cnt, _ = shrunk_intercepts(r, e, 4, lam=2.0)
    assert tab[2].item() == 0.0
    assert tab[3].item() == 0.0
    assert cnt[2].item() == 0.0


def test_shrinkage_formula():
    r = torch.tensor([1.0, 3.0, -2.0, 0.0])
    e = torch.tensor([0, 0, 1, 1])
    tab, cnt, s = shrunk_intercepts(r, e, 2, lam=2.0)
    # group 0: sum 4, n 2 -> 4 / (2 + 2)
    assert tab[0].item() == pytest.approx(1.0)
    # group 1: sum -2, n 2 -> -2 / (2 + 2)
    assert tab[1].item() == pytest.approx(-0.5)
    assert s.tolist() == [4.0, -2.0]
    assert cnt.tolist() == [2.0, 2.0]


def test_shrinkage_is_monotone_in_group_size():
    """More rows must move the offset further from 0 and closer to the local
    mean, with no schedule tuned by hand. That N-dependence is the property
    the old fixed-penalty curve did not have."""
    prev = 0.0
    for n in (1, 2, 5, 20, 200):
        r = torch.ones(n)
        e = torch.zeros(n, dtype=torch.long)
        tab, _, _ = shrunk_intercepts(r, e, 1, lam=10.0)
        assert tab[0].item() > prev
        prev = tab[0].item()
    assert prev < 1.0                      # never overshoots the local mean
    assert prev == pytest.approx(200 / 210)


def test_masked_rows_do_not_contribute():
    r = torch.tensor([1.0, 99.0])
    e = torch.tensor([0, 0])
    m = torch.tensor([1.0, 0.0])
    tab, cnt, _ = shrunk_intercepts(r, e, 1, lam=1.0, mask=m)
    assert cnt[0].item() == 1.0
    assert tab[0].item() == pytest.approx(0.5)


def test_loo_excludes_the_row_itself():
    r = torch.tensor([1.0, 3.0])
    e = torch.tensor([0, 0])
    loo = loo_intercepts(r, e, 1, lam=2.0)
    # row 0 sees only row 1's residual: 3 / (1 + 2)
    assert loo[0].item() == pytest.approx(1.0)
    assert loo[1].item() == pytest.approx(1.0 / 3.0)


def test_loo_of_a_lone_row_is_zero():
    """One row carries no leave-one-out information, so it must get no offset.

    Without this, a group of size one would have its own label fed back into
    its own prediction and the training loss would be optimistically biased.
    """
    r = torch.tensor([5.0])
    e = torch.tensor([0])
    assert loo_intercepts(r, e, 1, lam=2.0)[0].item() == 0.0


# --------------------------------------------------------------------------
# the kernel estimator
# --------------------------------------------------------------------------

def synthetic(n_per=40, n_groups=4, bits=60, offset=2.0, seed=0):
    """Sparse binary features like Morgan bits, plus a per-group constant.

    Every constant column is dropped, as both experiments do, so there is no
    feature a slope can use to express the offset.
    """
    rng = np.random.default_rng(seed)
    n = n_per * n_groups
    X = (rng.random((n, bits)) < 0.15).astype(np.float64)
    X = X[:, X.std(0) > 0]
    beta = rng.normal(0, 0.3, X.shape[1])
    g = np.repeat(np.arange(n_groups), n_per)
    b = np.linspace(-offset, offset, n_groups)
    y = X @ beta + b[g] + rng.normal(0, 0.1, n)
    G = X @ X.T
    S = (g[:, None] == g[None, :]).astype(np.float64)
    return G, S, y, g


def split(G, S, y, g, hold=0.3, seed=1):
    rng = np.random.default_rng(seed)
    te = rng.random(len(y)) < hold
    tr = ~te
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    return (G[np.ix_(itr, itr)], S[np.ix_(itr, itr)],
            G[np.ix_(ite, itr)], S[np.ix_(ite, itr)], y[itr], y[ite])


def test_off_switches_reproduce_the_pooled_fit():
    """With both enzyme terms off the estimator must be plain ridge, so the
    baselines really are inside the grid and a win is a win over them."""
    G, S, y, g = synthetic()
    Gtr, Str, Gte, Ste, ytr, yte = split(G, S, y, g)
    with_s = hier.fit_predict(Gtr, Str, Gte, Ste, ytr, 10.0, hier.OFF, hier.OFF)
    # the same thing with S replaced by zeros: no enzyme structure at all
    Z = np.zeros_like(Str)
    Zte = np.zeros_like(Ste)
    plain = hier.fit_predict(Gtr, Z, Gte, Zte, ytr, 10.0, hier.OFF, hier.OFF)
    assert np.allclose(with_s, plain, atol=2e-3)


def test_intercept_term_recovers_a_group_offset():
    G, S, y, g = synthetic()
    Gtr, Str, Gte, Ste, ytr, yte = split(G, S, y, g)
    pooled = hier.fit_predict(Gtr, Str, Gte, Ste, ytr,
                              10.0, hier.OFF, hier.OFF)
    withb = hier.fit_predict(Gtr, Str, Gte, Ste, ytr, 10.0, hier.OFF, 1.0)
    assert hier.rmse(withb, yte) < 0.5 * hier.rmse(pooled, yte)


def test_slope_term_cannot_recover_an_offset():
    """The regression guard for the bug this module was written to fix.

    A per-group constant is not in the span of per-group slopes on a feature
    matrix with no constant column. So no setting of lam_d may come close to
    what the intercept term achieves -- if this test ever passes trivially,
    the features have acquired a constant column and the two terms are no
    longer distinguishable.
    """
    G, S, y, g = synthetic()
    Gtr, Str, Gte, Ste, ytr, yte = split(G, S, y, g)
    withb = hier.rmse(
        hier.fit_predict(Gtr, Str, Gte, Ste, ytr, 10.0, hier.OFF, 1.0), yte)
    best_slope = min(
        hier.rmse(hier.fit_predict(Gtr, Str, Gte, Ste, ytr,
                                   10.0, ld, hier.OFF), yte)
        for ld in (0.03, 0.3, 3.0, 30.0, 300.0))
    assert withb < best_slope


def test_hier_beats_both_when_group_offsets_dominate():
    """On data whose group offsets dominate, predicting each group's own mean
    beats a pooled fit -- and the hierarchical estimator must beat both.

    Note what this does NOT claim. On the real CA IX data a pooled Morgan
    ridge still loses to a constant at N=0 (0.630 against 0.602), and the
    intercept cannot rescue that, because at N=0 it is correctly zero. That
    gap is a statement about the feature representation, not about the
    estimator. What the intercept fixes is the behaviour once rows exist.
    """
    G, S, y, g = synthetic(offset=3.0)
    rng = np.random.default_rng(1)
    te = rng.random(len(y)) < 0.3
    tr = ~te
    itr, ite = np.flatnonzero(tr), np.flatnonzero(te)
    blocks = (G[np.ix_(itr, itr)], S[np.ix_(itr, itr)],
              G[np.ix_(ite, itr)], S[np.ix_(ite, itr)])
    means = np.array([y[tr & (g == k)].mean() for k in range(4)])
    r_mean = hier.rmse(means[g[te]], y[te])
    r_pool = hier.rmse(hier.fit_predict(*blocks, y[tr], 10.0,
                                        hier.OFF, hier.OFF), y[te])
    r_hier = hier.rmse(hier.fit_predict(*blocks, y[tr], 10.0, 3.0, 1.0),
                       y[te])
    assert r_mean < r_pool
    assert r_hier < r_mean


def test_weights_scale_a_row_like_duplication():
    """Inverse-variance weighting is what puts TSA rows on the ITC scale, so
    a weight of 1 must leave the solve untouched and a weight near 0 must
    remove the row's influence."""
    G, S, y, g = synthetic()
    Gtr, Str, Gte, Ste, ytr, yte = split(G, S, y, g)
    base = hier.fit_predict(Gtr, Str, Gte, Ste, ytr, 10.0, 3.0, 1.0)
    ones = hier.fit_predict(Gtr, Str, Gte, Ste, ytr, 10.0, 3.0, 1.0,
                            w_tr=np.ones(len(ytr)))
    assert np.allclose(base, ones)

    spoiled = ytr.copy()
    spoiled[0] += 50.0
    w = np.ones(len(ytr))
    w[0] = 1e-8
    muted = hier.fit_predict(Gtr, Str, Gte, Ste, spoiled, 10.0, 3.0, 1.0,
                             w_tr=w)
    loud = hier.fit_predict(Gtr, Str, Gte, Ste, spoiled, 10.0, 3.0, 1.0)
    assert hier.rmse(muted, yte) < hier.rmse(loud, yte)
