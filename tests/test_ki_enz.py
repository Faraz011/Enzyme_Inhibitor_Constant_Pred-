"""Tests for the per-enzyme random intercept in the Ki model (component 3).

The reason this term exists rather than a free per-enzyme bias is a single
property: at n_t = 0 the offset is EXACTLY zero, so an enzyme that was never
measured falls back to the pooled prediction. The cold-isozyme split turns on
that zero, so it is pinned here first and hardest.

The rest guard the ways the closed form can be got wrong without failing
loudly: residuals that already contain the offsets (the solve then compounds
instead of converging), a row contributing to the offset applied to itself
(its own label leaks into its own prediction), and the offset landing on the
wrong side of the pH correction.
"""

import numpy as np
import pandas as pd
import pytest
import torch

import model as M
import train as T


def mk(n_enz=4, lam=10.0, **kw):
    torch.manual_seed(0)
    return M.KiModel(8, 16, hidden=32, proj=8, n_enz=n_enz, lam_enz=lam, **kw)


def fwd(m, n=6, enz=None, enz_offset=None, pH=7.4):
    torch.manual_seed(1)
    return m(torch.randn(n, 8), torch.randn(n, 16),
             torch.full((n,), 298.0), torch.full((n,), float(pH)),
             torch.ones(n, dtype=torch.bool), enz=enz, enz_offset=enz_offset)


# --------------------------------------------------------------- the zero
def test_unseen_enzyme_offset_is_exactly_zero():
    m = mk()
    # enzymes 0 and 1 have rows; 2 and 3 have none
    m.refresh_offsets(torch.tensor([3.0, 3.0, -1.0]), torch.tensor([0, 0, 1]))
    assert m.enz_b[2].item() == 0.0
    assert m.enz_b[3].item() == 0.0
    assert m.enz_n[2].item() == 0.0


def test_unseen_enzyme_prediction_equals_the_pooled_prediction():
    m = mk()
    m.refresh_offsets(torch.tensor([5.0, 5.0]), torch.tensor([0, 0]))
    pooled = fwd(m, enz=None)["pKi"]
    held_out = fwd(m, enz=torch.full((6,), 3, dtype=torch.long))["pKi"]
    assert torch.allclose(pooled, held_out, atol=0, rtol=0)


# ------------------------------------------------------- the shrinkage form
def test_offset_is_sum_of_residuals_over_n_plus_lambda():
    m = mk(lam=10.0)
    m.refresh_offsets(torch.tensor([1.0, 1.0, -2.0, -2.0]),
                      torch.tensor([0, 0, 1, 1]))
    assert m.enz_b[0].item() == pytest.approx(2.0 / 12.0)
    assert m.enz_b[1].item() == pytest.approx(-4.0 / 12.0)


def test_larger_lambda_shrinks_harder():
    r, e = torch.tensor([2.0, 2.0]), torch.tensor([0, 0])
    a, b = mk(lam=1.0), mk(lam=100.0)
    a.refresh_offsets(r, e)
    b.refresh_offsets(r, e)
    assert abs(a.enz_b[0]) > abs(b.enz_b[0])


def test_more_rows_move_the_offset_closer_to_the_local_mean():
    """The n-dependence is the point: nobody tunes a schedule."""
    few, many = mk(lam=10.0), mk(lam=10.0)
    few.refresh_offsets(torch.tensor([1.0, 1.0]), torch.tensor([0, 0]))
    many.refresh_offsets(torch.ones(200), torch.zeros(200, dtype=torch.long))
    assert few.enz_b[0].item() < 0.2            # 2/12
    assert many.enz_b[0].item() > 0.9           # 200/210, near the mean of 1.0


# ------------------------------------------------------------------- the LOO
def test_loo_offset_excludes_the_rows_own_residual():
    m = mk(lam=10.0)
    r = torch.tensor([1.0, 3.0])
    e = torch.tensor([0, 0])
    loo = m.loo_offsets(r, e)
    # row 0 sees only row 1's residual, over (n - 1) + lam = 1 + 10 = 11
    assert loo[0].item() == pytest.approx(3.0 / 11.0)
    assert loo[1].item() == pytest.approx(1.0 / 11.0)
    # and both are pulled further toward zero than the all-rows offset, since
    # they are one residual short over almost the same denominator
    m.refresh_offsets(r, e)
    assert abs(loo[0].item()) < abs(m.enz_b[0].item()) + 1e-9


def test_loo_offset_of_a_single_row_enzyme_is_zero():
    """At n_t = 1 the non-LOO offset would be (y - f)/(1 + lam): partly the
    answer. Dropping the row leaves nothing, so the offset must vanish."""
    m = mk(lam=10.0)
    loo = m.loo_offsets(torch.tensor([4.0]), torch.tensor([0]))
    assert loo[0].item() == pytest.approx(0.0)


def test_loo_is_not_the_table():
    m = mk(lam=10.0)
    r, e = torch.tensor([1.0, 3.0]), torch.tensor([0, 0])
    m.refresh_offsets(r, e)
    assert m.enz_b[0].item() == pytest.approx(4.0 / 12.0)
    assert m.loo_offsets(r, e)[0].item() != pytest.approx(4.0 / 12.0)


# -------------------------------------------------------------- the plumbing
def test_n_enz_zero_means_no_offset_at_all():
    m = mk(n_enz=0)
    out = fwd(m, enz=torch.zeros(6, dtype=torch.long))
    assert out["b_enz"] is None
    assert m.enz_summary() == {"n_enz": 0}


def test_enz_offset_argument_overrides_the_table():
    m = mk()
    m.refresh_offsets(torch.tensor([9.0, 9.0]), torch.tensor([0, 0]))
    ez = torch.zeros(6, dtype=torch.long)
    table = fwd(m, enz=ez)["pKi"]
    given = fwd(m, enz=ez, enz_offset=torch.full((6,), 0.5))["pKi"]
    assert not torch.allclose(table, given)
    assert torch.allclose(given - table, torch.full((6,), 0.5) - m.enz_b[0],
                          atol=1e-6)


def test_offset_is_additive_on_pKi():
    m = mk()
    ez = torch.zeros(6, dtype=torch.long)
    base = fwd(m, enz=ez)["pKi"]                       # offsets still zero
    shifted = fwd(m, enz=ez, enz_offset=torch.full((6,), 0.25))["pKi"]
    assert torch.allclose(shifted - base, torch.full((6,), 0.25), atol=1e-6)


def test_offset_sits_inside_the_pH_correction_not_beside_it():
    """It is a property of the enzyme, so Dixon-Webb must apply on top of it."""
    m = mk(use_pH_layer=True, heteroscedastic=False)
    ez = torch.zeros(6, dtype=torch.long)
    base = fwd(m, enz=ez, pH=9.0)
    shifted = fwd(m, enz=ez, enz_offset=torch.full((6,), 0.3), pH=9.0)
    # pKa1/pKa2 are read off the trunk, which the offset does not touch, so
    # the correction is unchanged and the shift passes through exactly
    assert torch.allclose(base["pKa1"], shifted["pKa1"])
    assert torch.allclose(shifted["pKi"] - base["pKi"],
                          torch.full((6,), 0.3), atol=1e-6)


def test_refresh_is_idempotent_on_the_same_residuals():
    """Guards the compounding bug: refreshing twice with the pooled residuals
    must not accumulate."""
    m = mk(lam=10.0)
    r, e = torch.tensor([1.0, 1.0]), torch.tensor([0, 0])
    m.refresh_offsets(r, e)
    first = m.enz_b.clone()
    m.refresh_offsets(r, e)
    assert torch.allclose(first, m.enz_b)


# ------------------------------------------------------- the enzyme key
def _frame():
    return pd.DataFrame(dict(
        sequence=["AAA", "AAA", "BBB", "CCC", "DDD"],
        smiles=["C", "CC", "C", "CC", "C"],
        pKi=[7.0, 8.0, 6.0, 9.0, 5.0],
        T_K=[298.0] * 5, pH=[7.4] * 5, pH_observed=[True] * 5,
        censor_dir=[0] * 5,
        isozyme=["CA IX", "CA IX", "CA II", None, None],
    ))


def _batcher(df):
    seqs = sorted(df.sequence.unique())
    ligs = sorted(df.smiles.unique())
    seq_tab = np.zeros((len(seqs), 8), np.float32)
    lig_tab = np.zeros((len(ligs), 16), np.float32)
    return T.Batcher(df, seq_tab, {s: i for i, s in enumerate(seqs)},
                     lig_tab, {l: i for i, l in enumerate(ligs)})


def test_enzyme_key_uses_the_isozyme_label_where_present():
    b = _batcher(_frame())
    # the two CA IX rows share a level despite differing ligands
    assert b.enz[0] == b.enz[1]
    # CA II is its own level
    assert b.enz[2] != b.enz[0]


def test_unmapped_rows_fall_back_to_their_own_sequence():
    b = _batcher(_frame())
    # rows 3 and 4 have no isozyme and different sequences -> different levels
    assert b.enz[3] != b.enz[4]
    assert b.n_enz == 4          # CA IX, CA II, seq:CCC, seq:DDD


def test_two_constructs_of_one_isozyme_share_a_level():
    """Keying on raw sequence would let a second construct of the held-out
    isozyme keep a non-zero offset, which breaks the cold-isozyme split."""
    df = _frame()
    df.loc[2, ["sequence", "isozyme"]] = ["ZZZ", "CA IX"]
    b = _batcher(df)
    assert b.enz[0] == b.enz[2]
