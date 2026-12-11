"""Tests for the Branch C model.

The pKa ordering test is the important one: under Branch C the ordering bound
is the only non-trivial physics constraint left (PHASE0B_FINDINGS §12), and it
is enforced by construction rather than by a penalty, so it must hold for
arbitrary head outputs rather than merely be discouraged.
"""

import math

import pytest
import torch

from features import MORGAN_BITS, PROTEIN_DIM
from model import KiModel, count_params

B = 16


def inputs(n=B):
    return (torch.rand(n, PROTEIN_DIM),
            torch.randint(0, 2, (n, MORGAN_BITS)).float(),
            torch.full((n,), 298.15),
            torch.full((n,), 7.4),
            torch.ones(n, dtype=torch.bool))


def test_forward_shapes_and_keys():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    out = m(*inputs())
    assert out["pKi"].shape == (B,)
    assert out["log_var"].shape == (B,)
    assert out["dG"].shape == (B,)


def test_initialises_at_population_mean_and_noise_floor():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    out = m(*inputs())
    assert out["pKi"].allclose(torch.full((B,), 6.9), atol=1e-4)
    sigma = torch.exp(0.5 * out["log_var"])
    assert sigma.allclose(torch.full((B,), 0.5), atol=1e-4)


def test_pka_ordering_holds_by_construction_for_arbitrary_heads():
    """pKa1 < pKa2 must hold however the heads are driven - that is the point
    of constructing pKa2 as pKa1 + positive gap instead of penalising."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True)
    torch.manual_seed(0)
    with torch.no_grad():
        for h in (m.head_pka1, m.head_pka2):
            h.weight.normal_(0, 5.0)   # deliberately wild
            h.bias.normal_(0, 5.0)
    for _ in range(20):
        out = m(*inputs(64))
        assert (out["pKa2"] > out["pKa1"]).all(), "ordering violated"
        assert (out["pKa2"] - out["pKa1"] >= 0.5 - 1e-5).all()
        assert (out["pKa1"] >= 2.0).all() and (out["pKa2"] <= 12.0 + 1e-5).all()


def test_pH_layer_lowers_pKi_and_only_where_observed():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True)
    p, l, T, pH, _ = inputs()
    obs = torch.zeros(B, dtype=torch.bool)
    obs[: B // 2] = True
    # pH far from the optimum, so the correction is large where it applies
    out = m(p, l, T, torch.full((B,), 3.0), obs)
    base = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True)
    base.load_state_dict(m.state_dict())
    out_off = base(p, l, T, torch.full((B,), 3.0), torch.zeros(B, dtype=torch.bool))
    # observed rows are pushed down; unobserved rows are untouched
    assert (out["pKi"][: B // 2] < out_off["pKi"][: B // 2]).all()
    assert torch.allclose(out["pKi"][B // 2:], out_off["pKi"][B // 2:], atol=1e-6)


def test_conditions_do_not_enter_the_trunk_when_pH_layer_is_used():
    """The organizing principle: with the physics layer on, the encoder sees
    only enzyme and ligand."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True, use_conditions=True)
    first = m.trunk[0]
    assert first.in_features == 2 * 256, "a condition leaked into the trunk"


def test_conditions_enter_as_features_when_pH_layer_is_off():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=False, use_conditions=True)
    assert m.trunk[0].in_features == 2 * 256 + 2


def test_homoscedastic_variant_emits_zero_log_var():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, heteroscedastic=False)
    out = m(*inputs())
    assert m.head_logvar is None and m.sigma_trunk is None
    assert torch.allclose(out["log_var"], torch.zeros(B))
    assert m.variance_parameters() == []


def test_variance_has_its_own_trunk_not_a_linear_readout():
    """A linear sigma head on the mean's representation cannot express
    input-dependent variance; measured sigma span collapsed to 1.17x with
    rho(sigma,|err|) = 0.03 (PHASE0B_FINDINGS §15)."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    assert m.sigma_trunk is not None
    # the sigma path must not be a single linear layer
    assert len(m.variance_parameters()) > 2
    # and it must be far smaller than the mean trunk
    n_sig = sum(p.numel() for p in m.variance_parameters())
    n_all = count_params(m)
    assert 0 < n_sig < 0.25 * n_all


def test_variance_parameters_are_disjoint_from_the_mean_path():
    """Stage 2 freezes the mean and trains these; the sets must not overlap or
    the variance would drag the mean with it."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True)
    var_ids = {id(p) for p in m.variance_parameters()}
    mean_ids = {id(p) for n, p in m.named_parameters()
                if not n.startswith(("sigma_trunk", "head_logvar"))}
    assert var_ids and not (var_ids & mean_ids)


def test_freezing_the_mean_leaves_only_sigma_trainable():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    for p in m.parameters():
        p.requires_grad_(False)
    for p in m.variance_parameters():
        p.requires_grad_(True)
    out = m(*inputs())
    (out["pKi"].sum() + out["log_var"].sum()).backward()
    assert m.head_logvar.weight.grad is not None
    assert m.head_mean.weight.grad is None, "the mean path moved in stage 2"


def test_sigma_varies_with_input_once_the_trunk_is_trained():
    """With a non-degenerate sigma trunk, sigma must actually depend on the
    input - a constant sigma cannot rank errors however well calibrated."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    torch.manual_seed(0)
    with torch.no_grad():
        for p in m.variance_parameters():
            p.normal_(0, 0.5)
    out = m(*inputs(128))
    sd = torch.exp(0.5 * out["log_var"])
    assert sd.std() > 1e-3, "sigma is constant across inputs"


def test_log_var_is_clamped():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    with torch.no_grad():
        m.head_logvar.bias.fill_(50.0)
    out = m(*inputs())
    assert out["log_var"].max() <= 4.0 + 1e-6
    with torch.no_grad():
        m.head_logvar.bias.fill_(-50.0)
    out = m(*inputs())
    assert out["log_var"].min() >= -6.0 - 1e-6


def test_dG_is_negative_for_a_plausible_pKi():
    """Under Branch C dG is a rescaling of pKi, so ReLU(dG) can never fire -
    which is exactly why the sign bound was dropped (findings §12)."""
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    out = m(*inputs())
    assert (out["dG"] < 0).all()


def test_gradients_reach_every_head():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS, use_pH_layer=True)
    out = m(*inputs())
    (out["pKi"].sum() + out["log_var"].sum()).backward()
    for name, p in m.named_parameters():
        assert p.grad is not None, f"no grad for {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite grad for {name}"


def test_param_count_is_reported():
    m = KiModel(PROTEIN_DIM, MORGAN_BITS)
    assert count_params(m) > 0
