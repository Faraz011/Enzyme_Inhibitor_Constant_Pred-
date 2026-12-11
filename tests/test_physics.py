"""The six unit tests mandated by stage2-ki-bindingdb-plan.md §5, plus the
three Cheng-Prusoff limiting cases from physics-loss-design.md §3.

Written before any training, as both plans require.
"""

import math

import pytest
import torch

import physics as P
from losses import hetero_nll

torch.manual_seed(0)
DT = torch.float64


def t(x):
    return torch.tensor(x, dtype=DT)


# --- Test 1: dCp = 0 reduces to linear van 't Hoff -------------------------
def test_dCp_zero_is_linear_vant_hoff():
    dH0 = t([-40.0, -25.0, -60.0])
    dS0 = t([-50.0, 10.0, -120.0])
    dCp = torch.zeros(3, dtype=DT)
    T = t([288.15, 298.15, 310.15])

    got = P.ln_Ki(dH0, dS0, dCp, T)
    expected = dH0 / (P.R * T) - (dS0 * 1e-3) / P.R

    assert torch.allclose(got, expected, atol=1e-12)


def test_dCp_zero_linear_in_inverse_T():
    """With dCp = 0, ln Ki must be exactly affine in 1/T."""
    dH0, dS0, dCp = t(-45.0), t(-30.0), t(0.0)
    inv_T = torch.linspace(1 / 320.0, 1 / 280.0, 7, dtype=DT)
    lnK = P.ln_Ki(dH0, dS0, dCp, 1.0 / inv_T)
    second_diff = lnK[2:] - 2 * lnK[1:-1] + lnK[:-2]
    assert second_diff.abs().max() < 1e-10


# --- Test 2: pH correction minimised at (pKa1+pKa2)/2 ----------------------
def test_pH_correction_minimised_at_midpoint():
    pKa1, pKa2 = t(5.0), t(9.0)
    mid = (pKa1 + pKa2) / 2

    grid = torch.linspace(3.0, 11.0, 801, dtype=DT)
    corr = P.pH_correction(pKa1, pKa2, grid)
    argmin = grid[corr.argmin()]

    assert torch.allclose(argmin, mid, atol=1e-2)
    # and the analytic minimum is below every neighbour
    at_mid = P.pH_correction(pKa1, pKa2, mid)
    assert at_mid <= corr.min() + 1e-12


def test_pH_correction_is_nonnegative_and_raises_Ki():
    """Ki_app >= Ki always: the correction can only weaken apparent binding."""
    pKa1, pKa2 = t(6.0), t(8.5)
    grid = torch.linspace(2.0, 12.0, 201, dtype=DT)
    assert (P.pH_correction(pKa1, pKa2, grid) >= 0).all()


# --- Test 3: 1 log10 Ki unit <-> 5.71 kJ/mol at 298 K ----------------------
def test_one_log_unit_is_5p71_kJ_per_mol():
    assert P.KJ_PER_LOG10_AT_T0 == pytest.approx(5.71, abs=0.01)
    # and 1.364 kcal/mol
    assert P.KJ_PER_LOG10_AT_T0 / 4.184 == pytest.approx(1.364, abs=0.005)


def test_dG_matches_minus_2303_RT_pKi():
    """physics-loss-design §1: dG_bind = -2.303*R*T*pKi."""
    dH0, dS0, dCp = t(-45.0), t(-20.0), t(-1.5)
    T = t(298.15)
    lnK = P.ln_Ki(dH0, dS0, dCp, T)
    pKi = P.pKi_from_ln_Ki(lnK)
    assert torch.allclose(
        P.dG(dH0, dS0, dCp, T), -math.log(10) * P.R * T * pKi, atol=1e-12
    )


# --- Test 4: gradients reach all six heads on a multi-T batch --------------
def test_gradients_reach_all_six_heads():
    n = 16
    heads = {
        "dH0": torch.randn(n, dtype=DT, requires_grad=True),
        "dS0": torch.randn(n, dtype=DT, requires_grad=True),
        # NB parentheses: `-x.requires_grad_(True)` would negate *after*
        # setting the flag, producing a non-leaf whose .grad stays None.
        "dCp": (-torch.rand(n, dtype=DT)).requires_grad_(True),
        "pKa1": (4 + torch.rand(n, dtype=DT)).requires_grad_(True),
        "pKa2": (9 + torch.rand(n, dtype=DT)).requires_grad_(True),
        "log_var": torch.zeros(n, dtype=DT, requires_grad=True),
    }
    # genuinely multi-temperature and multi-pH batch
    T = t([288.15, 298.15, 303.15, 310.15]).repeat(4)
    pH = t([6.0, 7.4, 8.0, 9.0]).repeat(4)
    mask = torch.ones(n, dtype=DT)

    lnK = P.ln_Ki_app(
        heads["dH0"], heads["dS0"], heads["dCp"],
        heads["pKa1"], heads["pKa2"], T, pH, mask,
    )
    pKi = P.pKi_from_ln_Ki(lnK)
    obs = torch.full((n,), 6.0, dtype=DT)
    hetero_nll(pKi, obs, heads["log_var"]).mean().backward()

    for name, h in heads.items():
        assert h.grad is not None, f"no grad for {name}"
        assert torch.isfinite(h.grad).all(), f"non-finite grad for {name}"
        assert h.grad.abs().sum() > 0, f"zero grad for {name}"


# --- Test 5: monotonicity, d lnKi / d(1/T) has the sign of dH -------------
@pytest.mark.parametrize("dH0_val", [-60.0, -10.0, 15.0, 40.0])
@pytest.mark.parametrize("dCp_val", [0.0, -1.5, -4.0])
def test_vant_hoff_slope_sign_follows_dH(dH0_val, dCp_val):
    dH0, dS0, dCp = t(dH0_val), t(-25.0), t(dCp_val)
    T = t(298.15).requires_grad_(False)

    inv_T = (1.0 / T).clone().requires_grad_(True)
    lnK = P.ln_Ki(dH0, dS0, dCp, 1.0 / inv_T)
    (slope,) = torch.autograd.grad(lnK, inv_T)

    dH_at_T = dH0 + dCp * (T - P.T0)
    # analytic result: the dCp terms cancel exactly, slope = dH(T)/R
    assert torch.allclose(slope, dH_at_T / P.R, atol=1e-8)
    assert torch.allclose(slope, P.dln_Ki_d_inv_T(dH0, dCp, T), atol=1e-8)
    assert torch.sign(slope) == torch.sign(dH_at_T)


# --- Test 6: pH_mask = 0 exactly removes the pH term ----------------------
def test_pH_mask_zero_removes_pH_term():
    n = 8
    dH0, dS0, dCp = torch.randn(n, dtype=DT), torch.randn(n, dtype=DT), -torch.rand(n, dtype=DT)
    pKa1, pKa2 = 4 + torch.rand(n, dtype=DT), 9 + torch.rand(n, dtype=DT)
    T = t(298.15).expand(n)
    pH = t(float("nan")).expand(n)  # sentinel: pH genuinely absent

    masked = P.ln_Ki_app(dH0, dS0, dCp, pKa1, pKa2, T, pH, torch.zeros(n, dtype=DT))
    bare = P.ln_Ki(dH0, dS0, dCp, T)

    assert torch.isfinite(masked).all(), "masked branch must not produce NaN"
    assert torch.allclose(masked, bare, atol=1e-12)


def test_pH_mask_one_keeps_pH_term():
    dH0, dS0, dCp = t(-40.0), t(-20.0), t(-1.0)
    pKa1, pKa2, T, pH = t(5.0), t(9.0), t(298.15), t(6.5)
    on = P.ln_Ki_app(dH0, dS0, dCp, pKa1, pKa2, T, pH, t(1.0))
    off = P.ln_Ki(dH0, dS0, dCp, T)
    assert on > off


# --- Cheng-Prusoff limiting cases (physics-loss-design §3) ----------------
def test_cheng_prusoff_competitive_limit():
    """Kiu -> inf : IC50 = Kic*(1 + [S]/Km)."""
    Kic, S, Km = t(10.0), t(50.0), t(25.0)
    Kiu = t(1e12)
    got = P.ic50(Kic, Kiu, S, Km)
    assert torch.allclose(got, Kic * (1 + S / Km), rtol=1e-9)


def test_cheng_prusoff_uncompetitive_limit():
    """Kic -> inf : IC50 = Kiu*(1 + Km/[S])."""
    Kiu, S, Km = t(10.0), t(50.0), t(25.0)
    Kic = t(1e12)
    got = P.ic50(Kic, Kiu, S, Km)
    assert torch.allclose(got, Kiu * (1 + Km / S), rtol=1e-9)


def test_cheng_prusoff_noncompetitive_limit():
    """Kic = Kiu = Ki : IC50 = Ki, for any [S] and Km."""
    Ki = t(7.3)
    for S_val, Km_val in [(1.0, 1.0), (50.0, 25.0), (0.1, 900.0)]:
        got = P.ic50(Ki, Ki, t(S_val), t(Km_val))
        assert torch.allclose(got, Ki, rtol=1e-10)


# --- the module must stay parameter-free ----------------------------------
def test_physics_module_has_no_learnable_parameters():
    """stage2 §12: physics.py must have zero learnable parameters."""
    import inspect

    offenders = []
    for name, obj in vars(P).items():
        if isinstance(obj, torch.nn.Module):
            offenders.append(name)
        elif isinstance(obj, torch.nn.Parameter):
            offenders.append(name)
        elif isinstance(obj, torch.Tensor) and obj.requires_grad:
            offenders.append(name)
        elif inspect.isclass(obj) and issubclass(obj, torch.nn.Module):
            offenders.append(name)
    assert offenders == [], f"learnable state in physics.py: {offenders}"
