"""Parameter-free physics layers for Ki prediction.

This module MUST contain zero learnable parameters.

    stage2-ki-bindingdb-plan.md §12:
    "physics.py must have zero learnable parameters. If a parameter creeps
     in there, the central claim is compromised."

The organizing principle (stage2 §5, experiment-plan §4): conditions never
enter the network. The encoder sees enzyme + ligand only and emits
condition-independent thermodynamic parameters. Temperature, pH, [S] and Km
enter exclusively through the closed-form functions below.

Sign conventions (physics-loss-design §1), Ki as a *dissociation* constant in
molar units:

    dG(T) = R*T*ln Ki(T)                 Gibbs-Boltzmann
    dG(T) = dH(T) - T*dS(T)              Gibbs
    dH(T) = dH0 + dCp*(T - T0)           Kirchhoff
    dS(T) = dS0 + dCp*ln(T/T0)           Kirchhoff

giving the master equation

    ln Ki(T) = [dH0 + dCp*(T-T0)]/(R*T) - [dS0 + dCp*ln(T/T0)]/R

Units: dH0 kJ/mol, dS0 J/mol/K, dCp kJ/mol/K, T kelvin.
"""

from __future__ import annotations

import math

import torch

# Physical constants ---------------------------------------------------------
R = 8.314462618e-3  # kJ/mol/K  (gas constant)
T0 = 298.15  # K        (reference temperature)
LN10 = math.log(10.0)

# 1 log10 unit of Ki at 298.15 K, in kJ/mol. physics-loss-design §1 quotes
# 5.71 kJ/mol = 1.364 kcal/mol.
KJ_PER_LOG10_AT_T0 = R * T0 * LN10


def ln_Ki(
    dH0: torch.Tensor,
    dS0: torch.Tensor,
    dCp: torch.Tensor,
    T: torch.Tensor,
) -> torch.Tensor:
    """van 't Hoff + Kirchhoff. Returns ln Ki with Ki in molar.

    dCp = 0 recovers the linear van 't Hoff form
        ln Ki = dH0/(R*T) - dS0/R
    """
    dH = dH0 + dCp * (T - T0)
    dS = dS0 * 1e-3 + dCp * torch.log(T / T0)  # dS0 J->kJ
    return (dH - T * dS) / (R * T)  # = dG/(R*T)


def dG(
    dH0: torch.Tensor,
    dS0: torch.Tensor,
    dCp: torch.Tensor,
    T: torch.Tensor,
) -> torch.Tensor:
    """Binding free energy in kJ/mol at temperature T. dG < 0 for a binder."""
    return R * T * ln_Ki(dH0, dS0, dCp, T)


def pH_correction(
    pKa1: torch.Tensor,
    pKa2: torch.Tensor,
    pH: torch.Tensor,
) -> torch.Tensor:
    """log of the Dixon-Webb bell-shaped two-ionization factor.

    Binding competent only in the middle protonation state:

        f(pH)  = 1 / (1 + 10^(pKa1-pH) + 10^(pH-pKa2))
        Ki_app = Ki / f(pH)

    so the additive correction to ln Ki is

        ln(1 + 10^(pKa1-pH) + 10^(pH-pKa2))

    which is minimised at pH = (pKa1 + pKa2)/2.
    """
    return torch.log1p(
        torch.pow(10.0, pKa1 - pH) + torch.pow(10.0, pH - pKa2)
    )


def ln_Ki_app(
    dH0: torch.Tensor,
    dS0: torch.Tensor,
    dCp: torch.Tensor,
    pKa1: torch.Tensor,
    pKa2: torch.Tensor,
    T: torch.Tensor,
    pH: torch.Tensor,
    pH_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apparent ln Ki at (T, pH).

    pH_mask is 1.0 where pH was actually recorded and 0.0 where it was
    imputed. A mask of 0 removes the pH term exactly, which is the
    "fall back to f = 1" rule in physics-loss-design §2.
    """
    base = ln_Ki(dH0, dS0, dCp, T)
    if pH_mask is None:
        return base + pH_correction(pKa1, pKa2, pH)
    # Keep the masked branch free of NaNs even when pH is a sentinel value.
    safe_pH = torch.where(pH_mask > 0, pH, torch.full_like(pH, 7.4))
    return base + pH_correction(pKa1, pKa2, safe_pH) * pH_mask


def pKi_from_ln_Ki(lnKi: torch.Tensor) -> torch.Tensor:
    """pKi = -log10 Ki, with Ki in molar."""
    return -lnKi / LN10


def ln_Ki_from_pKi(pKi: torch.Tensor) -> torch.Tensor:
    return -pKi * LN10


def ic50(
    Kic: torch.Tensor,
    Kiu: torch.Tensor,
    S: torch.Tensor,
    Km: torch.Tensor,
) -> torch.Tensor:
    """Generalised Cheng-Prusoff relation covering all reversible mechanisms.

        IC50 = ([S] + Km) / (Km/Kic + [S]/Kiu)

    Limiting cases (see tests):
      Kiu -> inf  competitive    IC50 = Kic*(1 + [S]/Km)
      Kic -> inf  uncompetitive  IC50 = Kiu*(1 + Km/[S])
      Kic = Kiu   non-competitive IC50 = Ki
    """
    return (S + Km) / (Km / Kic + S / Kiu)


# --- helpers for the loss ---------------------------------------------------

def bounds_penalty(
    dH0: torch.Tensor,
    dS0: torch.Tensor,
    dCp: torch.Tensor,
    pKa1: torch.Tensor,
    pKa2: torch.Tensor,
    T: torch.Tensor,
    pKi_pred: torch.Tensor,
    delta: float = 0.5,
) -> torch.Tensor:
    """Inequality penalties only (physics-loss-design §4 L_bounds).

    Equalities belong in the architecture, not the loss (PCINN principle).
    """
    relu = torch.nn.functional.relu
    return (
        relu(dG(dH0, dS0, dCp, T))  # a real inhibitor must bind: dG < 0
        + relu(pKa1 - pKa2 + delta)  # ordering
        + relu(pKi_pred - 14.0)  # assayable range
        + relu(1.0 - pKi_pred)
    )


def dln_Ki_d_inv_T(
    dH0: torch.Tensor,
    dCp: torch.Tensor,
    T: torch.Tensor,
) -> torch.Tensor:
    """Analytic d(ln Ki)/d(1/T) = dH(T)/R, for any dCp.

    The dCp terms in dH and dS cancel exactly, so the van 't Hoff slope is
    dH(T)/R regardless of heat capacity. Used by the monotonicity test.
    """
    return (dH0 + dCp * (T - T0)) / R
