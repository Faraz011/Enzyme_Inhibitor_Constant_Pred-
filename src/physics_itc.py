"""Parameter-free physics for ITC-measured binding (PLBD route).

This module MUST contain zero learnable parameters, for the same reason
src/physics.py must (stage2 section 12): if a parameter creeps in here, the
claim that the physics is imposed rather than fitted is gone. The linkage
*stoichiometries* are genuinely unknown and so are genuinely learned -- but
they are owned by the model and passed in as arguments, never stored here.

Why this route works where the BindingDB route did not
------------------------------------------------------
On BindingDB only ln Ki was observed, so (dH0, dS0) had a flat direction at a
single temperature (findings section 4) and the only surviving constraint,
ReLU(dG), was vacuous (findings section 12). ITC measures dH *directly, as a
label, at every row*. So:

  * dH0 is supervised, not inferred -- the flat direction is gone;
  * one latent thermodynamic state (dH0, dS0, dCp) must explain two
    independent observables (dH_obs and ln Kd_obs) at the row's own
    (T, pH, buffer), which is a real coupling rather than a reparameterisation;
  * the map from intrinsic to observed is fixed by *measured* pKa and
    ionisation enthalpies, so it has no freedom to absorb error.

Observed vs intrinsic
---------------------
A sulfonamide binds carbonic anhydrase as the deprotonated anion, to the
protein form carrying Zn-bound water. Neither species dominates at
experimental pH, and the proton released by the compound is taken up by the
buffer. So what a calorimeter reports is not the binding enthalpy:

    dH_obs = dH_int(T)
             + n_H  * f_prot(pH, pKa_cmpd) * (dHa_buf - dHa_cmpd)
             + n_Zn * (1 - f_prot(pH, pKa_Zn)) * dHa_Zn

The bracket is proton *exchange*: the compound deprotonation is paid for and
the buffer protonation is refunded, which is why dropping the buffer term
fails catastrophically (R2 -6.90, mean residual +31 kJ/mol) and why observed
enthalpies in this dataset shift by 8.3 kJ/mol on average when only the buffer
changes. Buffer ionisation enthalpies here span -47 to -2.9 kJ/mol.

n_H is NOT unity. Measured on 556 same-pair, same-T, same-pH,
different-buffer comparisons -- where dH_int and the compound term cancel
exactly, so no model and no answer key is involved -- the slope is 0.510,
pair-clustered bootstrap 95% CI [0.381, 0.635]. Forcing it to 1 explains 5% of
the cross-buffer variance; fitting it explains 66%. Hence: hard-code the
*structure* (the fractions, the signs, the exchange pairing), learn the
*coefficients*.

Affinity linkage is the same idea applied to ln Kd, since only the
binding-competent fraction of each partner can bind:

    ln Kd_obs = ln Kd_int - m_c * ln f_deprot(pH, pKa_cmpd)
                          - m_z * ln f_prot(pH, pKa_Zn)

Both log-fractions are <= 0, so observed affinity is always weaker than
intrinsic, which is the correct direction. Unlike the enthalpy linkage this
one could NOT be validated on this dataset: only 33 same-pair/same-T
comparisons span >= 0.2 pH units, unit exponents make the fit worse (variance
explained -0.18) and fitted exponents have CIs straddling zero ([-0.28, 0.73]
and [-1.41, 1.89]). So m_c and m_z are learned with no claim attached, and the
ablation reports whether they earn their place.

Units: dH kJ/mol, dS0 J/mol/K, dCp kJ/mol/K, T kelvin, dHa kJ/mol.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from physics import LN10, R, T0, ln_Ki  # noqa: F401  (ln_Ki re-exported)


def frac_protonated(pH: torch.Tensor, pKa: torch.Tensor) -> torch.Tensor:
    """Fraction of a site in its PROTONATED form, 1 / (1 + 10^(pH - pKa)).

    Written through a sigmoid rather than literal powers of ten: the two are
    algebraically identical, but 10^(pH - pKa) is 10^5.5 for the pH 11.5 rows
    against a pKa 6.0 compound, and a sigmoid saturates cleanly instead.
    """
    return torch.sigmoid(-LN10 * (pH - pKa))


def log_frac_protonated(pH: torch.Tensor, pKa: torch.Tensor) -> torch.Tensor:
    """log of frac_protonated, stable in both tails."""
    return F.logsigmoid(-LN10 * (pH - pKa))


def log_frac_deprotonated(pH: torch.Tensor, pKa: torch.Tensor) -> torch.Tensor:
    """log of (1 - frac_protonated), stable in both tails."""
    return F.logsigmoid(LN10 * (pH - pKa))


def dH_intrinsic(dH0: torch.Tensor, dCp: torch.Tensor,
                 T: torch.Tensor) -> torch.Tensor:
    """Kirchhoff: dH(T) = dH0 + dCp (T - T0). dCp = 0 gives a flat enthalpy."""
    return dH0 + dCp * (T - T0)


def protonation_enthalpy(
    pH: torch.Tensor,
    pKa_cmpd: torch.Tensor,
    dHa_cmpd: torch.Tensor,
    dHa_buf: torch.Tensor,
    pKa_Zn: torch.Tensor,
    dHa_Zn: torch.Tensor,
    n_H: torch.Tensor,
    n_Zn: torch.Tensor,
    mask_cmpd: torch.Tensor | None = None,
    mask_Zn: torch.Tensor | None = None,
) -> torch.Tensor:
    """The observed-minus-intrinsic enthalpy correction, in kJ/mol.

    n_H and n_Zn are the net proton stoichiometries. They are arguments, not
    parameters of this module -- see the module docstring.

    A mask of 0 removes its term exactly. Masked rows are not errors: pKa or
    dHa is missing for part of the dataset, and a row that loses a term simply
    carries less physics rather than being dropped.
    """
    exch = frac_protonated(pH, pKa_cmpd) * (dHa_buf - dHa_cmpd)
    zn = (1.0 - frac_protonated(pH, pKa_Zn)) * dHa_Zn
    if mask_cmpd is not None:
        exch = exch * mask_cmpd
    if mask_Zn is not None:
        zn = zn * mask_Zn
    return n_H * exch + n_Zn * zn


def dH_observed(dH0: torch.Tensor, dCp: torch.Tensor, T: torch.Tensor,
                **linkage) -> torch.Tensor:
    """Calorimetric enthalpy: intrinsic plus the protonation correction."""
    return dH_intrinsic(dH0, dCp, T) + protonation_enthalpy(**linkage)


def ln_Kd_intrinsic(dH0: torch.Tensor, dS0: torch.Tensor,
                    dCp: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """ln of the intrinsic DISSOCIATION constant (molar).

    Delegates to physics.ln_Ki so the van 't Hoff + Kirchhoff chain has one
    implementation and one set of tests. PLBD reports a binding constant Kb;
    Kd = 1 / Kb, so ln Kd = -ln Kb.
    """
    return ln_Ki(dH0, dS0, dCp, T)


def ln_Kd_observed(
    dH0: torch.Tensor,
    dS0: torch.Tensor,
    dCp: torch.Tensor,
    T: torch.Tensor,
    pH: torch.Tensor,
    pKa_cmpd: torch.Tensor,
    pKa_Zn: torch.Tensor,
    m_c: torch.Tensor,
    m_z: torch.Tensor,
    mask_pka_cmpd: torch.Tensor | None = None,
    mask_pka_Zn: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apparent ln Kd at the row's own pH: intrinsic, weakened by linkage."""
    out = ln_Kd_intrinsic(dH0, dS0, dCp, T)
    lc = -log_frac_deprotonated(pH, pKa_cmpd)   # >= 0
    lz = -log_frac_protonated(pH, pKa_Zn)       # >= 0
    if mask_pka_cmpd is not None:
        lc = lc * mask_pka_cmpd
    if mask_pka_Zn is not None:
        lz = lz * mask_pka_Zn
    return out + m_c * lc + m_z * lz


def pKd_from_ln_Kd(ln_Kd: torch.Tensor) -> torch.Tensor:
    """pKd = -log10 Kd, with Kd in molar. Equals log10 Kb."""
    return -ln_Kd / LN10


def dS0_from_dH_and_pKd(dH0: torch.Tensor, pKd: torch.Tensor) -> torch.Tensor:
    """dS0 in J/mol/K implied by an enthalpy and an affinity, both at T0.

    With dG = R T ln Kd and dG = dH - T dS, dS0 = (dH0 - R T0 ln Kd) / T0.
    Used to initialise the dS0 head at a sensible scale, and by the tests to
    check the Gibbs round trip.
    """
    ln_Kd = -pKd * LN10
    return 1e3 * (dH0 - R * T0 * ln_Kd) / T0
