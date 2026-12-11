"""Is there a temperature-dependent physics term our closed form is missing?

Krishnamurthy et al. (Chem Rev 2008, 108:946-1051), the standard review of
carbonic anhydrase as a binding model, flags this in section 10.2.2 when
listing the limits of van 't Hoff analysis:

    "the dielectric constant of water has an anomalously strong dependence on
     temperature; this dependence changes the magnitude of electrostatic
     interactions with temperature"

Our master equation carries ALL temperature dependence through Kirchhoff, as
dH(T) = dH0 + dCp (T - T0) with dCp constant. If a slice of dG is Coulombic
and screened by the solvent, then it scales as 1/eps(T), and eps(T) is not
linear in T. That produces an apparent enthalpy and an apparent heat capacity
which our dCp head must absorb as if it were hydrophobic burial.

The question is whether that is a rounding error or a real term. It is
computable, because eps(T) for water has its own closed form -- Malmberg &
Maryott, J Res NBS 56(1):1 (1956), a cubic in Celsius accurate to 0.1%:

    eps(t) = 87.740 - 0.40008 t + 9.398e-4 t^2 - 1.410e-6 t^3

The review's own free-energy decomposition (section 10.2.4, from the
fluorinated-benzenesulfonamide QSAR) puts electrostatic contacts at ~75% of
dG, of which ~65% (~-8 kcal/mol) is the Zn(II)-N bond and ~10% (~-1 kcal/mol)
the hydrogen-bond network. The Zn-N bond is a coordinate bond rather than pure
screened Coulomb, so the fraction of dG that genuinely scales as 1/eps is
uncertain. This script therefore sweeps that fraction instead of assuming it.
"""
from __future__ import annotations

import numpy as np

# Malmberg & Maryott 1956, J Res NBS 56(1):1. t in Celsius.
EPS_C = (87.740, -0.40008, 9.398e-4, -1.410e-6)
T0_C = 25.0
T0_K = 298.15

# PLBD's own calorimetry temperatures.
T_OBS_C = np.array([7.0, 12.0, 13.0, 19.0, 20.0, 25.0, 31.0, 37.0, 43.0])

# Total dG of binding implied by the review's decomposition: the Zn-N bond is
# ~65% of dG and ~-8 kcal/mol, so dG ~ -12.3 kcal/mol ~ -51.5 kJ/mol.
DG_TOTAL = -51.5          # kJ/mol
KCAL = 4.184

# What our dCp head can express: tanh(.) * 4.0 kJ/mol/K.
DCP_HEAD_RANGE = 4.0


def eps(t_c):
    a, b, c, d = EPS_C
    return a + b * t_c + c * t_c ** 2 + d * t_c ** 3


def deps_dt(t_c):
    _, b, c, d = EPS_C
    return b + 2 * c * t_c + 3 * d * t_c ** 2


def main() -> None:
    print("Dielectric constant of water, Malmberg & Maryott 1956")
    print("=" * 70)
    print(f"  eps(25 C) = {eps(25.0):.2f}   "
          f"(paper reports 78.30 -- agreement confirms the coefficients)")
    lo, hi = eps(T_OBS_C.max()), eps(T_OBS_C.min())
    print(f"  across PLBD's range {T_OBS_C.min():.0f}-{T_OBS_C.max():.0f} C: "
          f"{hi:.2f} -> {lo:.2f}, a {100 * (hi - lo) / hi:.1f}% change")
    print(f"  deps/dT at 25 C = {deps_dt(25.0):+.4f} / K")

    # An electrostatic free energy screened by the solvent scales as 1/eps.
    # dG_el(T) = A / eps(T), with A fixed by the value at T0.
    # dS = -d(dG)/dT ; dH = dG + T dS ; dCp = d(dH)/dT.
    print("\n" + "=" * 70)
    print("APPARENT THERMODYNAMICS INDUCED BY eps(T) ALONE")
    print("=" * 70)
    print("  dG_el scaling as 1/eps(T) contributes, at 25 C, an apparent")
    print("  enthalpy and heat capacity that our dCp head has to absorb.\n")
    print(f"  {'f_elec':>7s} {'dG_el':>9s} {'dH_el':>9s} {'dS_el':>11s} "
          f"{'dCp_el':>10s} {'% of head range':>16s}")
    print(f"  {'':7s} {'kJ/mol':>9s} {'kJ/mol':>9s} {'J/mol/K':>11s} "
          f"{'kJ/mol/K':>10s}")
    print("  " + "-" * 66)

    h = 1e-4
    for f in (0.10, 0.25, 0.50, 0.75):
        dG0 = DG_TOTAL * f
        A = dG0 * eps(T0_C)

        def dG(t_c):
            return A / eps(t_c)

        def dH(t_c):
            t_k = t_c + 273.15
            dSv = -(dG(t_c + h) - dG(t_c - h)) / (2 * h)   # kJ/mol/K
            return dG(t_c) + t_k * dSv

        dS = -(dG(T0_C + h) - dG(T0_C - h)) / (2 * h)
        dCp = (dH(T0_C + h) - dH(T0_C - h)) / (2 * h)
        print(f"  {f:7.2f} {dG0:9.2f} {dH(T0_C):9.2f} {1e3 * dS:11.2f} "
              f"{dCp:10.3f} {100 * abs(dCp) / DCP_HEAD_RANGE:15.1f}%")

    # How much does the term actually bend the affinity across our range?
    print("\n" + "=" * 70)
    print("HOW MUCH IT BENDS pKd ACROSS PLBD's OWN TEMPERATURES")
    print("=" * 70)
    R = 8.314462618e-3
    print(f"  {'f_elec':>7s} " +
          " ".join(f"{t:>7.0f}" for t in T_OBS_C) + "   span")
    print("  " + "-" * 82)
    for f in (0.10, 0.25, 0.50, 0.75):
        dG0 = DG_TOTAL * f
        A = dG0 * eps(T0_C)
        # pKd shift relative to holding eps fixed at its 25 C value
        d_pkd = []
        for t_c in T_OBS_C:
            t_k = t_c + 273.15
            dG_var = A / eps(t_c)
            dG_fix = A / eps(T0_C)
            d_pkd.append((dG_var - dG_fix) / (R * t_k) / np.log(10))
        d_pkd = np.array(d_pkd)
        print(f"  {f:7.2f} " + " ".join(f"{v:+7.3f}" for v in d_pkd) +
              f"   {d_pkd.max() - d_pkd.min():.3f}")

    collinearity()


def collinearity() -> None:
    """Is the dielectric term a NEW degree of freedom, or already spanned?

    A nonzero dCp also bends pKd in T. If the two curves are collinear over
    7-43 C then our existing three constants absorb the dielectric response
    exactly, and the consequence is interpretive rather than predictive.

    Test: fit the master equation's own (dH0, dS0, dCp) form to the
    dielectric-induced pKd curve by least squares and report the residual.
    The model is linear in those three, so the design matrix is exact.
    """
    R = 8.314462618e-3
    LN10 = np.log(10.0)
    SIGMA = 0.277
    t_k = T_OBS_C + 273.15

    # pKd columns for a unit of each constant
    c_dH0 = 1.0 / (R * t_k) / LN10
    c_dS0 = -1e-3 / R / LN10 * np.ones_like(t_k)
    c_dCp = ((t_k - T0_K) - t_k * np.log(t_k / T0_K)) / (R * t_k) / LN10
    X = np.column_stack([c_dH0, c_dS0, c_dCp])

    def dielectric_pkd(f):
        A = DG_TOTAL * f * eps(T0_C)
        return (A / eps(T_OBS_C) - A / eps(T0_C)) / (R * t_k) / LN10

    print("\n" + "=" * 70)
    print("IS IT A NEW DEGREE OF FREEDOM, OR ALREADY SPANNED?")
    print("=" * 70)
    print(f"  replicate noise floor {SIGMA:.3f} pKd\n")
    print(f"  {'f_elec':>7s} {'term span':>10s} {'fitted dCp':>11s} "
          f"{'residual':>10s} {'vs floor':>9s}")
    print("  " + "-" * 52)
    for f in (0.10, 0.25, 0.50, 0.75):
        y = dielectric_pkd(f)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        rmse = float(np.sqrt(np.mean((y - X @ beta) ** 2)))
        print(f"  {f:7.2f} {y.max() - y.min():10.3f} {beta[2]:11.3f} "
              f"{rmse:10.5f} {rmse / SIGMA:8.1%}")

    # Guard against reading a 3-parameter fit to 9 points as meaningful: check
    # that dCp ALONE cannot do it. If it could, the result would be curve
    # fitting rather than a structural statement about the functional form.
    y = dielectric_pkd(0.75)
    b = float(c_dCp @ y / (c_dCp @ c_dCp))
    r_alone = float(np.sqrt(np.mean((y - c_dCp * b) ** 2)))
    print(f"\n  control, f=0.75: dCp alone with dH0 and dS0 held fixed leaves"
          f"\n    {r_alone:.3f} pKd ({r_alone / SIGMA:.0%} of the floor) -- so the "
          f"absorption is specific to\n    the three-constant combination, not "
          f"generic fitting slack.")

    print("""
READING
  The dielectric term is real and large: at the review's own electrostatic
  fraction it bends pKd by 1.11 across 7-43 C, four times the replicate
  floor. And it is entirely absorbed -- 0.0002 pKd residual, one part in
  1,400 of the floor. The functional form we already impose spans it.

  So it is NOT a missing degree of freedom, and adding it as a separate term
  would add a parameter that is a linear combination of three we already fit.

  The consequence is interpretive, and it matters: a fitted dCp here is NOT a
  measurement of hydrophobic burial. It also carries the solvent dielectric
  response -- 0.23 kJ/mol/K of it at f = 0.75 -- and anything else with the
  same signature in T. Report it as an effective temperature-response
  coefficient, never as a structural quantity.

  Nor does any of this argue for a soft residual. The term has a closed form
  and its driving variable is recorded; it simply happens to be redundant.
  The physics that WOULD need a residual formulation -- Poisson-Boltzmann
  desolvation, ordered-water networks, multi-step association kinetics --
  has no closed form AND no driving variable in this dataset.""")


if __name__ == "__main__":
    main()
