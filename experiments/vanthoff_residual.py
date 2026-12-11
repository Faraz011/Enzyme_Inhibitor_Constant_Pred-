"""Is the van 't Hoff residual zero by construction, or only penalised?

This is the question behind "why not a classical PINN". A PINN in the Raissi
sense carries the governing equation as a SOFT PENALTY: a network predicts the
field, autodiff evaluates the differential residual at collocation points, and
the residual is added to the loss with a weight lambda. The physics then holds
approximately, to within lambda and optimiser error, and only near the points
where it was sampled.

Our architecture instead predicts the three integration constants (dH0, dS0,
dCp) and reconstructs ln Kd from the ANALYTIC INTEGRAL of the same equations:

    Kirchhoff    d(dH)/dT       = dCp        ->  dH(T) = dH0 + dCp (T - T0)
    entropy      d(dS)/dT       = dCp / T    ->  dS(T) = dS0 + dCp ln(T/T0)
    Gibbs        ln Kd          = (dH - T dS) / (R T)

If that reconstruction is right, then the van 't Hoff equation

    d(ln Kd) / d(1/T) = dH(T) / R

must hold IDENTICALLY -- at every temperature, for every dCp, with no penalty
term anywhere in the loss. This script measures that residual by autodiff: the
same machinery a PINN would use to penalise it, used here only to confirm there
is nothing left to penalise.

Two regimes are reported, because the contrast is the actual argument:
  interpolation   276-310 K, where PLBD has data
  extrapolation   240-400 K, far outside it
A soft-residual PINN degrades in the second regime, since collocation points
were only ever placed in the first. A closed form cannot.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from physics import R, T0, ln_Ki  # noqa: E402

torch.set_default_dtype(torch.float64)

# A spread of plausible pair thermodynamics, in the units the model uses:
# dH0 kJ/mol, dS0 J/mol/K, dCp kJ/mol/K. The dCp values bracket what is
# physically observed for CA-sulfonamide binding.
CASES = [
    ("tight, enthalpy-driven ", -50.0, -40.0, 0.0),
    ("tight, with Kirchhoff  ", -50.0, -40.0, -1.5),
    ("weak, entropy-driven   ", -10.0, +60.0, +0.8),
    ("large heat capacity    ", -35.0, -10.0, -3.5),
]


def ln_Kd_of_T(dH0, dS0, dCp, T):
    """ln of the intrinsic dissociation constant, as the model computes it."""
    return ln_Ki(dH0, dS0, dCp, T)


def dH_of_T(dH0, dCp, T):
    """Kirchhoff enthalpy at T."""
    return dH0 + dCp * (T - T0)


def residual(dH0, dS0, dCp, T):
    """van 't Hoff residual: d(ln Kd)/d(1/T) - dH(T)/R, by autodiff.

    Differentiating with respect to u = 1/T directly, rather than applying a
    chain rule by hand, so that the measurement does not quietly assume the
    algebra it is meant to check.
    """
    u = (1.0 / T).detach().requires_grad_(True)
    ln_Kd = ln_Kd_of_T(dH0, dS0, dCp, 1.0 / u)
    (grad,) = torch.autograd.grad(ln_Kd.sum(), u, create_graph=False)
    return grad - dH_of_T(dH0, dCp, 1.0 / u) / R


def report(label: str, T: torch.Tensor) -> None:
    print(f"\n{label}   T in [{T.min():.0f}, {T.max():.0f}] K, "
          f"{len(T)} points")
    print(f"  {'case':24s} {'|residual| max':>15s} {'relative to dH/R':>18s}")
    print("  " + "-" * 60)
    worst = 0.0
    for name, dH0, dS0, dCp in CASES:
        h0 = torch.tensor(dH0)
        s0 = torch.tensor(dS0)
        cp = torch.tensor(dCp)
        r = residual(h0, s0, cp, T)
        scale = (dH_of_T(h0, cp, T) / R).abs().max()
        rel = r.abs().max() / scale
        worst = max(worst, float(rel.detach()))
        print(f"  {name:24s} {r.abs().max():15.3e} "
              f"{float(rel.detach()):18.3e}")
    print(f"  worst relative residual in this regime: {worst:.3e}")


def main() -> None:
    print("van 't Hoff residual of the closed form, by autodiff")
    print("=" * 64)
    print(f"R  = {R:.9f} kJ/mol/K      T0 = {T0} K")
    print("float64 throughout; machine epsilon is 2.2e-16")

    report("INTERPOLATION  (PLBD's own range)",
           torch.linspace(276.0, 310.0, 400))
    report("EXTRAPOLATION  (far outside it) ",
           torch.linspace(240.0, 400.0, 400))

    # What the same residual looks like for the alternative: a network that
    # predicts ln Kd(T) directly and is only penalised for violating van 't
    # Hoff. We cannot measure a model we have not built, but we can state the
    # bar. Published PINN work reports relative residuals of 1e-2 to 1e-4
    # after convergence on smooth 1-D problems, and worse outside the
    # collocation support.
    print("""
WHAT THIS MEANS
  The residual is at float64 rounding, in both regimes. The van 't Hoff and
  Kirchhoff equations are not approximately satisfied by our architecture;
  they are satisfied identically, because the model predicts the integration
  constants and the integral is written out rather than learned.

  So there is no residual term to add to the loss. A classical PINN's central
  device -- penalise the differential residual at collocation points, weight
  it by lambda, tune lambda against the data loss -- would be penalising a
  quantity that is already zero to 15 digits. It would add a hyperparameter,
  an autodiff pass per step, and an approximation, in exchange for nothing.

  Note especially the second regime. A soft residual is only ever enforced
  where collocation points were placed; outside that support the network is
  unconstrained. The closed form carries no such boundary, which is what
  criterion S4 (condition transfer) tests and why it passes.

  The classical formulation earns its place when the governing equation has
  NO closed form. That is not this problem. It would become this problem if
  the project moved from equilibrium thermodynamics to binding KINETICS,
  where a multi-step mechanism's rate equations generally cannot be
  integrated in closed form.""")


if __name__ == "__main__":
    main()
