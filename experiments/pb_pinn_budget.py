"""Could a PINN supply the one non-thermodynamic term that IS a PDE?

The spec's physics inventory lists four factors with no closed form. Three of
them are not differential equations at all -- the ordered-water network is a
discrete occupancy problem, side-chain dynamics is conformational sampling,
and multi-step association needs time courses we do not have. The fourth,
desolvation, is a real PDE: the Poisson-Boltzmann equation. With 223
structures now on disk (src/pdb_coords.py), the data gate that blocked it is
open, so the question is live rather than hypothetical.

A PINN is a legitimate formulation for PBE and has been tried on proteins.
Achondo, Chaudhry & Cooper, arXiv:2410.12810, solve the linearised regularised
PBE with a multi-domain PINN and report accuracy "of the order of 1e-2--1e-3".

This script asks the only question that matters for us: is that accurate
ENOUGH? Binding free energy is a small difference of large solvation terms,
and our error budget is set by the ITC replicate floor we measured, not by
what is impressive for a PDE solver.

Reference: their reported relative errors on solvation free energy, against
analytical solutions or a boundary-element solver (PBJ) -- not against APBS.
"""
from __future__ import annotations

# (name, |dG_solv| kcal/mol, best reported relative error)
CASES = [
    ("Born ion, 1 A sphere   ", 164.19, 5.38e-3),
    ("sphere, off-centre q   ", 205.55, 5.54e-3),
    ("arginine, 27 atoms     ", 135.70, 1.42e-2),
    ("protein G 1pgb, 855 at.", 520.14, 1.99e-2),
    ("ubiquitin 1ubq, 1231 at", 630.10, 2.82e-2),
]

SIGMA_PKD = 0.277          # ITC replicate floor, 187 replicate cells
KCAL_PER_PKD = 1.364       # 2.303*R*T at 298.15 K, kcal/mol per log unit
CA_ATOMS = 258 * 8         # our structures: median 258 residues


def main() -> None:
    floor = SIGMA_PKD * KCAL_PER_PKD
    print("Is a PINN accurate enough to supply the desolvation term?")
    print("=" * 74)
    print(f"  our error budget: sigma = {SIGMA_PKD} pKd "
          f"= {floor:.3f} kcal/mol")
    print(f"  CA II is ~{CA_ATOMS} heavy atoms -- larger than every case "
          f"below\n")
    print(f"  {'system':24s} {'|dG_solv|':>10s} {'rel err':>9s} "
          f"{'abs err':>10s} {'vs our floor':>13s}")
    print("  " + "-" * 70)
    for name, dg, rel in CASES:
        abs_err = rel * dg
        print(f"  {name:24s} {dg:10.2f} {rel:9.1e} "
              f"{abs_err:9.2f}  {abs_err / floor:11.0f}x")

    big = CASES[-1]
    print(f"""
READING
  The relative errors are respectable for a PDE solver and in line with
  published PINN work on other equations. They are not usable here, and the
  reason is the scale mismatch rather than the solver.

  Solvation free energies are hundreds of kcal/mol. Binding free energy is a
  DIFFERENCE of two of them -- bound minus unbound -- and is a few kcal/mol.
  On the largest protein tested ({big[0].strip()}), a {big[2]:.1%} relative error
  is {big[2]*big[1]:.1f} kcal/mol, which is {big[2]*big[1]/floor:.0f}x the entire
  replicate noise floor of the data we are trying to fit. Even the 1 A Born
  ion, which has an analytical solution, lands at {CASES[0][2]*CASES[0][1]/floor:.1f}x the floor.

  Errors of that size would have to cancel between the bound and unbound
  states to be harmless. Nothing guarantees they do: the two states differ
  precisely in the dielectric boundary, which is the part the solver finds
  hardest. Carbonic anhydrase is also bigger than anything in the study, and
  the reported error grows with system size across all five rows.

  What the authors themselves say, verbatim:
    "we leave a direct comparison with the traditional solvers for future work"
    "Currently, PINN is usually slower than standard numerical schemes in
     most applications"

  So for the desolvation term the answer is no -- not because a PINN is the
  wrong formulation for PBE, which it is not, but because a validated
  conventional solver (APBS, Delphi, PBJ) is free, faster, and more accurate
  for the one job we would use it for: producing a per-structure number.

  THE ONE PLACE THE ANSWER FLIPS. The same paper notes, verbatim:
    "PINN can be used to solve inverse problems, where physical properties,
     like permittivity, are learneable parameters"
    "PINN gives the possibility to easily incorporate experimental
     measurements or information from molecular dynamics simulations through
     a loss function"
  That is an inverse problem, and it is a genuinely strong use of the method.
  The protein interior dielectric constant is the most arbitrary quantity in
  continuum electrostatics -- published values span roughly 2 to 20 -- and we
  have 92 pairs with a structure AND a measured dH AND a measured Kb. Fitting
  eps_protein against measured thermodynamics, with the PBE residual as the
  constraint, is a defensible PINN and the first formulation in this project
  that would earn the name.
  It is also NOT a prediction model: it estimates one or two physical
  constants, and 92 pairs is enough for that and nowhere near enough to fit
  a field network on top of it.""")


if __name__ == "__main__":
    main()
