# Physics Loss Design for Ki Prediction

Temperature, entropy, heat capacity, pH, and assay conditions as hard structure + soft constraints.

---

## 0. The governing principle

From PCINN (arXiv:2608.00212):

> The credibility of inversion depends on parameter identifiability rather than on fit accuracy itself.

> When part of the physics is known and part is hard to derive, hard-coding the known part and learning only the unknown closure is often more robust and interpretable than imposing all equations as soft constraints.

**Design consequence:** exact thermodynamic identities go in the *architecture* (hard), not the loss (soft). Only inequalities, auxiliary agreement, and data terms go in the loss.

**Ki is never a network output. It is computed from predicted thermodynamic parameters.**

---

## 1. The identity chain

```
ΔG(T)  = R·T·ln Ki(T)                       Gibbs–Boltzmann  (Ki as dissociation constant)
ΔG(T)  = ΔH(T) − T·ΔS(T)                    Gibbs
ΔH(T)  = ΔH₀ + ΔCp·(T − T₀)                 Kirchhoff
ΔS(T)  = ΔS₀ + ΔCp·ln(T/T₀)                 Kirchhoff
```

Substituting gives the **master equation**:

```
ln Ki(T) = [ΔH₀ + ΔCp·(T − T₀)] / (R·T)  −  [ΔS₀ + ΔCp·ln(T/T₀)] / R
```

with T₀ = 298.15 K reference.

Sanity checks:
- ΔCp = 0 recovers the linear van 't Hoff form: `ln Ki = ΔH₀/(RT) − ΔS₀/R`.
- At 298 K, 1 log₁₀ unit of Ki = 5.71 kJ/mol = 1.364 kcal/mol.
- pKi = −log₁₀ Ki, so ΔG_bind = −2.303·R·T·pKi.

Literature support: nonlinear van 't Hoff behaviour is the norm, not the exception, in protein–ligand binding — <cite>van 't Hoff plots mostly show non-linear behaviour</cite> for FABP–ligand systems, and models must choose whether ΔCp is itself temperature-dependent. The ΔCp-corrected form above is the standard Brandts–Lin-style treatment used in thermal-shift affinity derivations.

### Network heads (per enzyme–inhibitor pair)

| Head | Symbol | Units | Activation / constraint |
|---|---|---|---|
| Reference enthalpy | ΔH₀ | kJ/mol | linear |
| Reference entropy | ΔS₀ | J/mol·K | linear |
| Heat capacity | ΔCp | kJ/mol·K | soft-negative (see §4) |
| Acidic limb pKa | pKa₁ | — | sigmoid → [2, 12] |
| Basic limb pKa | pKa₂ | — | sigmoid → [2, 12] |
| Log-variance | ln σ² | — | linear (uncertainty) |

Six scalars. Ki at any (T, pH) follows deterministically.

---

## 2. The pH layer

Standard two-ionization (bell-shaped) correction — binding only to the middle protonation state:

```
f(pH) = 1 / (1 + 10^(pKa₁ − pH) + 10^(pH − pKa₂))

Ki_app(T, pH) = Ki(T) / f(pH)
              = Ki(T) · (1 + 10^(pKa₁ − pH) + 10^(pH − pKa₂))
```

Tightest binding when pKa₁ < pH < pKa₂. This is the Dixon–Webb framework: <cite>the relationship of 1/Ki to pH can be used to determine the pKa values</cite>, and <cite>bends in the curve concave to the pH axis correspond to the ionization of a group in the free enzyme or the free substrate</cite>.

Physical reading: pKa₁ and pKa₂ are *effective* ionization constants of the binding-competent complex — they absorb both enzyme active-site residues and the inhibitor's own ionizable groups. A real example: for one metalloenzyme system <cite>binding is maximal between two pKa values: one is that of the phenol group of the inhibitor, and the other uniformly has a value of 6, the pKa of a Zn²⁺-bound water molecule on the enzyme</cite>.

If a pair's pH is missing, fall back to f = 1 and mask the pH heads from the loss for that sample.

---

## 3. The Cheng–Prusoff bridge (unlocks IC50 data)

Generalized form covering all reversible mechanisms:

```
IC50 = ([S] + Km) / (Km/Kic + [S]/Kiu)
```

Limits (verify these in code as unit tests):
- Kiu → ∞ (competitive): IC50 = Kic·(1 + [S]/Km) ✓ classical Cheng–Prusoff
- Kic → ∞ (uncompetitive): IC50 = Kiu·(1 + Km/[S]) ✓
- Kic = Kiu = Ki (non-competitive): IC50 = Ki ✓

This is the harmonic-mean relation reported in *Nat. Commun.* 2025 (50-BOA): <cite>IC50 is the weighted harmonic mean between Kic and Kiu with weight α</cite>, and <cite>IC50 can serve as an experimental criterion for avoiding identifiability issues</cite>.

**Why this matters:** CatPred-DB has ~11,929 Ki points. ChEMBL has hundreds of thousands of IC50 points. This equation lets both train the same latent thermodynamic parameters, provided [S] and Km are recorded. Dual Kic/Kiu heads also give mechanism as a by-product.

---

## 4. The loss

```
L_total = L_Ki  +  λ₁·L_IC50  +  λ₂·L_bounds  +  λ₃·L_multi  +  λ₄·L_prior
```

### L_Ki — heteroscedastic data term

```
L_Ki = (1/N) Σᵢ [ (ln Ki_pred,i − ln Ki_obs,i)² / (2σᵢ²) + ½·ln σᵢ² ]
```

Per-sample σ predicted by the model. **Non-negotiable given the noise floor** — ChEMBL Ki reproducibility is 0.44 pKi units and independent remeasurements of the same pair correlate at R² ≈ 0.13. A homoscedastic loss forces the model to fit noise. CatPred's own result: restricting to the lowest-uncertainty quartile raises Ki R² from 0.639 to 0.61→0.78 range across targets.

Use Huber on the residual if outliers dominate early training. EBA (*Sci. Rep.* 2024) chose plain MAE for the same reason — robustness to pooled-assay label outliers.

### L_IC50 — auxiliary data term through the bridge

```
L_IC50 = (1/M) Σⱼ Huber( log IC50_pred,j − log IC50_obs,j )
```

with IC50_pred from §3 using predicted Kic, Kiu and recorded [S], Km.

### L_bounds — inequality penalties (the only place soft physics belongs)

```
L_bounds = ReLU(ΔG(T_obs))                        # a real inhibitor must bind: ΔG < 0
         + ReLU(pKa₁ − pKa₂ + δ)                  # ordering, δ ≈ 0.5
         + w_cp · ReLU(ΔCp)                       # burial of nonpolar surface ⇒ ΔCp < 0
         + ReLU(pKi − 14) + ReLU(1 − pKi)         # assayable range
```

Keep `w_cp` small. ΔCp < 0 is typical for hydrophobic burial but not universal; this is a prior, not a law.

This mirrors the sign-bound structure used in the solubility PINN (*Sci. Rep.* 2026), whose L_bounds is <cite>the sum of four penalties: ReLU(−ΔG_cav) (cavity term must be positive), ReLU(ΔG_vdW) (vdW term must be negative), ReLU(ΔG_Hbond) (H-bond term must be negative), ReLU(logS − 2) + ReLU(−12 − logS) (solubility range)</cite>.

### L_multi — multi-condition consistency (★ the real physics signal)

For any pair measured at ≥2 temperatures or ≥2 pH values, **one** parameter set must reproduce **all** measurements:

```
L_multi = Σ_pairs Σ_conditions ( ln Ki_pred(T_c, pH_c) − ln Ki_obs,c )²
```

This is free supervision already in the data, and it is the *only* term that makes ΔH₀ and ΔS₀ separately identifiable. See §5.

### L_prior — weak regularization toward physical scale

```
L_prior = ‖ΔCp − ΔCp_est‖²,   ΔCp_est ≈ a·ΔSASA_nonpolar + b·ΔSASA_polar
```

Only if SASA is available. Otherwise a weak Gaussian prior centred on typical protein–ligand values. Prevents the degenerate drift described in §5.

### Weighting

**Do not hand-tune λ.** Use an adaptive scheme — <cite>ReLoBRaLo (Relative Loss Balancing with Random Lookback)</cite> or NTK-based weighting. A recent stiff-system benchmark found <cite>both NTK and BRDR adaptive weighting substantially outperformed the vanilla PINN baseline</cite>, with imbalance being <cite>the primary training bottleneck rather than architecture choice</cite>. NTK weighting adds roughly 1.06× overhead with periodic kernel recomputation.

Baseline if you need fixed weights to start: the solubility PINN used λ₁=0.5, λ₂=0.3, λ₃=0.1, λ₄=0.2 tuned on validation.

### Training schedule

Copy the two-stage ramp from the solubility PINN: <cite>Stage 1: 50 epochs of data loss only. Stage 2: physics weights ramped linearly over 50 epochs, then 100 more epochs.</cite> AdamW, lr 3×10⁻⁴, cosine annealing.

Rationale: physics terms on an untrained network just fight the data term.

---

## 5. ⚠ The identifiability trap — resolve this before coding

**With one temperature per pair, ΔH₀ and ΔS₀ are not separately identifiable.**

At a single T, only the combination ΔG = ΔH₀ − T·ΔS₀ is determined. Any (ΔH₀ + T·c, ΔS₀ + c) gives identical likelihood. The model has an exactly flat direction, and whatever ΔH/ΔS it reports is arbitrary — the same failure mode as the chemotherapy-PK PINN, where NLS silently returned meaningless rate constants while the PINN exposed non-identifiability from plasma data alone.

Adding ΔCp makes it worse: three parameters, one observable.

### Mandatory first step — audit the data

Count, in CatPred-DB and any ChEMBL extract:

1. Pairs with ≥2 distinct temperatures → **this number decides whether the thermodynamic layer is viable at all**
2. Pairs with ≥2 distinct pH values
3. Fraction of records with T recorded at all
4. Fraction with pH recorded
5. Fraction of IC50 records with both [S] and Km

### Decision rule

| Multi-T coverage | What to build |
|---|---|
| **> ~15% of pairs** | Full 3-parameter (ΔH₀, ΔS₀, ΔCp) model. L_multi carries identifiability. |
| **~5–15%** | 2-parameter (ΔH₀, ΔS₀), ΔCp = 0 (linear van 't Hoff). Add L_prior. |
| **< ~5%** | **Drop the thermodynamic decomposition.** Predict ΔG directly with T as an input feature. Keep pH layer and Cheng–Prusoff bridge only. |

The third row is not a failure — the Cheng–Prusoff bridge alone is still a novel, publishable contribution, and it is the term that actually attacks the data-scarcity problem.

### Reporting either way

Run profile-likelihood or Fisher-information analysis on the recovered parameters and **report which are identifiable**. Per the hybrid-NODE work, network flexibility can itself destroy identifiability of mechanistic parameters. Reporting this honestly is a contribution, not a weakness.

---

## 6. Three traps to avoid

**1. Cycle-closure loss is vacuous for an absolute predictor.**
`ΔΔG(A→B) + ΔΔG(B→C) + ΔΔG(C→A) = 0` is automatically satisfied if every ΔΔG is a difference of predicted absolute values. It only bites if you add an explicit *pairwise* head. In the FEP literature cycle closure is a consistency check on independently computed legs — <cite>the individual free energy contributions must sum to zero within statistical uncertainty</cite> — which is not your situation unless you build it to be.

**2. Do not enforce enthalpy–entropy compensation.**
EEC is partly a statistical artifact of fitting ΔH and ΔS from the same van 't Hoff plot — the two estimates are correlated by construction. A dedicated analysis covers <cite>limitations for the use of some basic thermodynamic equations</cite> in exactly this context. Enforcing it would bake a fitting artifact into the model.

**3. Do not promise first-principles ΔG.**
Per the JCIM enzyme-kinetics review, estimating transition-state energies at atomic accuracy is computationally challenging for most enzymes. Your constraints are *relational* — they tie observables to each other. They do not compute energies from structure.

---

## 7. What this buys you (the claims to test)

| Claim | Test |
|---|---|
| Temperature extrapolation | Hold out all measurements above/below a temperature threshold; compare to a T-as-feature baseline |
| pH extrapolation | Hold out pH extremes |
| Data efficiency | Train on 10%, 25%, 50% of Ki labels; the solubility PINN retained <cite>89% versus 71% performance retention with 10% of training data</cite> |
| Physical consistency | % of predictions violating sign bounds; solubility PINN cut major violations <cite>from 32.6% to 3.7%</cite> |
| Scaffold generalization | Scaffold split — where the solubility PINN's gain was largest (<cite>35% better</cite> vs 14% on random split) |
| Interpretability | Do recovered pKa values match known active-site residues for well-characterized enzymes? |

The scaffold-split row is the one that matters most. Physics constraints help least on random splits and most out of distribution — which is exactly where CatPred drops from 0.639 to 0.409.

---

## 8. Reference implementation sketch

```python
# heads: dH0 [kJ/mol], dS0 [J/mol/K], dCp [kJ/mol/K], pKa1, pKa2, log_var
R  = 8.314e-3          # kJ/mol/K
T0 = 298.15

def ln_Ki(dH0, dS0, dCp, T):
    dH = dH0 + dCp * (T - T0)
    dS = dS0 * 1e-3 + dCp * torch.log(T / T0)      # dS0 J->kJ
    return (dH - T * dS) / (R * T)                  # = dG/(RT)

def ln_Ki_app(dH0, dS0, dCp, pKa1, pKa2, T, pH, has_pH):
    base = ln_Ki(dH0, dS0, dCp, T)
    corr = torch.log1p(10**(pKa1 - pH) + 10**(pH - pKa2))
    return base + torch.where(has_pH, corr, 0.0)

def ic50(Kic, Kiu, S, Km):
    return (S + Km) / (Km / Kic + S / Kiu)

def hetero_nll(pred, obs, log_var):
    return 0.5 * ((pred - obs)**2 * torch.exp(-log_var) + log_var)
```

Unit tests to write first:
1. ΔCp = 0 reduces to linear van 't Hoff
2. `ic50` reproduces all three limiting cases of §3
3. pH correction is minimized at pH = (pKa₁+pKa₂)/2
4. 1 log₁₀ Ki unit ↔ 5.71 kJ/mol at 298 K
5. Gradient flows to all six heads on a synthetic multi-T batch

Build a synthetic-data validation first: simulate pairs from known (ΔH₀, ΔS₀, ΔCp, pKa₁, pKa₂), add realistic 0.44-log noise, confirm recovery. If it cannot recover parameters from clean synthetic data, it will not recover them from BRENDA.

---

## 9. Key references for this design

- **PCINN** — arXiv:2608.00212 — known-physics-hard / learned-closure-soft; identifiability over fit accuracy
- **Physics-informed deep learning for molecular solubility prediction** — *Sci. Rep.* (2026), s41598-026-49635-4 — closest working template: component decomposition, conservation loss, sign bounds, consistency layer, two-stage ramp
- **Multi-Objective Loss Function For Free Energy Calculations** — PMC13510083 — physical-inconsistency loss term from component energies
- **Thermodynamics-Informed ML for Energy Materials Discovery** — arXiv:2607.26296 — multi-task on free energy + entropy + heat capacity reduces error amplification under temperature differentiation
- **ReLoBRaLo / Multi-Objective Loss Balancing for Physics-Informed Deep Learning** — Bischof & Kraus — adaptive weighting
- **Benchmark of PINN architectures for stiff Poisson–Nernst–Planck** — arXiv:2606.04125 — NTK vs BRDR weighting; imbalance dominates architecture
- **50-BOA** — *Nat. Commun.* (2025) — generalized IC50 ↔ (Kic, Kiu) relation
- **Nonlinear van 't Hoff behaviour** — PMC11618399 — why ΔCp belongs in the model
- **Computational Analysis of Heat Capacity Effects in Protein−Ligand Binding** — *JCTC* 10.1021/acs.jctc.4c00525
- **The Enthalpy-entropy Compensation Phenomenon: Limitations** — PMC6142176 — why not to enforce EEC
- **A Rationalization of the Acidic pH Dependence for Stromelysin-1** — *JBC* — worked Ki-vs-pH Dixon–Webb analysis
- **Robust parameter estimation and identifiability analysis with hybrid neural ODEs** — *npj Syst. Biol. Appl.* (2024)

---

## 10. Immediate next actions

1. **Run the data audit in §5.** Five numbers. Everything downstream depends on them.
2. Implement §8 and its unit tests.
3. Synthetic recovery experiment before touching real data.
4. Then — and only then — Part 2: feature selection, which the audit also constrains.
