# PINNs for Enzyme Inhibitor Constants — Research Brief

Working document. Compiled Nov 2026. Follow-on to EnzyCLIP (arXiv:2512.00379).

---

## 1. The gap, stated precisely

**No published work uses a physics-informed neural network to predict Ki for enzyme–inhibitor pairs.** Verified across five naming conventions: PINN, kinetics-informed, mechanism-informed, thermodynamics-informed, neural ODE / universal differential equations.

The reason the gap exists: the two communities do not overlap.

- PINN researchers work on ODE/PDE systems with time-course data — chemical kinetics, pharmacokinetics, fluid dynamics.
- Ki-prediction researchers work on static sequence + SMILES regression.

Nobody has bridged them.

### Contribution sentence (draft)

> Physics-informed learning has been applied to enzyme kinetics in the forward direction, and to inhibition-constant estimation classically and per-system, but the two have never been combined to predict Ki generalizably across unseen enzyme–inhibitor pairs.

### Critical distinction to maintain throughout

| Verb | Meaning | PINN precedent? |
|---|---|---|
| **Estimate** | Fit a constant from that system's own time-course data (inverse problem, one enzyme) | Yes, several papers |
| **Predict** | Output a constant for an unmeasured pair from sequence + SMILES (generalization) | **None, for any enzyme constant** |

---

## 2. Biophysics reference

### Constants

| Constant | Meaning | Units | Definition |
|---|---|---|---|
| Kd | Binding tightness | M | k_off / k_on |
| Ka | Inverse of Kd (binding); also = activation constant (enzymology); also = acid dissociation constant. **Always disambiguate.** | M⁻¹ or M | 1 / Kd |
| Km | Substrate conc. at half Vmax | M | (k_off + kcat) / k_on |
| kcat | Turnover number | s⁻¹ | Rate of the catalytic step |
| kcat/Km | Catalytic efficiency / specificity constant | M⁻¹s⁻¹ | Diffusion ceiling ≈ 10⁸–10⁹ |
| Ki | Inhibitor binding tightness | M | Kd of the enzyme–inhibitor complex |
| IC50 | Inhibitor conc. halving activity | M | **An assay readout, not a constant** |
| EC50 | Dose giving half-max biological effect | M | Includes permeability, efflux, metabolism |

**Two traps:**

1. **Km ≠ affinity.** Km = (k_off + kcat)/k_on. Only when kcat ≪ k_off does Km ≈ Kd. Fast enzymes break this.
2. **Ka is overloaded** across three meanings. Define it explicitly in any paper.

### The key relation — Cheng–Prusoff

```
Ki = IC50 / (1 + [S]/Km)        (competitive inhibition)
```

Ki is a property of the molecules. IC50 is a property of the experiment. This is why they are not interchangeable, and why pooling IC50 across assays destroys signal.

**Generalization to mixed inhibition** (Nat Commun 2025): IC50 is the weighted harmonic mean of Kic and Kiu with weight α. This is an exact algebraic relation — usable as a hard constraint.

### Binding, physically

1. **Diffusional encounter** — capped ~10⁹ M⁻¹s⁻¹ by diffusion.
2. **Desolvation** — water stripped from both surfaces; releasing ordered water gains entropy (hydrophobic effect), the dominant driver of most drug binding.
3. **Conformational adjustment** — induced fit or conformational selection. What rigid docking gets wrong.
4. **Bound state** — H-bonds, vdW packing, electrostatics, π-stacking, sometimes covalent.

```
ΔG = ΔH − TΔS          Kd = exp(ΔG / RT)
```

**At 298 K, 1.36 kcal/mol = 1 log unit of affinity.** Converts energy error to pK error. RMSE ≈ 1.2 pK ≈ 1.6 kcal/mol — worse than the ~1 kcal/mol "chemical accuracy" threshold.

**Enthalpy–entropy compensation:** better H-bond (gains ΔH) usually rigidifies the complex (loses ΔS). Net affinity barely moves. Why potency optimization is slow and why models generalize badly off congeneric series.

### Inhibitor types — each is a different ODE system

| Type | Binds | Vmax | Apparent Km | Constant |
|---|---|---|---|---|
| Competitive | Free E, active site | — | ↑ | Ki |
| Uncompetitive | ES complex only | ↓ | ↓ | Ki′ |
| Non-competitive (pure) | E and ES equally | ↓ | — | Ki = Ki′ |
| Mixed | Both, unequally | ↓ | either | Ki and Ki′ |
| Irreversible / covalent | Forms bond | progressive | — | k_inact/KI |
| Slow / tight-binding | Binds then isomerizes | time-dependent | — | Ki*, residence time |

Intuition: competitive = someone in the parking spot (outcompete with more substrate). Uncompetitive = clamp that only fits once parked (more substrate makes it worse). Non-competitive = sand in the gears. Covalent = welding the gate shut (Ki meaningless; use k_inact/KI). Slow-binding = handcuffs that tighten (residence time often predicts clinical efficacy better than Ki).

---

## 3. Published SOTA

### kcat

| Model | Architecture | Dataset | R² | Error |
|---|---|---|---|---|
| DLKcat | CNN(seq) + GNN(substrate) + attention | BRENDA+SABIO-RK, 16,838 | 0.44 | log₁₀RMSE 1.06, r 0.71 |
| TurNuP | GBM + protein transformers + differential reaction fingerprints | 4,271 | 0.44 | 0.67 at 99–100% seq id → 0.33 below 40% |
| UniKP | ProtT5 + SMILES Transformer + Extra Trees | 15,154 / 1,684 | 0.68 | PCC 0.85 |
| KcatNet | Geometric DL | Genome-scale | 0.69 | RMSE 0.78, MAE 0.55 |
| MMKcat | SMILES Transformer + ESM2 + GCN, fusion Transformer | BRENDA/SABIO-RK + ESMFold | 0.567 | RMSE 1.007, SRCC 0.751 |

### CatPred — the direct benchmark

CatPred-DB: 23,197 kcat · 41,174 Km · **11,929 Ki**. Sequence attention + pLM features; SE(3)-equivariant GNN tested for structure.

| Target | Held-out R² | OOD R² | Within 1 order of magnitude |
|---|---|---|---|
| kcat | 0.607 | 0.390 | ~80% |
| Km | 0.648 | 0.536 | ~87% |
| **Ki** | **0.639** | **0.409** | **~70%** |

**Three findings to build the pitch on:**

1. Substrate-only features give R² 0.465 (Km) and **0.525 (Ki)** — for Ki the enzyme representation contributes almost nothing.
2. 3D structural features via E-GNN did **not** improve over sequence-attention + pLM. Naive structure injection fails.
3. Filtering to the lowest-uncertainty quartile raises R² to 0.78 / 0.76 / 0.61. Uncertainty estimation is where the gains are.

### Kd / binding affinity (PDBbind → CASF-2016)

| Model | Architecture | Pearson r | RMSE (pK) |
|---|---|---|---|
| Pafnucy | 3D CNN | 0.78 | 1.42 |
| DeepAtom | 3D CNN, atom-level | 0.83 | 1.23 |
| AEScore | Atomic environment vectors | 0.83 | 1.22 |
| GB-Score | Gradient boosting | 0.862 | 1.190 |
| EIGN | Equivariant GNN | 0.861 | 1.126 |
| EBA ensemble | 13 base models, averaged + stacked | 0.914 / 0.857 | 0.957 / 1.195 |

**Treat all of these as inflated.** A 5-nearest-neighbour lookup gets Pearson 0.653 on CASF-2016; on the de-leaked CleanSplit, performance collapses to RMSE 1.648. Much of the apparent progress is train–test leakage.

Note also: 0.914 is Pearson *r* (R² ≈ 0.835), not comparable to CatPred's R² without squaring.

### IC50

| Setting | R² | RMSE |
|---|---|---|
| GDSC random split | 0.63–0.77 | 0.98–1.23 |
| GDSC new cell–compound split | 0.56–0.67 | 1.12–1.31 |
| ChEMBL pIC50 published | 0.70–0.86 | — |
| JAK2 pIC50, XGBoost | 0.718 | 0.597 |
| Kinase, scaffold split | 0.45–0.54 | 0.84–0.95 |

---

## 4. The noise floor — read before setting targets

- ChEMBL Ki uncertainty: mean unsigned error 0.44–0.48 pKi units.
- pKi repeatability 0.3–0.4 log units; reproducibility 0.44.
- IC50: mean error 0.44 pKi, SD 0.54, median 0.34.
- Pooling with minimal curation: 65% of points differ >0.3 log units, 27% >1 log unit, Kendall's τ 0.51. Maximal curation: still 48% >0.3, 13% >1.0.
- **R² ≈ 0.31 between independent IC50 assays of the same pair; R² ≈ 0.13 for Ki.**

**Implication:** two labs measuring the *same* pair agree at R² 0.13–0.31. A model reporting R² 0.85 on pooled ChEMBL Ki is fitting assay artifacts. CatPred's Ki R² = 0.639 is near the honest limit of that dataset. You do not beat it with a bigger transformer — you beat it by changing the problem.

### The companion finding — models ignore chemistry

From *Deep learning for enzyme kcat prediction: what works, what doesn't, and why?* (Research Square 2026):

- All models failed to predict absolute kcat accurately across temporal hold-outs, novel enzymes, deep mutational scans, and enzyme–inhibitor pairs.
- Ranking collapsed for sequences dissimilar to training data.
- **Models respond to active-site disruptions but ignore substrate chemistry — unable to distinguish substrates from products or inhibitors.**
- Experimental validation on 98 PjxA xylanase mutants: global correlations <0.3, positive rate <10%.

This mirrors CatPred's ablation from the other side. Both halves of the sequence+SMILES paradigm are weaker than headline R² suggests. **This is the strongest motivation for a physics constraint:** the problem is not capacity, it is that nothing forces the model to respect chemistry.

---

## 5. Nearest prior work

| Paper | Does Ki? | Is a PINN? | What it leaves open |
|---|---|---|---|
| CatPred, EnzyCLIP, UniKP | ✅ (CatPred) | ❌ | No physics at all |
| PINN fCSI / Stiff-PINN / KINNs | ❌ | ✅ | Forward problem only |
| N₂O PINN with trainable Ki | ✅ (as fitted parameter) | ✅ | Soil science, not drug discovery |
| 50-BOA (Nat Commun 2025) | ✅ | ❌ | Classical, one enzyme at a time |
| Hybrid NODE + identifiability | ❌ | ~ | Generic biology |
| ROBUST, LamNet | ✅ | ❌ (MD + regression) | Needs MD per system; doesn't scale |
| **PINN → Ki, generalizing** | — | — | **Open** |

### Detail on the four closest

**PINN on a competitive-inhibition system** (arXiv:2403.11591) — contains a fully Competitive Substrate–Inhibitor (fCSI) section, computing slow invariant manifolds from numerically derived trajectories. Solves the *forward* problem. Differentiate explicitly: we solve the inverse problem.

**PINN with trainable inhibition constants** (Front. Environ. Sci. 2024) — inhibition constants set as trainable parameters inside enzyme kinetic equations. Wrong domain; cite as feasibility proof.

**ROBUST** (2026) — physics-informed ML integrating experiments, MD, and interpretable regression; 157 new inhibition constants, 364 HIV-1 protease–inhibitor pairs; RMSE < 1 kcal/mol (~0.73 log units), generalizing to unseen analogs. Best "physics + Ki" result published. Not a PINN. Single target family, requires MD.

**50-BOA** (Nat Commun 2025) — simultaneous estimation of inhibition constants and identification of inhibition type without prior knowledge of the type. Achieved Kic = Kiu = 0.041 μM. **Your classical baseline, and the source of the harmonic-mean constraint.**

---

## 6. Known traps

**Identifiability.** Competitive and uncompetitive progress curves with identical Ki become nearly indistinguishable under certain assay conditions (PLoS ONE 2012). No model recovers a mechanism the data doesn't encode.

Corroborated from three directions:
- PINN PK paper: NLS silently returns meaningless rate constants where the model is non-identifiable; the PINN exposes it.
- Hybrid NODE paper: network flexibility can itself destroy identifiability of mechanistic parameters.
- Classical: recovering parameters from time-course data requires a stable, unique inverse mapping not guaranteed by existence of a forward solution.

**Mitigation:** run structural identifiability analysis (Fisher information / profile likelihood) *first*. Report where in ([S]/Km, [I]/Ki, time-window) space each mechanism is distinguishable. Then the contribution becomes "recover Ki and mechanism where identifiable, flag non-identifiability honestly where not" — stronger than a raw accuracy claim.

**Initial rates are insufficient.** Initial-rate fitting supports qualitative model selection, not quantitative parameter estimation. Use full progress curves.

**Don't promise first-principles derivation.** Per the JCIM review: estimating transition-state energies at atomic accuracy is computationally challenging for most enzymes, and Km does not always reflect binding affinity. Constrain with relations that are *exactly* true (Cheng–Prusoff, harmonic mean, mass action) — those are free. Transition-state energetics are not.

---

## 7. Design guidance

**From PCINN (arXiv:2608.00212) — the single most useful methodological point found:**

> The credibility of inversion depends on parameter identifiability rather than on fit accuracy itself.

> When part of the physics is known and part is hard to derive, hard-coding the known part and learning only the unknown closure is often more robust and interpretable than imposing all equations as soft constraints.

**Applied:** do *not* add Michaelis–Menten as a soft penalty. Hard-code the known relations into the architecture; let the network learn only the mapping from enzyme/ligand representation → rate constants. UDE-style. Far more defensible than "we added a physics loss and R² rose 0.02."

**From EBA, worth stealing:**
- MAE loss rather than MSE — robust to label outliers from pooled heterogeneous assays.
- The angle feature: angle formed by a residue's Cα, a ligand atom (C/N/O/S), and the next residue's Cα, binned 0–20° at 0.5° intervals. Cheap geometric directionality without 3D convolution.
- Multi-view inputs → per-view CNN → cross-attention fusion.

**From the Nature Comp Sci Perspective (Jurich et al. 2025), two existing modes of physics+ML:**
1. Physics as **features** — MD/QM descriptors as inputs.
2. Physics as **architecture** — structural encoding, residue-indexed input layers.

A PINN is a **third** mode it never discusses: physics as **constraint**. Positioning sentence: *prior work integrates physics as descriptors or architectural priors; we impose it as a differentiable constraint.*

Physics descriptors that have worked as ML inputs (their Fig. 4): ΔG_bind = ΔG_bound − ΔG_unbound; electrostatic stabilization E_ES = −F_enz · u_bond; Rosetta energy terms (Coulombic + Rotamer + HBond + Solvation + Lennard-Jones); RMSD of relevant regions; substrate positioning index.

Evidence physics features beat sequence-only: MD conformational descriptors improved bovine enterokinase mutation-effect prediction; EnzyKR predicted favored enantiomers via active site–reactant interactions; docking scores + QM charges classified nitrilase promiscuity; geometric/dynamic/charge descriptors predicted ene-reductase enantioselectivity; **Rosetta energy terms + sequence identity in a structure-aware protein GCN improved protease specificity** (architecturally closest).

**Caution:** that paper's "physics" means MD/QM per system. Infeasible for 12k Ki pairs on a student budget, needs structures most pairs lack, and lands where ROBUST already is. Your advantage is the opposite — ODE and algebraic constraints cost nothing and need no structure.

---

## 8. Candidate projects

| # | Project | Novelty | Data needed | Status |
|---|---|---|---|---|
| 1 | PINN/UDE for kon, koff, residence time from SPR sensorgrams | Highest — zero prior work; a 2026 review explicitly calls for it | Raw sensorgram traces | Needs instrument access — **check dept** |
| 2 | **Cheng–Prusoff / harmonic-mean-constrained joint Ki + IC50 model** | High | CatPred-DB Ki + ChEMBL IC50 with [S], Km metadata | ✅ public, downloadable now |
| 3 | PINN-constrained kcat/Km generalization extending EnzyCLIP | Medium | What EnzyCLIP already uses | ✅ have it |
| 4 | Inverse PINN on progress curves for Ki + mechanism | High | Time-course data | ❓ unknown |
| — | Ka (activation constant) prediction | High | **No numeric dataset exists** | ❌ not viable |

**Recommendation: #2.** Highest novelty-per-unit-risk. Exact physics constraint, uses embeddings EnzyCLIP already produces, no new data modality, and directly attacks the data-scarcity problem (12k Ki points vs. hundreds of thousands of IC50).

**On #1:** a 2026 *Trends Anal. Chem.* review notes that static AI endpoints overlook kinetic durability, that pharmacological durability depends on dissociation kinetics and residence time, and that SPR sensorgrams can become reusable time-resolved learning signals. Sensorgrams *are* time-course data — solving the data-modality problem. Governing ODEs are exact (1:1 Langmuir + mass transport). Classical global fitting is fragile with noisy traces. Catch: raw traces are rarely published.

**On Ka:** BRENDA groups "Activating Compounds" with *ligand-list* fields, not *kinetic-value* fields — it records that X activates Y, qualitatively. No Ka column exists the way Ki, Km, kcat do. No labels → no target. State of the art is binary network reconstruction (Mol. Syst. Biol. 2025: 187 enzymes, 201 metabolites, 874 activation links in yeast). A Ka dataset would be a database paper, not an ML paper.

---

## 9. Open questions blocking design

1. Supervisor — Fahad (EnzyCLIP corresponding author) or someone else?
2. Time-course / progress-curve data — any access? Decides between #2 and #4.
3. SPR instrument access in the Bioengineering dept? Decides whether #1 is live.
4. Compute budget — determines whether any MD-derived feature is on the table.

---

## 10. References

★ = priority

### Own group
- **EnzyCLIP: A Cross-Attention Dual Encoder Framework with Contrastive Learning for Predicting Enzyme Kinetic Constants** — Khan, Fahad, Priyanka, Chandra, Singh. arXiv:2512.00379

### PINNs on chemical / enzyme kinetics
- ★ Raissi, Perdikaris, Karniadakis. **Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear PDEs.** *J. Comput. Phys.* 378 (2019)
- ★ **A physics-informed neural network method for the approximation of slow invariant manifolds for stiff systems of ODEs** — arXiv:2403.11591 *(fCSI competitive-inhibition section)*
- ★ **Stiff-PINN: Physics-Informed Neural Network for Stiff Chemical Kinetics** — arXiv:2011.04520
- ★ Yazdani et al. **Systems biology informed deep learning for inferring parameters and hidden dynamics** — PMC7710119
- **Kinetics-Informed Neural Networks** — Gusmão et al., arXiv:2011.14473
- De Florio, Schiassi, Furfaro. **PINNs and functional interpolation for stiff chemical kinetics.** *Chaos* 32(6) (2022)
- ★ **PINNs for Chemotherapy Pharmacokinetics: Benchmarking the Clinical Estimator and Exposing Parameter Identifiability** — arXiv:2606.12658
- **PINNs for Modeling Postprandial Plasma Amino Acids Kinetics in Pigs** — PubMed 41751095
- **Learning Chemotherapy Drug Action via Universal PINNs** — arXiv:2404.08019
- ★ **PCINN for Real-Time Spatial-ALD Coverage Prediction and Reliable Kinetics Inversion** — arXiv:2608.00212
- **A PINN Approach to Over-Equilibrium Dynamics in Conservatively Perturbed Linear Equilibrium Systems** — *Entropy* 28(1):9
- Karniadakis et al. **Physics-informed machine learning.** *Nat. Rev. Phys.* 3:422 (2021)

### Physics-informed work touching inhibition constants
- ★ **Developing a hybrid data-driven and informed model for prediction and mitigation of agricultural nitrous oxide flux hotspots** — *Front. Environ. Sci.* (2024)
- ★ **A Dynamics-Informed Machine Learning Framework for Inhibitor Optimization Against Quickly Evolving Targets to Avoid Resistance** (ROBUST) — PMC13648549

### Ki / kcat / Km prediction (ML)
- ★ **CatPred: a comprehensive framework for deep learning in vitro enzyme kinetic parameters** — Boorla & Maranas, *Nat. Commun.* 16:2072 (2025)
- ★ **Advances in Machine Learning Models for Predicting Enzyme Kinetic Parameters** — *JCIM* 66(1):42
- ★ **Deep learning for enzyme kcat prediction: what works, what doesn't, and why?** — Research Square rs-9154046
- **Turnover number predictions for kinetically uncharacterized enzymes using machine and deep learning** (TurNuP) — *Nat. Commun.* 14 (2023)
- **Deep learning allows genome-scale prediction of Michaelis constants from structural features** — *PLoS Biol.* (2021)
- **A geometric deep learning framework for genome-wide prediction of enzyme turnover number** (KcatNet) — *Genome Biology* (2026)
- **KinForm: Kinetics-Informed Feature Optimised Representation Models for Enzyme kcat and KM Prediction** — arXiv:2507.14639
- **MPEK** — *Brief. Bioinform.* 25(5) (2024)
- **DeepEnzyme** — *Brief. Bioinform.* 25(5) (2024)
- **IECata: interpretable bilinear attention network and evidential deep learning improve catalytic efficiency prediction** — PMC12205960
- **SAKPE** — bioRxiv · **PMAK** — PMC12917189 · **EnzymePlex** — bioRxiv
- **KinasepKipred: A Predictive Model for Estimating Ligand-Kinase Inhibitor Constant (pKi)** — bioRxiv
- **Kinetic parameter prediction using neural networks identifies limitations to C₄ photosynthesis** — Wendering, *New Phytologist* (2026)
- *DLKcat* and *UniKP* — exact titles/venues unverified; check before citing

### Physics-informed binding affinity
- ★ **PIGNet: a physics-informed deep learning model toward generalized drug–target interaction predictions** — *Chem. Sci.* 13:3661 (2022)
- ★ **Resolving data bias improves generalization in binding affinity prediction** — *Nat. Mach. Intell.* (2025) *(CleanSplit)*
- **Ensembling methods for protein-ligand binding affinity prediction** (EBA) — Sattar et al., *Sci. Rep.* (2024)
- **SPIN: SE(3)-Invariant Physics Informed Network** — arXiv:2407.11057
- **StructureNet** — *Bioengineering* 12(5):505 (2025)
- **Curvature-Informed Potential Energy Surface** — arXiv:2606.14217
- **IPBind** — *IEEE OJEMB* (2026)
- **PhysDual-GCN (DYRK2)** — *Sci. Rep.* (2026)
- **LamNet** — *Natl. Sci. Rev.* (2025)
- **ThermoLearn** — *J. Cheminform.* (2025)
- **Pafnucy** arXiv:1712.07042 · **DeepAtom** arXiv:1912.00318 · **AEScore** *J. Cheminform.* (2021)
- ★ **Physics-based modeling in the new era of enzyme engineering** — Jurich, Shao, Ran & Yang, *Nat. Comput. Sci.* 5:279–291 (2025)

### Classical inhibition-constant estimation
- ★ **Optimizing enzyme inhibition analysis: precise estimation with a single inhibitor concentration** (50-BOA) — *Nat. Commun.* (2025)
- ★ **Improved Inhibitor Screening Experiments by Comparative Analysis of Simulated Enzyme Progress Curves** — *PLoS ONE* (2012)
- **Kinetic Modeling of Time-Dependent Enzyme Inhibition by Pre-Steady-State Analysis of Progress Curves: Galantamine** — PMC9105972
- **From Michaelis–Menten parameters to microscopic rate constants: an inversion approach** — bioRxiv (2025)
- **On the estimation errors of KM and V from time-course experiments** — bioRxiv 068015
- **Mechanism of Action Assays for Enzymes** — *Assay Guidance Manual*, NCBI

### Data quality / noise floor
- ★ **Combining IC50 or Ki Values from Different Sources Is a Source of Significant Noise** — *JCIM* (2024)
- ★ **Comparability of Mixed IC50 Data – A Statistical Analysis** — Kalliokoski et al., *PLoS ONE* (2013)
- **Best practices for constructing, preparing, and evaluating protein-ligand binding affinity benchmarks** — arXiv:2105.06222
- **Scaffold-Aware Evaluation Reveals Substantial Performance Inflation in EGFR pIC50 Benchmarks** — ChemRxiv
- **Benchmarking deep learning models for predicting anticancer drug potency (IC50)** — *Commun. Chem.* (2026)

### Identifiability / neural ODEs / UDEs
- ★ **Robust parameter estimation and identifiability analysis with hybrid neural ODEs in computational biology** — *npj Syst. Biol. Appl.* (2024)
- **Learning dynamical systems with biochemically informed neural ODEs** — PMC13232199
- **Kinetic Modeling of Enzymatic Cephalexin Synthesis with Neural ODEs and Surrogate-Accelerated Bayesian Inference** — *ACS Catal.* (2026)
- **Functional and parametric identifiability for universal differential equations** — arXiv:2510.14140
- **An analysis of Universal Differential Equations for data-driven discovery of ODEs** — arXiv:2306.10335
- **Reliable mechanistic operator recovery with biologically-informed neural networks** — arXiv:2607.07425
- **Estimating and Assessing Differential Equation Models with Time-Course Data** — arXiv:2212.10653
- Rackauckas et al. **Universal Differential Equations for Scientific Machine Learning**

### Kinetics / SPR / activators
- ★ **From affinity to kinetics: SPR as the analytical backbone of AI-driven drug discovery** — *Trends Anal. Chem.* (2026)
- **An enzyme activation network reveals extensive regulatory crosstalk between metabolic pathways** — *Mol. Syst. Biol.* (2025)
- **BRENDA in 2026** — *Nucleic Acids Res.*, gkaf1113
- **ADDZYME** — *J. Chem. Sci.* 136:47

### Databases
- CatPred-DB · BRENDA · SABIO-RK · ChEMBL · PDBbind / CASF-2016 · CleanSplit · ProteinGym · IntEnzyDB · BioFragment Database

---

### If you read only five

1. 50-BOA (*Nat. Commun.* 2025) — the classical baseline and the harmonic-mean constraint
2. PINN PK identifiability (arXiv:2606.12658) — how this fails, and how to report it
3. PCINN (arXiv:2608.00212) — known-physics + learned-closure design principle
4. Hybrid NODE identifiability (*npj Syst. Biol.* 2024) — the main technical risk, and a mitigation
5. PLoS ONE 2012 — why mechanism classification may be impossible under some conditions
