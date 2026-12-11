# The framework, end to end

What this document is: the pipeline as the code actually implements it, in the
order it runs, with the exact commands. Every number below was recomputed from
the current parquet files and the current `results/itc_ladder.json`; nothing is
quoted from an earlier write-up. Where the code does not yet do what the spec
argues for, that is stated in [§6](#6-implemented-vs-specified) rather than
glossed.

Read it in this order: preprocessing (§1) produces the tables, §2 describes
what the model is, §3 how it trains, §4 how it is tested, §5 what it scored.

---

## 0. The shape of the problem

Two labels per row, measured on the same calorimeter run:

- `pKd_obs` — observed affinity, `-log10 Kd`
- `dH_obs` — observed binding enthalpy, kJ/mol

They are not independent targets. A calorimeter measures heat directly, so ITC
supplies a value *and* the temperature derivative of the free energy at the
same point. That makes the thermodynamic identities — Gibbs, van 't Hoff,
Kirchhoff — available as **hard constraints inside the forward pass**, not as
penalties added to a loss. This is the single most important design fact about
the framework and the reason it is *not* a PINN (§2.4).

The observables are also condition-dependent in a known way. What binds is one
protonation state of the compound and one of the zinc-bound water; the buffer
takes up or releases the protons. Wyman/Tanford linkage says how much of the
observed enthalpy is the binding event and how much is proton transfer. All of
those inputs are tabulated in PLBD, so the linkage can be *computed*, not
learned.

---

## 1. Preprocessing

Six steps. Steps 2–5 are only needed for the structural terms; a run on
thermodynamics alone needs step 1 and the gate.

Everything runs under the project venv. `-E -P` is deliberate: `-P` drops the
script's own directory from `sys.path` so a stray module in `data/` cannot be
imported, while `-E` keeps the venv's site-packages (plain `-I` implies `-s`
and breaks `pandas`).

### Step 1 — build the modelling table

```powershell
.\.venv\Scripts\python.exe -E -P src/plbd_data.py --cache <dir-with-plbd_tables> --out data/processed/plbd_merged.parquet
```

**This step cannot be re-run from the current checkout.** `--cache` wants a
directory holding `plbd_tables/*.csv` — a PLBD table export — and no such
directory exists on disk; `data/raw/` holds only the two BindingDB zips, the
`pdb/` coordinates and the `plbd_kinetics/` NDJSON snapshot. The two parquet
tables in `data/processed/` are the durable artifacts of this step, and
`results/plbd_join_summary.json` is its tracked record (`data/` is gitignored
in full). Rebuilding requires re-exporting the tables from PLBD first; steps
2–6 and all training run off the parquet files as they stand.

`src/plbd_data.py` joins PLBD's `experiment_itc` to everything the linkage
physics needs and to PLBD's own *intrinsic* enthalpies, which serve as an
answer key. PLBD writes every reference cell as `VD12-70 (id = 2380)`, so ids
are parsed out of the text rather than matched on label strings.

It writes **two different tables**, and which one you pass downstream changes
the experiment:

| output | flag | rows | usable | aux (TSA) rows |
|---|---|---|---|---|
| `plbd_itc.parquet` | `--no-tsa` | 1,217 | 1,198 | 0 |
| `plbd_merged.parquet` | default | 10,217 | 10,164 | 8,966 |

The second adds PLBD's thermal-shift (TSA) measurements. TSA records affinity
but never enthalpy, so those rows are *auxiliary*: they carry a `pKd` label at
a measured technique offset and no `dH` label at all. Every published result in
`results/itc_ladder.json` was built on the first table — see §6, gap (a).

Protonation values are tabulated per temperature (mostly 25 and 37 °C) while
ITC runs span 7–43 °C. Values are matched on exact temperature where possible
and otherwise on the nearest tabulated temperature, with the gap recorded in
`*_T_gap` so a strict subset can be selected later.

`plbd_itc.parquet` is write-protected by the script itself — it refuses to
overwrite without `--force`, because the ladder results were built on it.

### Step 2 — pull the crystal structures

```powershell
.\.venv\Scripts\python.exe -E -P src/structure_data.py
```

Pulls two PLBD tables that the thermodynamic route never touched:
`crystal_structure` (226 rows) and `structure_thermodynamics` (263 rows — PLBD's
own structure-to-measurement join). Merges them on `label`, joins to
`plbd_merged`, writes `data/processed/plbd_structures.parquet` (263 × 26) and
`data/raw/plbd_kinetics/pdb_ids.txt` (226 ids).

The API caps a page at 100 rows and pages on `offset`; a large `limit` is
silently ignored, which is why the fetch loops. `--cache-only` reuses the
snapshot in `data/raw/plbd_kinetics/`.

Coverage: 150 of 263 structure rows name a pair we model, 145 distinct pairs,
94 with calorimetry, 126 compounds, 22 proteins. Resolution 0.98–2.50 Å,
median 1.57, 99 below 1.5 Å.

### Step 3 — download and verify the coordinates

```powershell
.\.venv\Scripts\python.exe -E -P src/pdb_coords.py
```

Downloads from RCSB (`.pdb`, falling back to `.cif`) into `data/raw/pdb/`
(223 files, ~135 MB) and writes `data/processed/pdb_verified.parquet`
(226 × 23). `--verify-only` re-checks without downloading.

Result: 176 PDB-format, 47 mmCIF, **3 missing** — those three carry internal
crystal codes rather than PDB accessions and do not exist at RCSB.

The verification is the real product of this step:

| check | result |
|---|---|
| zinc present | 219 / 223 |
| a ligand identified | 222 / 223 |
| resolution matches PLBD (±0.05 Å) | **204 / 204** |
| Zn–ligand distance | median 1.92 Å, range 1.43–5.05 |

1.92 Å is the textbook Zn–N sulfonamide bond. Recovering it from files we
parsed ourselves, on pairs PLBD assigned, is the strongest single check that
files, parser and PLBD's pairing all agree.

Two parser traps are handled in `src/pdb_parse.py`, which both this step and
step 4 import so they cannot drift:

- `REMARK   2 RESOLUTION.    1.50 ANGSTROMS.` — taking the first float on the
  line returns the remark number `2`, which silently set every PDB-format
  resolution to 2.00. Split on `RESOLUTION.` first.
- "largest non-solvent HETATM group" picks the NAG-BMA-MAN glycan tree over
  acetazolamide in 3IAI and 4LU3. Pick the group nearest the zinc instead,
  falling back to largest only when there is no zinc.

### Step 4 — compute the three non-thermodynamic terms

```powershell
.\.venv\Scripts\python.exe -E -P src/structure_physics.py
```

Writes `data/processed/structure_physics.parquet` (223 × 22). Shrake-Rupley
SASA with 256 golden-spiral sphere points, 1.4 Å probe, Bondi vdW radii.

| term | columns | what it is | measured |
|---|---|---|---|
| desolvation | `buried_sasa`, `buried_frac`, `buried_apolar`, `buried_polar`, `n_charged_within_12a` | the *geometry* a Poisson–Boltzmann solver consumes, not an energy | buried SASA median 416.5 Å² (227–581), buried fraction 0.818 (0.62–0.92), apolar 196.5, polar 218.1, charges within 12 Å median 9 (4–16) |
| ordered water | `n_water_bridging`, `n_water_5a`, `water_bfac_ratio` | discrete site occupancy; no PDE | bridging median 1 (0–5), within 5 Å median 6 (0–18), B-factor ratio 1.75 |
| His64 | `his64_present`, `res64_identity`, `his64_conf`, `his64_ne2_zn_dist`, `his64_lig_dist`, `his64_bfac_ratio` | the crystallographic observable of side-chain sampling; no PDE | present 151/223; rotamer out 132 / in 19; NE2–Zn median 11.68 Å (5.90–12.56), ligand distance median 5.51 Å (1.44–8.81) |

The SASA prefilter (`tr.max() + cr.max()`) is exact — verified byte-identical
at 326.93 Å² both ways — and takes the per-structure cost from ~6 s to 0.06 s.

A third parser trap: taking the first chain alphabetically pairs residue 64 of
one monomer with a ligand bound to another, which put `his64_lig_dist` at up to
65.4 Å. Choose the chain whose residue 64 is nearest the ligand → 1.44–8.81 Å.

**The confound check is part of this step, not an afterthought.** Correlation
of each structural column with resolution:

| column | r vs resolution | verdict |
|---|---|---|
| `n_water_5a` | **−0.455** | 20% of it is data quality. Leakage channel. Do not use. |
| `water_bfac_ratio` | **−0.444** | same |
| `n_water_bridging` | −0.169 | the water column to carry |
| `his64_bfac_ratio` | +0.180 | marginal |
| `his64_ne2_zn_dist` | +0.032 | clean |
| `buried_sasa` | −0.054 | clean |
| `buried_frac` | −0.078 | clean |
| `buried_apolar` | +0.003 | clean |
| `buried_polar` | −0.089 | clean |
| `charge_env_descr` | +0.047 | clean |
| `n_charged_within_12a` | +0.090 | clean |

Every desolvation column sits under 0.09 in absolute value; n = 204, the
structures whose resolution we could read off the file.

A better-resolved structure has more modelled waters. A model given the raw
count learns crystallographic practice, not solvation.

### Step 5 — attach the structural columns to the modelling table

```powershell
.\.venv\Scripts\python.exe -E -P src/structure_join.py
```

Writes `data/processed/plbd_merged_struct.parquet` (10,217 × 60, +27 columns).
A pair can have several structures; the aggregation rule is **best resolution
wins**, with `n_structures_for_pair` kept so a later model can down-weight a
pair supported by one mediocre structure.

Nothing is imputed and nothing is scaled. That is deliberate: whatever consumes
these columns has to decide explicitly what to do about the rows with no
structure, and they are the large majority:

| | with a structure | |
|---|---|---|
| all rows | 397 of 10,217 | 3.9% |
| ITC rows (ΔH present) | 178 of 1,186 | 15.0% |
| distinct pairs, all | 144 | |
| distinct pairs, ITC | 92 | |

The three terms also have **different support** within those 397 rows —
desolvation 397/397, His64 only 253/397 — so one `has_structure` flag would
silently impute two of them.

The gold subset — structure *and* ΔH *and* Kb — is **178 rows, 92 pairs**.

(`src/structure_join.py`'s module docstring used to say "the 76% of rows with
no structure". That number does not reproduce from the table the script itself
writes; it has been corrected in the source to the figures above, which the
script prints on every run.)

### Step 6 — the gate

```powershell
.\.venv\Scripts\python.exe -E -P experiments/consistency_check.py
```

Recomputes roughly thirty numeric claims from the parquet files and prints PASS
or MISMATCH for each. A MISMATCH is usually two defensible definitions of the
same quantity rather than an error, so where a claim depends on how a "pair" is
counted it tries every reasonable key and reports which one fits. Run it after
any ingest. It currently passes on all checked claims.

It also prints the three things a training run must respect:

1. **Per-term support differs.** Desolvation, bridging water and His64 are
   defined on different row sets.
2. **His64 is isoform-specific and nearly constant.** Residue 64 across the
   223 parsed structures is HIS 151, ASN 42, SER 19, TYR 6, LEU 4, TRP 1 — so
   it is HIS in 253 of 397 structural rows, and among those it sits "out" in
   ~95%. That is correct physics (a sulfonamide displaces the zinc water and
   pushes His64 out) and a nearly useless *feature* here.
3. **Structural data is missing not at random by isoform, and isoform is the
   split variable.**

| isozyme | ITC rows | with structure | |
|---|---|---|---|
| CA II | 322 | 99 | 31% |
| CA XIII | 226 | 34 | 15% |
| CA XII | 173 | 41 | 24% |
| **CA VII** | **149** | **0** | — |
| **CA I** | **126** | **0** | — |
| CA IX | 33 | 2 | 6% |
| CA IV | 17 | 1 | 6% |
| CA VI | 6 | 1 | 17% |
| **CA VA** | **4** | **0** | — |
| **CA VB** | **2** | **0** | — |

149 + 126 + 4 + 2 = **281 ITC rows (24%)** sit on isozymes with no structure in
the exact-pair join. A
structural term can therefore lift an in-family score while doing nothing on
the held-out-family test. §4.4 states the consequence as a binding rule.

---

## 2. The framework

### 2.1 Features — what the encoder sees

| block | dims | content |
|---|---|---|
| ligand | 444 or 504 | Morgan fingerprint, radius 2, 512 bits, with constant bits dropped |
| protein | 23 | 20 amino-acid fractions + 3 global descriptors |
| **`pair_x`** | **467 or 527** | the concatenation |

The two numbers are real and depend on which table you loaded: 444 informative
bits on `plbd_itc.parquet`, 504 on `plbd_merged.parquet`, because the TSA rows
bring compounds that light up bits the ITC-only subset never sets. **Feature
dimension is therefore not a constant of the framework**, and a checkpoint
trained on one table cannot be loaded against the other.

`pair_x` is a *pair* descriptor: no temperature, no pH, no buffer. That is what
makes the condition holdouts a real test.

### 2.2 Conditions — two tiers, on purpose

| tensor | dims | content |
|---|---|---|
| `cond_basic` | 2 | `(T_K − 310.15)/10`, `pH − 7.0` |
| `cond_full` | 20 | the above, plus each of six linkage inputs scaled with its own presence mask (12), plus six engineered physics products |

The six linkage inputs are `pKa_cmpd`, `dHa_cmpd`, `pKa_Zn`, `dHa_Zn`,
`pKa_buf`, `dHa_buf`. The engineered products are the protonated fractions
`f_c`, `f_z`, the two enthalpy contributions, and the two term-live masks.

Missing values are imputed to a *neutral* constant (7.0 for a pKa, 0.0
otherwise) and paired with a mask, so an imputed value never looks like an
informative one. That specific mistake inflated a multi-condition count by 89%
earlier in the project.

`cond_full` exists so that rung B is handed the engineered feature itself.
Only *structure* then separates B from the physics rungs.

### 2.3 The ablation ladder

Five rungs. Every rung has one encoder and two pair-level outputs; what changes
is whether conditions enter the network or enter a closed form.

| rung | encoder input | conditions | what it predicts |
|---|---|---|---|
| **A** `A_direct` | `pair_x`, `cond_basic` | into the network | `dH_obs`, `pKd_obs` directly |
| **B** `B_direct_linkage` | `pair_x`, `cond_full` | into the network | same |
| **C** `C_physics_fixed` | `pair_x` only | closed form | `dH_int`, `pKd_int`; linkage with every stoichiometry pinned at 1 |
| **D** `D_physics_learned` | `pair_x` only | closed form | same, four stoichiometries learned |
| **E** `E_physics_dCp` | `pair_x` only | closed form | D plus a ΔCp head, so enthalpy carries temperature dependence and affinity follows through van 't Hoff |

**B is the baseline that matters.** It has strictly more input than any physics
rung and the same number of free outputs. If the physics rungs beat A but not
B, the win was the features, not the structure.

**C is predicted to be poor, and that is the point.** The cross-buffer
measurement puts the enthalpy stoichiometry at 0.51 with CI [0.38, 0.64], so
unity is not a neutral default — it is a wrong one. C measures the cost of
believing a textbook value.

Capacity is **not** held equal across rungs: `tune()` picks hidden size and
regularisation per rung by validation loss, so rungs span ~16k–80k parameters
(measured: C 16,226; E 34,567; A 34,626; D 77,190; B 79,746). Equal tuning
effort was preferred over equal capacity, because handicapping the strong
baseline would manufacture a physics result.

In C/D/E conditions never reach the encoder. The physics rungs have no way to
memorise a temperature or a buffer because they never see one.

### 2.4 The physics is embedded, not penalised — why this is not a PINN

A classical PINN (Raissi et al.) puts a network over coordinates, samples
collocation points, forms the differential residual by autodiff and adds it to
the loss with a weight λ. The constraint is *soft*: it is satisfied to within an
optimisation trade-off.

This framework does none of that. There is no `collocation`, no `residual_loss`,
no `lambda_phys` and no autodiff-derived residual anywhere in `src/`. Instead:

```python
dS0   = PI.dS0_from_dH_and_pKd(dH0, pkd_int)          # Gibbs, pinned
ln_Kd = PI.ln_Kd_observed(dH0=dH0, dS0=dS0, dCp=dCp, T=..., pH=...,
                          m_c=..., m_z=...)
dh    = PI.dH_observed(dH0=dH0, dCp=dCp, T=..., n_H=..., n_Zn=...)
```

ΔS₀ is **not a head**. It is computed from ΔH₀ and pKd by the Gibbs identity,
so the Gibbs relation holds exactly, at every step, by construction. Van 't
Hoff and Kirchhoff enter the same way. This is the hard-constrained /
physics-embedded family (the Hamiltonian- and Lagrangian-network lineage), not
the PINN family.

The distinction is not pedantic. Gibbs, van 't Hoff and Kirchhoff are
*identities*, not a model of the system — there is nothing to discover in them
and no reason to pay an optimisation penalty for a relation that can be made
exact. A soft residual would be strictly worse: the same physics, satisfied
approximately, with one more hyperparameter.

**For the three non-thermodynamic terms the answer is the same, for a different
reason.** Only desolvation is governed by a PDE (Poisson–Boltzmann). The
measured error budget rules a PINN out:

| PB-PINN benchmark | published error | vs our 0.378 kcal/mol floor |
|---|---|---|
| Born ion, 1 Å sphere | 0.88 kcal/mol | 2× |
| sphere, off-centre charge | 1.14 | 3× |
| arginine, 27 atoms | 1.93 | 5× |
| protein G (1pgb, 855 atoms) | 10.35 | 27× |
| ubiquitin (1ubq, 1231 atoms) | 17.77 | 47× |

The floor is the replicate noise, 0.277 pKd × 1.364 kcal/mol per pKd unit at
298.15 K. Our proteins are ~2,000 atoms. Binding ΔG is a small difference of
two large solvation energies with no guarantee the errors cancel, so a method
that is 27–47× over the noise floor on the absolute quantity cannot be used for
the difference. A validated conventional solver (APBS, Delphi) wins outright.

Ordered water is discrete site occupancy; His64 is conformational sampling.
Neither is a PDE, so neither is PINN-shaped at all.

The one place the answer flips: **ε_protein as an inverse problem** on the 92
gold pairs. That is estimating a physical constant from data under a PDE
constraint, which is what PINNs are genuinely good at — and it produces a
number, not a predictor. Not implemented.

### 2.5 The structural terms in the framework

Implemented in `itc_data._struct_block`, switched on by `--struct`. They are
**per-pair** quantities, so they are appended to `pair_x`, not to the condition
tensor. That placement is the point: rungs C/D/E can consume them while still
never seeing a temperature, a pH or a buffer.

16 columns, grouped by term so each term carries its own mask:

| group | columns | scale |
|---|---|---|
| desolvation | `buried_sasa`, `buried_frac`, `buried_apolar`, `buried_polar`, `n_charged_within_12a`, `mask_desolv` | 400, 1, 200, 200, 10 |
| water | `n_water_bridging`, `mask_water` | 2 |
| His64 | `his64_ne2_zn_dist`, `his64_lig_dist`, `mask_his64`, `his64_present`, `his64_conf_in` | 10, 10 |
| control | `resolution`, `n_structures_for_pair`, `mask_ctrl` | 2, 2 |

Three rules are enforced in the code, not left to the caller:

- **One mask per term.** `mask_desolv` is live on 397 rows, `mask_water` on
  397, `mask_his64` on only **253**, `mask_ctrl` on 375 (22 structures have no
  readable resolution). A single `has_structure` flag would silently impute two
  of the three terms.
- **Nothing is imputed to a plausible value.** A missing column becomes 0 after
  scaling, which is outside the live range of everything carried here —
  `buried_frac` spans 0.62–0.92, `resolution` 0.98–2.50 — and the term's mask
  says it is missing.
- **`n_water_5a` and `water_bfac_ratio` are excluded by construction**, not by
  convention. They are the two columns the confound check failed.

`his64_conf` is one-hot as a single `his64_conf_in` indicator, and it is
expected to do nothing: the rotamer is "out" in 132 of 151 structures.

**The masks are an isoform proxy.** Coverage is missing not at random by
isoform and isoform is the split variable, so the mask itself carries partial
isoform information. That is not a flaw to be patched away — it is precisely
why scoring is split per subset (§4.4). Within either subset the mask is
near-constant and cannot stand in for the isoform.

### 2.6 The per-enzyme random effect — components 3 and 4

Switched on by `--enz-effect`. One scalar offset per enzyme on each intrinsic
quantity, `b_pkd` and `b_dh`, held as a **buffer table rather than as
parameters**:

```
b_t = Σ_i r_i / (n_t + λ_enz)
```

summed over enzyme `t`'s own labelled training rows, with `r` the residual of
the pooled model. Three properties follow from that one line, and all three are
the reason it is not an `nn.Embedding`:

- **At n_t = 0 the offset is exactly 0.** An enzyme with no training rows gets
  the pooled prediction, not a randomly-initialised vector. This is what makes
  `enzyme_holdout` a meaningful split rather than a lottery.
- **The shrinkage scales with n_t automatically.** Two rows move the offset a
  little, two hundred move it nearly to the local mean. There is no schedule to
  tune — which matters, because a fixed penalty is exactly what made the old
  few-shot curve worse at N=2 than at N=0.
- **Adaptation needs no gradient steps.** `ITCModel.adapt` takes a support set
  and writes the table. The network is frozen; one forward pass and a division
  serve a new enzyme. An embedding row, being a parameter, would need
  fine-tuning to acquire a value, and carries no record of how many rows backed
  it, so it cannot shrink.

**The offsets enter the intrinsic quantities, before the physics**, so they flow
through Gibbs, van 't Hoff and the linkage terms. That is the opposite of how
`aux_offset` is treated, and for the opposite reason: an enzyme that binds an
inhibitor more tightly differs in real binding free energy, whereas a technique
offset is an instrument artefact that must not reach the thermodynamics.

Two details that make the closed form available at all:

- Each observed quantity is its intrinsic counterpart plus an **additive**
  condition correction — `pKd_obs = pKd_int + f(T, pH)` through `ln Kd`, and
  `dH_obs = dH₀ + ΔCp·dT +` linkage. So a residual measured on the observed
  scale is the same number as one on the intrinsic scale, and the update needs
  no inversion of the physics.
- The table is refit every 10 epochs from a no-grad pass, making the fit block
  coordinate descent: a gradient step on the trunk with offsets fixed, then a
  re-solve of the offsets with the trunk fixed. Both blocks descend the same
  objective.

**Training rows use leave-one-out offsets** (`loo_intercepts`). Without that, a
row's own label enters its own prediction — at n_t = 1 the prediction would be
`f + (y − f)/(1 + λ)`, which is partly just the answer — and the training loss
would be optimistically biased. Dropping row *i* from its own group's sum and
count fixes it exactly and costs nothing, since both are already computed. Test
rows read the table, which they never touched.

The ridge-level counterpart, used by the two experiments in `experiments/`,
lives in `src/hier.py` and adds a per-enzyme random **slope** as well, so the
two can be compared: `K = G/λ_g + (G∘S)/λ_d + S/λ_b`.

---

## 3. Training

```powershell
.\.venv\Scripts\python.exe -E -P src/train_itc.py --rungs A_direct B_direct_linkage C_physics_fixed D_physics_learned E_physics_dCp --seeds 0 1 2 --epochs 1500
```

The per-enzyme random effect (§2.6) is off by default. To measure it, run the
two arms with `--no-tune` so every candidate shares one configuration and the
only variable left is the effect itself:

```powershell
.\.venv\Scripts\python.exe -E -P src/train_itc.py --data data/processed/plbd_merged.parquet --splits enzyme_holdout enzyme_fewshot --rungs A_direct B_direct_linkage E_physics_dCp --seeds 0 1 2 --epochs 1500 --no-tune --out results/enz_off.json
```

```powershell
.\.venv\Scripts\python.exe -E -P src/train_itc.py --data data/processed/plbd_merged.parquet --splits enzyme_holdout enzyme_fewshot --rungs A_direct B_direct_linkage E_physics_dCp --seeds 0 1 2 --epochs 1500 --no-tune --enz-effect --lam-enz 30 --out results/enz_on.json
```

| flag | default | note |
|---|---|---|
| `--data` | `plbd_itc.parquet` | **the default has zero auxiliary rows.** Pass `data/processed/plbd_merged.parquet` for the 8,966 TSA rows |
| `--struct` | off | append the §2.5 block; needs `plbd_merged_struct.parquet` |
| `--config-from` | none | reuse an earlier ladder's per-(split, rung) hyperparameters instead of re-tuning |
| `--rungs` | all five | |
| `--splits` | all six | |
| `--seeds` | `0 1 2` | |
| `--epochs` | `1500` | |
| `--no-tune` | off | uses `GRID[0]` for every rung — not a fair comparison against a tuned run |
| `--out` | `results/itc_ladder.json` | |

A tuned run is 5 rungs × 6 splits × (6 grid + 3 seeds) = 270 fits. Training is
**full-batch** — one gradient step per epoch over the whole training set — so
cost scales with row count, not with batches: measured at ~0.055 s/epoch on
7,794 training rows, so ~83 s per 1500-epoch fit, ~6 h for a tuned ladder on
`plbd_merged`. With `--config-from` it is 90 fits, ~2 h.

`--config-from` is how two ladders are made comparable. Re-tuning each would
confound the change in data with a change in capacity; reusing the published
configurations leaves the data as the only variable. The limitation is stated
in the output JSON rather than hidden: those configurations were selected by
validation loss on the ITC-only table.

Every run records `data_path`, `with_struct`, `config_from`, `struct_cols`,
`n_features` and `n_aux_rows`, because without them two ladder JSONs are not
comparable and nothing in the file says why.

### 3.1 Hyperparameter selection

Six configurations, `(hidden, dropout, weight_decay, lr)`:

```
(64, 0.2, 1e-4, 3e-3)   (64, 0.4, 1e-3, 3e-3)   (128, 0.3, 1e-3, 1e-3)
(32, 0.1, 1e-4, 3e-3)   (128, 0.5, 1e-2, 1e-3)  (32, 0.3, 1e-3, 1e-2)
```

`tune()` picks per (rung, split) by validation loss. Optimiser is Adam with a
separate no-decay parameter group for the physics scalars, so weight decay
never pulls a stoichiometry toward zero.

### 3.2 The loss

```python
l_pkd = masked_mse(out["pkd"], y_pkd, m_pkd) / stats["pkd_sd"] ** 2
l_dh  = masked_mse(out["dh"],  y_dh,  m_dh)  / stats["dh_sd"] ** 2
total = l_pkd + w_dh * l_dh
if dCp_weight and dCp is not None:
    total = total + dCp_weight * (dCp ** 2).mean()
```

Two data terms, each normalised by the *measured* spread of its own label so
kJ/mol and pKd units are commensurable, plus one optional shrinkage term. Note
what is absent: no differential residual, no λ on a physics term. The physics
is in the forward pass (§2.4), so there is nothing here to weight.

`stats` comes from `stats_for(split)` — training-fold statistics only.
`ITCData` deliberately exposes **no dataset-wide `stats`**, so a leak through
normalisation fails loudly instead of silently.

`dCp_weight = 0.05` is applied in training only. The ΔCp head is
zero-initialised and bounded, `dCp = tanh(head(z)) * 4.0`, so rung E starts
exactly at rung D and has to earn any temperature dependence.

### 3.3 Auxiliary (TSA) rows

TSA measures affinity by a different technique with a measured offset:
**+0.301 pKd, sd 0.591**, over the 608 (compound, protein batch, T, pH) cells
PLBD records under both techniques. Two mechanisms handle this:

- a learned scalar `aux_offset`, initialised at the measured 0.301 so the fit
  starts where the measurement says rather than at zero
- an inverse-variance down-weight,
  `w_aux = (σ_ITC / σ_aux)² = (0.277 / 0.569)² = 0.237`

σ_ITC = 0.277 is measured over 187 replicate cells; σ_aux = 0.569 is replicate
noise plus unexplained systematic.

TSA rows are **training-only**. They never appear in val or test, and the
holdout rule is applied to them too, so a TSA row the rule selects is used by
neither side.

---

## 4. Testing

### 4.1 The six splits

Measured sizes on `plbd_merged.parquet` (and, in brackets, the ITC-only table):

| split | train | of which aux | val | test | what it tests |
|---|---|---|---|---|---|
| `random_pair` | 9,572 | 8,774 | 158 | 242 | interpolation; 20% of pairs held out |
| `cold_compound` | 9,211 | 8,413 | 156 | 244 | an unseen chemical series |
| `buffer_holdout` | 7,794 | 6,888 | 161 | 131 | buffers outside the two main ones — directly probes the linkage |
| `T_holdout` | 9,168 | 8,347 | 146 | 231 | train at 37 °C only, test everywhere else |
| `T_holdout_2temp` | 9,927 | 8,966 | 178 | 59 | train at 25 **and** 37 °C, test outside |
| `pH_holdout` | 8,874 | 8,007 | 153 | 178 | pH ≠ 7.0 |
| `enzyme_holdout` | 9,187 | 8,198 | 176 | 33 | an enzyme never measured — zero-shot |
| `enzyme_fewshot` | 9,231 | 8,231 | 178 | 20 | an enzyme with 10 compounds in train — few-shot |

ITC-only train/val/test: 814/144/240, 810/144/244, 905/162/131, 821/146/231,
968/171/59, 865/155/178. Test sets are identical in five of six condition
splits (242 vs 240 in `random_pair`), so the two tables are comparable.

**The two enzyme splits are the only ones that test components 3 and 4.** All
six condition splits keep every isoform in training, so they measure pooling
*across* enzymes and say nothing about reaching a new one. Both enzyme splits
are built on CA IX (`itc_data.FEWSHOT_ENZYME`) — the oncology target and the
data-poorest isoform that can still be scored at all, at 33 ITC rows over 26
compounds. `enzyme_holdout` removes every CA IX row including its 768 TSA rows,
so the random intercept is exactly zero and the split measures the pooled
fallback. `enzyme_fewshot` keeps 40% of its compounds in training, held out **by
compound**, so the intercept is fitted from those rows and scored on new
chemistry rather than on interpolation within a series.

Both test sets are small — 33 and 20 rows. They can detect a large effect and
not a subtle one, and the ridge instrument in `experiments/ca9_curve.py`, which
resamples the split 30 times, is the better tool below that size. CA IV (17
rows), CA VI (6), CA VA (4) and CA VB (2) cannot support a held-out test set at
all, which is why this is one named isoform and not a sweep.

**`T_holdout_2temp` is the fairer temperature test and the one to quote.** In
`T_holdout` every training row sits at 37 °C, so temperature has *zero
variance* in training and a direct model cannot learn a trend from it even in
principle — beating it there shows only that physics supplies what the data
omits. In `T_holdout_2temp` training spans 25 and 37 °C, so the baseline has
seen temperature move and could fit a trend. The physics wins only if
extrapolating beyond the training range beats interpolating a learned one.

Val is carved from **ITC training rows only**. Selecting a model on labels that
disagree with ITC by 0.589 pKd would mis-select.

Group selections are drawn from the ITC rows alone, so adding TSA cannot
reshuffle which compounds and pairs are held out.

`split_integrity()` asserts the right thing per split: pairs straddling train
and test must be **zero** for `random_pair`, `cold_compound` and both enzyme
splits, and must be **non-zero** for the three condition holdouts — the same
pair measured at two temperatures is exactly the signal those splits are built
on. Measured: 0, 0, 18, 76, 13, 38, 0, 0.

### 4.2 Metrics

Per label, per split, per seed: `n`, `rmse`, `mae`, `bias`, `r2`,
`skill_vs_train_mean`, `rmse_train_mean`, `pearson`, `spearman`.

`skill_vs_train_mean` is the one to read on a shifted test set. R² is computed
against the test set's own mean, which a model cannot know; skill is computed
against the best constant the model could have carried over from training.
On a condition holdout those differ a lot, and only the second is honest.

### 4.3 Reference floors

| reference | value | meaning |
|---|---|---|
| ITC replicate noise | **0.277 pKd** | the floor. Nothing can beat it. |
| TSA effective noise | 0.569 pKd | why aux rows are down-weighted |
| TSA−ITC offset | +0.301 pKd (sd 0.591) | a systematic, not noise |
| `rmse_train_mean` | printed per split | the do-nothing baseline |

### 4.4 The binding rule for structural rungs

Because structural coverage is missing not at random by isoform (§1 step 6),
**any rung that consumes a structural column must be scored separately on the
structure-bearing and structure-free subsets, and both numbers reported.**

A single pooled score is not interpretable: the 281 ITC rows on CA VII and CA I
have no structural support at all, so a structural term can lift the pooled
number purely by improving the isozymes that happen to have crystallography.
Pooling it with the 24% that cannot benefit hides exactly the failure the
held-out-family test exists to find.

And nothing is imputed to make the subsets match. An imputed structural feature
is a constant, and a constant on one isoform and a real value on another is a
free isoform indicator.

**This is implemented, not advisory.** `train_one` emits `test_struct` and
`test_nostruct` blocks alongside `test` whenever the loaded table carries
`has_structure`, each with its own `n_rows`, so a pooled-only comparison is
never the one on hand. It costs nothing, so it is always on.

The subsets are small, and two of them are too small to carry a claim:

| split | test rows | with a structure |
|---|---|---|
| `cold_compound` | 244 | 31 |
| `buffer_holdout` | 131 | 28 |
| `random_pair` | 242 | 27 |
| `T_holdout` | 231 | 18 |
| `T_holdout_2temp` | 59 | **6** |
| `pH_holdout` | 178 | **6** |

Six rows is not a measurement. Any structural result on `T_holdout_2temp` or
`pH_holdout` should be read as "no information", and the four usable subsets
top out at 31 rows — enough to detect a large effect, not a subtle one. This
is a property of the data (§1 step 6), not of the code, and it is the reason
the structural question needs more ternary complexes before it can be settled
rather than a better model.

---

## 5. What it scored

### 5.1 The ITC-only ladder

90 runs in `results/itc_ladder.json`, on the 1,198-row ITC-only table, mean
over seeds 0/1/2. Test pKd RMSE:

| rung | random_pair | cold_compound | buffer_holdout | T_holdout | T_holdout_2temp | pH_holdout |
|---|---|---|---|---|---|---|
| A_direct | 0.677 | 0.677 | 0.748 | 0.691 | **0.434** | 1.127 |
| B_direct_linkage | 0.654 | 0.710 | 0.705 | 0.730 | 0.511 | 1.151 |
| C_physics_fixed | 0.717 | 0.848 | 1.388 | 0.643 | 0.455 | **1.064** |
| D_physics_learned | 0.744 | **0.652** | **0.683** | 0.618 | 0.471 | 1.097 |
| E_physics_dCp | 0.734 | 0.622 | 0.663 | **0.606** | 0.483 | 1.093 |

Test ΔH RMSE (kJ/mol):

| rung | random_pair | cold_compound | buffer_holdout | T_holdout | T_holdout_2temp | pH_holdout |
|---|---|---|---|---|---|---|
| A_direct | 16.71 | 14.91 | 18.49 | 13.63 | 10.88 | 15.51 |
| B_direct_linkage | 14.53 | 14.72 | 17.09 | 13.51 | **7.23** | 14.38 |
| C_physics_fixed | 19.04 | 16.77 | 17.53 | 15.23 | 12.53 | 17.27 |
| D_physics_learned | 15.54 | 13.85 | 16.96 | 13.38 | 11.77 | 14.46 |
| E_physics_dCp | 15.77 | 14.38 | **16.13** | 11.84 | 9.59 | **14.21** |

Read honestly:

- **Every number is 2–4× the 0.277 replicate floor.** Nothing here is close to
  measurement-limited.
- The physics rungs (D, E) win on `cold_compound`, `buffer_holdout` and
  `T_holdout` — the three extrapolation splits — and E is best or near-best on
  ΔH almost everywhere. That is the expected signature.
- **They lose on `random_pair`** (0.744 / 0.734 vs A's 0.677). Within-
  distribution interpolation does not need the constraint and pays for it.
- **C is catastrophic on `buffer_holdout`** (1.388 vs 0.683 for D). Pinning the
  stoichiometries at unity is worse than not doing the physics at all, which is
  what the 0.51 cross-buffer measurement predicted.
- **A wins `T_holdout_2temp`** (0.434). On the *fairer* temperature test the
  baseline that has seen temperature move beats the physics. This is the result
  that should not be glossed: the van 't Hoff win in `T_holdout` is partly an
  artifact of training at a single temperature.
- `pH_holdout` is bad for everyone (1.06–1.15). The linkage helps least where
  it should help most.

None of these were run with the TSA rows (§6a), with the structural columns
(§6b), or with a per-subset structural score (§4.4).

### 5.2 The per-enzyme random effect, on and off

144 fits: 3 rungs × 8 splits × 3 seeds × 2 arms, on the merged 10,164-row
table, `results/ladder_enz_off.json` and `results/ladder_enz_on.json`. Both
arms are pinned to `GRID[0]` by `--no-tune`, so the only variable is the
effect; 4.0 core-hours, 62 minutes wall at 4 workers × 3 threads.

**These absolute numbers come from an untuned configuration** —
`cold_compound` reads 1.075 against §5.1's tuned 0.677 — so read the deltas,
not the levels. I first wrote that the levels were therefore *depressed*;
§5.5 falsifies that for the two enzyme splits, where tuning on validation loss
makes `enzyme_holdout` worse in every rung and GRID[0] is the better
configuration.

Seed-paired Δ pKd RMSE, negative means the random effect helped. `<<<` marks
a delta larger than twice its standard error across the three seeds:

| split | A_direct | B_direct_linkage | E_physics_dCp |
|---|---|---|---|
| `random_pair` | +0.085 | −0.049 | **+0.094** `<<<` |
| `cold_compound` | −0.127 | −0.025 | −0.057 |
| `buffer_holdout` | −0.119 | **−0.155** `<<<` | **−0.262** `<<<` |
| `T_holdout` | +0.014 | **−0.022** `<<<` | −0.000 |
| `T_holdout_2temp` | **+0.105** `<<<` | **+0.223** `<<<` | **+0.034** `<<<` |
| `pH_holdout` | −0.010 | **−0.138** `<<<` | **+0.034** `<<<` |
| `enzyme_holdout` | **+0.456** `<<<` | **+0.461** `<<<` | **−0.345** `<<<` |
| `enzyme_fewshot` | **+0.338** `<<<` | **+0.363** `<<<` | +0.042 |

And the enzyme splits in skill against the constant the model could actually
carry over, which is the only honest baseline on a held-out enzyme:

| split | rung | constant | off | on |
|---|---|---|---|---|
| `enzyme_holdout` | A_direct | 0.605 | −0.177 | **−2.436** |
| `enzyme_holdout` | B_direct_linkage | 0.605 | −0.452 | **−2.859** |
| `enzyme_holdout` | E_physics_dCp | 0.605 | −1.565 | **−0.069** |
| `enzyme_fewshot` | A_direct | 0.711 | +0.122 | −0.989 |
| `enzyme_fewshot` | B_direct_linkage | 0.711 | +0.269 | −0.864 |
| `enzyme_fewshot` | E_physics_dCp | 0.711 | −0.338 | −0.463 |

Read honestly:

- **The effect is not yet a win.** It helps decisively in two places and hurts
  decisively in five. There is no configuration here to recommend as a default,
  which is why `--enz-effect` is off by default.
- **WITHDRAWN (§5.4).** This bullet claimed that on `enzyme_holdout` rung E
  goes from worst rung to best, 0.969 → 0.624, skill −1.565 → −0.069. The
  result exists only on the training path §6(g) describes: with the warm-up
  in place the same cell scores 0.877–1.013. Do not cite it. The reasoning
  that followed is kept because the de-biasing mechanism it describes is
  still what the surviving `enzyme_fewshot` gain (§5.4) runs on.
  That mechanism: CA IX's own intercept is exactly 0 on this split by
  construction, so any gain has to come from the other 17 enzymes' offsets
  de-biasing the shared trunk — once per-enzyme level is carried by the table,
  the trunk learns compound chemistry instead of enzyme identity, and the
  "average enzyme" prediction a new isoform receives is better calibrated.
  That remains the best account of why the effect helps where it helps; what
  is withdrawn is the number, not the explanation.
- **The same move destroys the direct rungs there** (+0.456, +0.461). The
  offsets enter the intrinsic quantities, so in E they flow through the pH and
  temperature corrections before being scored, while in A and B they land on
  the observed value directly. Whatever the full mechanism, the sign of this
  component's effect depends on the rung, and no single switch serves both.
- **`enzyme_fewshot` got worse for all three rungs.** This is the split closest
  to the project's objective and the effect did not deliver there. With 10
  compounds of CA IX in training the offset is fitted from about 13 rows, and
  at `lam_enz=10` the shrinkage factor is 13/23 ≈ 0.57 — more than half of a
  very noisy estimate, applied to all 20 test rows.
- **The intercepts are too large.** `b_pkd` has sd 0.81–0.87 pKd and a maximum
  near 3.1 across every split, against targets whose own spread is around
  0.9–1.2. With 100–323 rows per well-measured enzyme, `lam_enz=10` leaves
  91–97% of the raw offset, which is a nearly free per-enzyme intercept.

**The diagnosis is one untuned scalar.** `lam_enz=10` was a constructor
default, never swept, and the table above shows the effect is extremely
sensitive to it. The ridge schedule, which does select penalties honestly,
switched the intercept off entirely below N=5 and then used a strong global
penalty — the opposite end of the range from what the model was given. Three
things follow, in order of expected value:

1. **Sweep `lam_enz`** over roughly 30–300. Cheapest, and the result above is
   uninterpretable without it. **Done — §5.3, and it revises this
   diagnosis: the penalty is not the root cause.**
2. **Make it N-dependent**, as `hier.select_schedule` already is for the ridge.
   The shrinkage factor n/(n+λ) scales with row count on its own, but the
   *optimal* λ does too, and one global value cannot serve a 323-row enzyme
   and a 29-row one at once. This is the fix `enzyme_fewshot` needs.
3. **Re-tune the configuration.** Every cell here is `GRID[0]`.

---

### 5.3 Sweeping `lam_enz` — what the penalty actually controls

90 fits: 5 penalties × 2 enzyme splits × 3 rungs × 3 seeds, parts in
`results/parts_lam/`, read back by `experiments/lam_sweep.py` into
`results/lam_sweep.log`; 0.95 core-hours, 17 minutes wall. Every cell is
`GRID[0]` again, so across §5.2 and this table the only variable is
`lam_enz` — the two §5.2 arms appear here as the `off` and `10` rows, and the
script reproduces their figures exactly, which is how it was checked.

Test pKd RMSE, mean over three seeds. The carried-over constant is 0.605 on
`enzyme_holdout` (29 pKd test rows) and 0.711 on `enzyme_fewshot` (16):

| `lam_enz` | holdout A | holdout B | holdout E | fewshot A | fewshot B | fewshot E |
|---|---|---|---|---|---|---|
| off | 0.656 | **0.728** | 0.969 | 0.664 | **0.607** | 0.814 |
| 3 | 1.353 | 1.384 | 1.014 | 0.989 | 0.901 | 0.869 |
| 10 | 1.111 | 1.189 | **0.624** | 1.003 | 0.970 | 0.857 |
| 30 | **0.577** | 0.928 | 0.891 | 1.011 | 0.990 | **0.732** |
| 100 | 0.926 | 1.000 | 1.026 | **0.653** | 0.608 | 0.774 |
| 300 | 0.959 | 0.847 | 1.015 | 0.663 | 0.653 | 0.844 |
| 1000 | 0.778 | 0.818 | 0.941 | 0.703 | 0.638 | 0.824 |

**The sweep does not rescue the component, and it revises §5.2's diagnosis.**
`lam_enz=10` was indeed sitting in the worst part of the range, but the right
penalty only buys the loss back. On `enzyme_fewshot` — the split closest to the
objective — every penalty from 100 up is a statistical tie with the effect
switched off (A −0.011 ± 0.051, B +0.001 ± 0.016, E −0.040 ± 0.074) and every
penalty from 30 down is decisively worse. There is no λ at which the per-enzyme
table adds anything to the few-shot regime.

**One new result is real.** Rung A on `enzyme_holdout` at λ=30 scores 0.577
against 0.656 off and a constant of 0.605 — skill **+0.089**, the only positive
skill against the carried-over constant on a *completely unmeasured* enzyme
anywhere in this project. All three seeds beat all three off-arm seeds
(0.621 / 0.530 / 0.579 against 0.624 / 0.708 / 0.637) and all three stopped at
a healthy epoch. But Δ = −0.079 ± 0.052 is 1.5 SE on 29 test rows, and that SE
is over seeds, not over datasets, so this is suggestive and not established.

**§5.2's headline needs qualifying.** Rung E's 0.624 at λ=10 survives the
sweep — three of three seeds, no training pathology — but it is *isolated in
λ*: both neighbours score 0.891 and 1.014, and the rest of E's column sits
near the off arm. A dip that reproduces across seeds but is not a smooth
function of the penalty is not a tuned optimum, and 0.624 should not be quoted
as what this component delivers. Held as unexplained.

**The real defect is that the offsets starve the trunk.** The closed-form
update re-solves the table to its exact optimum at every refresh while the
trunk only takes gradient steps, so at a weak penalty the offsets claim the
per-enzyme signal first and the trunk never learns it. Four things say so:

| `lam_enz` | median best epoch | cells stopping at ≤ 20 | val loss | test RMSE |
|---|---|---|---|---|
| off | 480 | 0 % | 0.841 | 0.740 |
| 3 | 170 | 44 % | 0.923 | 1.085 |
| 10 | 20 | 56 % | 0.954 | 0.959 |
| 30 | 285 | 33 % | 0.941 | 0.855 |
| 100 | 380 | 6 % | 0.886 | 0.831 |
| 300 | 475 | 0 % | 0.856 | 0.830 |
| 1000 | 535 | 0 % | 0.828 | 0.783 |

- Training **collapses to epoch 20** at weak penalties and recovers completely
  at strong ones: `refresh_every=10`, so epoch 20 is the second refresh.
- Those cells have **higher** validation loss (1.027) than the rest (0.859), so
  this is not the refresh gaming the early-stopping metric. Validation simply
  never improves past the first refresh, because every validation enzyme is
  already in the table and the trunk has nothing left to fit.
- **The validation set contains none of the held-out enzyme.** On
  `enzyme_holdout` its 176 rows cover 10 other enzymes and zero CA IX; on
  `enzyme_fewshot`, 3 rows of 178. So the stopping epoch is chosen on enzymes
  whose offsets explain them and then applied to an enzyme whose offset is
  exactly 0, or fitted from 43 rows.
- **The magnitude is not the whole story.** At λ=1000 the table is nearly
  empty — `b_pkd` sd 0.04 — and rung B on `enzyme_holdout` still loses
  decisively, +0.090 ± 0.031. An almost-zero table still costs the direct rungs
  something through the training path alone.

So the identifiability problem between the trunk (a fixed effect) and the table
(a random effect) is settled in the table's favour by construction, and
`lam_enz` only sets how badly. **The fix is structural, not a hyperparameter:**
hold the offsets at zero for a warm-up, enable the refresh only once the trunk
has converged, and choose the stopping epoch with the table in the state it
will be served in. Making λ N-dependent (§5.2, item 2) is still worth doing and
will not fix this on its own.

---

### 5.4 Fixing the coupling — warm-up and trunk-only selection

162 fits: 3 penalties × 2 enzyme splits × 3 rungs × 3 seeds × the three
unmeasured corners of the 2×2, parts in `results/parts_warm/`, read back by
`experiments/warm_report.py` into `results/warm_report.log`; 2.24 core-hours,
36 minutes wall. The fourth corner — no warm-up, table-fed selection — is the
§5.2/§5.3 arm, read from disk rather than re-run. `GRID[0]` throughout, so the
only variables are the two switches and `lam_enz`.

Test pKd RMSE, then the seed-paired delta against the off arm; `*` marks
|Δ| > 2 SE. Off arm: `enzyme_holdout` A 0.656 / B 0.728 / E 0.969 against a
constant of 0.605; `enzyme_fewshot` A 0.664 / B 0.607 / E 0.814 against 0.711.

`enzyme_holdout` (the test enzyme has **no** training rows, so its own offset
is exactly 0):

| arm | A λ10 | A λ30 | A λ100 | B λ10 | B λ30 | B λ100 | E λ10 | E λ30 | E λ100 |
|---|---|---|---|---|---|---|---|---|---|
| w0 table | 1.111 `*` | **0.577** | 0.926 `*` | 1.189 `*` | 0.928 | 1.000 `*` | 0.624 `*` | 0.891 | 1.026 |
| w0 zero | 0.897 `*` | 0.869 `*` | 0.892 `*` | 0.768 | 0.685 | 0.786 | 0.932 `*` | 0.875 | 0.955 |
| w300 table | 0.836 | **0.576** | 0.946 `*` | 1.176 `*` | 0.771 | 0.720 | 1.013 | 0.993 | 0.966 |
| w300 zero | 0.798 `*` | 0.673 | 0.782 `*` | 0.755 | 0.697 `*` | 0.743 | 0.877 | 0.913 | 0.944 |

`enzyme_fewshot` (10 compounds of CA IX in training, about 43 rows):

| arm | A λ10 | A λ30 | A λ100 | B λ10 | B λ30 | B λ100 | E λ10 | E λ30 | E λ100 |
|---|---|---|---|---|---|---|---|---|---|
| w0 table | 1.003 `*` | 1.011 `*` | 0.653 | 0.970 `*` | 0.990 `*` | 0.608 | 0.857 | 0.732 | 0.774 |
| w0 zero | 0.965 `*` | 0.639 | 0.714 | 0.773 | 0.664 `*` | 0.601 | 0.856 | **0.659** `*` | 0.812 |
| w300 table | 0.659 | 0.657 | 0.684 | 0.593 | **0.569** | 0.596 | 0.662 | **0.670** `*` | 0.748 |
| w300 zero | 0.651 | 0.652 | **0.624** | 0.657 | 0.622 | 0.607 | 0.678 | **0.667** `*` | 0.726 |

**The pathology is gone.** Median stopping epoch with the warm-up runs
300–1070 in every cell. The `w0 table` row still shows the 20s that §5.3
diagnosed (20/270/770, 20/830/30, 20/20/400, 20/20/720), and `w0 zero` still
stalls occasionally (10, 30), so the warm-up is the switch that reliably
removes it while the selector only usually does.

**And the mechanism was the one claimed.** At λ=30 the intercept sd falls from
0.599/0.762 (`w0 table`, holdout/fewshot) to 0.349/0.361 (`w300 zero`) — the
warm-up roughly halves the offsets at the *same* penalty, because the trunk
has already absorbed the per-enzyme level and there is less residual left to
claim. The offsets in §5.2 were large because the trunk was starved, not
because λ was too small. The two are not independent knobs.

**One configuration, fixed in advance** — λ=30, 300-epoch warm-up, trunk-only
selection — against the off arm, in skill against the carried-over constant:

| split | rung | constant | off | fixed | skill off | skill fixed |
|---|---|---|---|---|---|---|
| `enzyme_holdout` | A | 0.605 | 0.656 | 0.673 | −0.177 | −0.240 |
| `enzyme_holdout` | B | 0.605 | 0.728 | 0.697 | −0.452 | −0.330 |
| `enzyme_holdout` | E | 0.605 | 0.969 | 0.913 | −1.565 | −1.291 |
| `enzyme_fewshot` | A | 0.711 | 0.664 | 0.652 | +0.122 | **+0.158** |
| `enzyme_fewshot` | B | 0.711 | 0.607 | 0.622 | +0.269 | +0.233 |
| `enzyme_fewshot` | E | 0.711 | 0.814 | 0.667 | −0.338 | **+0.118** |

Read honestly:

- **The few-shot split now has a decisive gain, and it replicates.** Rung E on
  `enzyme_fewshot` at λ=30 scores 0.659, 0.670 and 0.667 in three
  *independent* arms — `w0 zero`, `w300 table`, `w300 zero` — each starred
  against the off arm's 0.814. Three configurations agreeing at one penalty is
  much stronger evidence than §5.2's isolated dip, and it moves E from 0.338
  below the constant to 0.118 above it. This is the first decisive win for
  components 3 and 4 on the split that represents the project's objective.
- **The catastrophes are gone.** Every decisive regression on `enzyme_fewshot`
  (+0.338, +0.363, +0.346, +0.383) disappears; the worst remaining cell on
  that split is +0.050, unstarred.
- **`enzyme_holdout` is still not solved.** In the fixed configuration all
  three rungs remain below the constant, and rung A is slightly *worse* than
  off (−0.240 against −0.177). The best number on that split is still rung A
  at λ=30 with table-fed selection, 0.576, skill +0.094 — and the warm-up arm
  reproduces it to within 0.001 (0.577 → 0.576), which is the strongest
  argument that it is real rather than a product of the broken path.
- **Six of six best-cells beat the off arm — and that is a selection effect.**
  With 12 arms per cell the minimum is biased downward, which is exactly the
  trap §6(f) records in the old `ca9_curve.py`. The fixed-configuration table
  above is the honest read; the grid is for diagnosis.
- Neither switch dominates. The warm-up fixes A and B on `enzyme_fewshot`; the
  selector fixes B on `enzyme_holdout` (+0.461 → +0.040 with no warm-up at
  all). They repair different cells, so both stay.

**§5.2's headline is withdrawn.** Rung E on `enzyme_holdout` at λ=10 scored
0.624 with no warm-up and table-fed selection, and 0.932 / 1.013 / 0.877 in
the other three arms. The three seeds in the published cell stopped at healthy
epochs (760/240/630), so it was not an early-stopping stall — but it exists
only on the training path where the table takes the signal from epoch 0, and
it does not survive repairing that path. It should not be cited. The
`skill −1.565 → −0.069` figure goes with it.

Because the unfixed path is now known to be pathological, `--warmup-enz` and
`--enz-select` **default to 300 and `zero`**. Reproducing §5.2 and §5.3 needs
`--warmup-enz 0 --enz-select table` spelled out.

---

### 5.5 Re-tuning — and why validation cannot tune this component

234 fits: three arms × 2 enzyme splits × 3 rungs, each arm tuning on
validation loss and then running seeds 0/1/2 at the winner. Parts in
`results/parts_tuned/`, read back by `experiments/tuned_report.py` into
`results/tuned_report.log`; 7.11 core-hours, 112 minutes wall.

| arm | effect | candidates |
|---|---|---|
| `offT` | off | 6 (GRID) |
| `on30T` | on, `lam_enz` pinned at 30 | 6 (GRID) |
| `onLT` | on, `lam_enz` searched | 18 (GRID × {10, 30, 100}) |

`on30T` is the budget-matched arm: `onLT` has three times the selection
budget, and a wider search can win by fitting validation noise, which is the
trap §6(f) records. So `offT` vs `on30T` is the comparison; `onLT` answers a
different question, below.

**Tuning makes the off arm worse on every `enzyme_holdout` rung.**

| split | rung | off untuned | off tuned | skill untuned | skill tuned |
|---|---|---|---|---|---|
| `enzyme_holdout` | A | **0.656** | 0.715 | −0.177 | −0.397 |
| `enzyme_holdout` | B | **0.728** | 0.775 | −0.452 | −0.646 |
| `enzyme_holdout` | E | **0.969** | 1.009 | −1.565 | −1.778 |
| `enzyme_fewshot` | A | 0.664 | **0.655** | +0.122 | +0.149 |
| `enzyme_fewshot` | B | 0.607 | **0.606** | +0.269 | +0.272 |
| `enzyme_fewshot` | E | **0.814** | 0.827 | −0.338 | −0.358 |

Four of six cells got worse. Every tuned off cell on `enzyme_holdout` picked
GRID[1] — `dropout=0.4, wd=1e-3` instead of GRID[0]'s `0.2, 1e-4` — so
validation asked for *more* regularisation and held-out-enzyme error rose.
The reason is the one §5.4 identified for the stopping epoch, now showing up
one level higher: the validation rows are all seen enzymes, so validation loss
measures the wrong regime, and selecting on it harder makes transfer worse.
**This corrects a caveat I attached to §5.2 and §5.4.** Those tables ran
`--no-tune`, and I wrote that their levels were therefore depressed, citing
`cold_compound` at 1.075 against §5.1's tuned 0.677. That generalisation is
wrong for the enzyme splits: here GRID[0] is the better configuration and the
untuned numbers were, if anything, flattered.

**Budget-matched, the effect now helps — the best it has looked.** `offT`
against `on30T`, seed-paired, `*` = |Δ| > 2 SE:

| split | rung | off tuned | on tuned λ30 | Δ | skill on |
|---|---|---|---|---|---|
| `enzyme_holdout` | A | 0.715 | 0.673 | −0.042 | −0.240 |
| `enzyme_holdout` | B | 0.775 | 0.690 | −0.085 `*` | −0.300 |
| `enzyme_holdout` | E | 1.009 | 0.913 | −0.096 | −1.291 |
| `enzyme_fewshot` | A | 0.655 | **0.624** | −0.031 | **+0.231** |
| `enzyme_fewshot` | B | 0.606 | 0.622 | +0.016 | +0.233 |
| `enzyme_fewshot` | E | 0.827 | **0.697** | −0.130 `*` | +0.034 |

Five of six favour the effect, two decisively, and the one against is not.
Against §5.2's two wins and five decisive losses, that is the whole arc of
components 3 and 4 in one line. The best number with the effect ON is rung A
on `enzyme_fewshot`, **0.624 ± 0.004, skill +0.231** — 10 compounds of CA IX in
training, no gradient step on the held-out ones. **I first wrote "the best
enzyme-split number in the project", which was wrong**: rung B with the effect
OFF, in the row above, is better at 0.606, skill +0.272. §5.6 keeps the two
questions apart — whether the effect helps rung by rung, and whether the best
model uses it.

**And validation cannot choose `lam_enz`.** What `onLT` picked, against what
§5.4's test grid preferred in the same arm shape:

| split | rung | validation chose | test liked | cost of the disagreement |
|---|---|---|---|---|
| `enzyme_holdout` | A | 100 | 30 | 0.782 vs 0.673 → **+0.109** |
| `enzyme_holdout` | B | 100 | 30 | 0.676 vs 0.697 → −0.021 |
| `enzyme_holdout` | E | 30 | 10 | 0.913 vs 0.877 → +0.036 |
| `enzyme_fewshot` | A | 10 | 100 | 0.689 vs 0.624 → +0.065 |
| `enzyme_fewshot` | B | 100 | 100 | agrees |
| `enzyme_fewshot` | E | 10 | 30 | 0.697 vs 0.667 → +0.030 |

One of six agrees. **`lam_enz` governs how much a new enzyme's zero offset
hurts, and it is being selected on rows that contain no new enzyme** — 0 of
176 on `enzyme_holdout`, 3 of 178 on `enzyme_fewshot`. There is no reason the
protocol should be able to find it, and it does not. The wider budget bought
nothing systematically either: `onLT` beat `on30T` in two cells, lost in two,
and tied in two.

The consolation is real, though. Getting `lam_enz` wrong now costs 0.03–0.11,
against the +0.46 catastrophes of §5.2. The warm-up did not make the penalty
findable; it made the model robust to not finding it, which for a method meant
to serve an unmeasured enzyme is the more useful property.

Read honestly:

- **On `enzyme_fewshot` the framework now works.** Two of three rungs beat the
  carried-over constant by a wide margin (+0.231, +0.233) and the third clears
  it (+0.034). That is the project's objective, met inside the trained model.
- **On `enzyme_holdout` it still does not.** No arm here beats the constant
  (0.605); the best is `onLT` rung B at 0.676, skill −0.251. The only
  positive-skill zero-shot number in the project remains §5.4's rung A at
  `lam_enz=30` with table-fed selection, 0.576, skill +0.094 — and that one was
  the minimum over twelve arms, so it carries a selection penalty I will not
  argue away. **With zero rows of an enzyme we cannot beat carrying over the
  global mean.**
- **Use GRID[0] on the enzyme splits.** Validation-based tuning is actively
  counterproductive on `enzyme_holdout` and neutral on `enzyme_fewshot`. This
  is a statement about the protocol, not about the configurations.
- The fix for all of it is the same, and it is a split change rather than a
  model change: **the validation set needs a held-out enzyme.** Carve one or
  two training enzymes out of the offset table and into validation, and both
  the stopping epoch and the hyperparameters would be selected in the regime
  the test rows actually occupy. Until that exists, every number on
  `enzyme_holdout` is chosen in the wrong regime, including the good one.

---

### 5.6 Carving a validation enzyme — gap (h), measured

306 fits: the three §5.5 arms on the two `_ve` splits (234, 6.94 core-hours,
127 minutes) plus an untuned reference of GRID[0] off and GRID[0] on at
`lam_enz` ∈ {10, 30, 100} (72, 29 minutes). Parts in `results/parts_tuned/`
and `results/parts_ve_ref/`, read by `experiments/ve_report.py` into
`results/ve_report.log`. The reference exists because the λ sweep of §5.3
never ran on these splits, so without it neither "does tuning still hurt" nor
"did validation pick the right λ" is computable here.

**First, what the carve costs.** GRID[0] on both sides, effect off, so no
hyperparameter selection is involved:

| split | A | B | E |
|---|---|---|---|
| uncarved | 0.656 | 0.728 | 0.969 |
| carved | 0.864 | 0.674 | 0.986 |
| Δ | **+0.208** | −0.054 | +0.016 |

and on the few-shot pair +0.246 / +0.075 / +0.156. Removing CA VII's 150 ITC
and 779 TSA rows costs a great deal, most of all on rung A. **The carved
splits are simply harder**, so no number may be compared across the two
families without this table in hand.

**Does tuning still hurt?** GRID[0] → tuned, within each family, `<<` = tuning
made it worse by more than 2 SE:

| family | arm | A | B | E |
|---|---|---|---|---|
| `enzyme_holdout` | off | +0.059 | +0.047 `<<` | +0.039 |
| `enzyme_holdout_ve` | off | +0.030 | +0.101 `<<` | +0.022 |
| `enzyme_fewshot` | off | −0.010 | −0.001 | +0.013 |
| `enzyme_fewshot_ve` | off | **−0.102** | **−0.078** | **−0.063** |

**Half fixed.** On the few-shot family the carve turns tuning from neutral
into a clear gain in all three rungs — selection now finds configurations that
transfer. On the holdout family **tuning still degrades every rung**, carved or
not. So putting a zero-offset enzyme in validation was not sufficient there.
The likeliest reason is that it swaps one enzyme's idiosyncrasy for another's:
CA VII has 150 rows over 106 compounds against CA IX's 33 over 26, and only
150 of 304 validation rows are in the zero-offset regime at all, so the
averaged validation loss is still half-measuring the wrong thing.

**Does validation pick the test-preferred `lam_enz`?** Searching all 18
candidates, as the `onLT` arm does:

| | agreed | cost of the worst disagreement |
|---|---|---|
| uncarved | 1 of 6 | +0.110 (`enzyme_holdout` A) |
| carved | 2 of 6 | +0.160 (`enzyme_holdout_ve` A) |

One cell better, and the worst miss got worse. This was read as *the carve did
not make the penalty findable* — **and that reading was wrong.** It compares an
18-candidate (configuration, `lam_enz`) choice against a GRID[0]-only test
table, so the two sides are not at the same configuration and the cost column
silently mixes several. The comparison that isolates the selection of
`lam_enz` holds both sides at GRID[0], and the reference runs already recorded
every number it needs — their own `val_loss` at each penalty (§5.7,
`experiments/loeo_report.py`):

| | agreed | mean cost of a miss | worst |
|---|---|---|---|
| uncarved | 2 of 6 | +0.036 | +0.110 (`enzyme_holdout` A) |
| carved | **4 of 6** | **+0.015** | **+0.079** (`enzyme_fewshot_ve` B) |

**The carve did make the penalty findable.** Agreement doubles, the average
miss costs a third as much, and the worst miss falls from +0.160 to +0.079. On
the carved holdout family validation now agrees at both A (λ=10) and B (λ=30)
and misses E by +0.014, which is noise.

What validation cannot do is choose the configuration and the penalty *at the
same time*. The 18-candidate search finds a (configuration, `lam_enz`) pair
whose validation loss is low and whose `lam_enz` is wrong for GRID[0]; §5.5
measured the other half of the same defect when tuning the configuration made
every `enzyme_holdout` rung worse. The practical consequence is a protocol,
not a code change: **on the enzyme splits, fix the configuration at GRID[0]
and let validation choose `lam_enz` alone, on the carved splits.** That is
what `--no-tune --enz-effect --tune-lam-enz …` would have to become, and it
costs 3 fits per cell instead of 18.

Six cells with three candidates each is thin evidence, though: chance alone
gives 2 of 6, so 4 of 6 is suggestive and not more. §5.7 re-asks the same
question over 30 cells per regime and **sharpens this result rather than
confirming it as stated.** Without a carved validation enzyme validation loss
is exactly at chance (10 of 30, p = 0.57); with one it is far above chance on
the few-shot family (10 of 15, p = 0.0085) and at chance on the holdout family
(4 of 15, p = 0.79). So the carve makes `lam_enz` findable where the target's
intercept is *fitted* and not where it is zero — which means the two holdout
agreements in the table above are luck and the four carved agreements are
carried by the few-shot family. The recommendation survives; the reason for it
is narrower than "the carve works".

**But one cell is a milestone.** On `enzyme_holdout_ve`, rung B at
`lam_enz=30` with GRID[0] scores **0.599 against a constant of 0.600 — skill
+0.002**. For the first time a configuration matches what the model could
carry over, on an enzyme with *zero* training rows. And the penalty is honest
here: validation independently chose λ=30 for this cell, one of the two
agreements above, so the number does not rest on reading a test table. Skill
+0.002 is break-even rather than a win, and 29 test rows at three seeds is
thin — but the project has not been able to say this before at all.

**And a correction to §5.5.** I wrote there that the best enzyme-split number
in the project was rung A on `enzyme_fewshot`, 0.624, skill +0.231. That is
wrong, and the better number was in the same table: rung B with the effect
**off**, tuned, at 0.606, skill +0.272. I had compared the best
effect-on cell against the off arm rung by rung and then described it as the
best overall, which it is not. The carved split says the same thing more
sharply — `enzyme_fewshot_ve` best three are off-tuned B at **0.605, skill
+0.286**, then the two effect-on rung A cells at 0.621, +0.250.

So the two questions have to be kept apart, and §5.5 conflated them:

- *Does the random effect help?* Rung by rung, budget-matched, yes — 5 of 6
  cells on the carved splits, by −0.083 to −0.241, larger margins than §5.5's.
- *Is the best model one that uses it?* On the few-shot splits, **no**. Rung B,
  direct plus linkage, with no per-enzyme intercept at all, is the best
  few-shot model in the project at 0.605–0.606. Rung B is also the rung where
  the effect most often hurts, and it happens to be the strongest rung.

Read honestly:

- **The few-shot objective is met, and not by components 3 and 4.** 0.605 at a
  constant of 0.717 is skill +0.286, from the direct-plus-linkage rung with
  honest tuning. The per-enzyme intercept adds nothing on top of it.
- **Zero-shot is now break-even at best**, 0.599 against 0.600, and that one
  does use the random effect at λ=30.
- **Gap (h) is half closed.** Carving a validation enzyme fixed hyperparameter
  selection on the few-shot family and did not fix it on the holdout family.
  It did make `lam_enz` findable, which this section first denied — see the
  correction above and §5.7. The remaining fix is not another split variant
  but a different protocol: leave-one-enzyme-out over several donors, so
  selection averages across enzymes instead of betting on one. That is what
  `hier.select_schedule` already does for the ridge route, and §5.3's curve is
  the evidence it works. §5.7 runs it.

---

### 5.7 Leave-one-enzyme-out — selection measured 30 cells at a time

Everything in §5.2 to §5.6 rests on one held-out enzyme. CA IX has 29 labelled
ITC rows in the zero-shot test and 20 in the few-shot one, so every claim about
reaching a new enzyme has been a claim about reaching *that* enzyme, and every
claim about whether validation can pick `lam_enz` has been six coin flips with
a three-sided coin. This section replaces both with a measurement over five
enzymes and 180 fits.

A **donor cell** holds out the real target CA IX *and* a donor carbonic
anhydrase, trains, and scores the donor alone. The target leaves training too,
so the model being judged has never seen CA IX, exactly as in the cell whose
penalty is being chosen; scoring is on the donor's rows, so no target label is
ever read. The donor is held out the same WAY the target is — entirely in the
holdout family, keeping the same compound-grouped 40% in the few-shot family —
because a penalty chosen against an intercept of exactly zero is not the
penalty a fitted intercept wants.

The five donors are the carbonic anhydrases with enough ITC rows to stand in
for the target: CA II 323, CA XIII 226, CA XII 174, CA VII 150, CA I 124. HSP
90 (`prot49`, 97 rows over 7 compounds) is excluded because §5.3 found pooling
family-conditional, so an HSP 90 donor would answer a different question.
`experiments/loeo_select.py` builds the cells, `experiments/loeo_report.py`
reads them, and `tests/test_loeo.py` pins the construction in 61 tests.

Two arms differ in one thing. In the **plain** arm, validation is carved from
the remaining rows and so holds no unseen enzyme — the regime of
`enzyme_holdout` and `enzyme_fewshot`. In the **carved** arm a third enzyme is
carved out of training and into validation, rotating through the donor list so
the result does not rest on one isoform — the regime of the `_ve` splits. Ten
cells and nine fits each per arm: 3 penalties by 3 rungs, GRID[0], seed 0.

**The criterion is RMSE over the donor's own constant baseline.** The donors'
baselines run 0.75–0.87 pKd and their label spreads 0.69–1.09, so averaging
raw RMSE would hand every choice to the widest donor. Below 1.0 beats the
constant the model could have carried over; above 1.0 loses to it.

**Few-shot beats the constant on every enzyme; zero-shot does not.**

| family | rung | plain λ=10 / 30 / 100 | carved λ=10 / 30 / 100 |
|---|---|---|---|
| holdout | A | 1.013 / 1.038 / 1.059 | **0.882** / 0.889 / 1.042 |
| holdout | B | 1.181 / 1.294 / 1.236 | 1.193 / 1.159 / 1.214 |
| holdout | E | 1.131 / 1.068 / 1.032 | 1.047 / 1.031 / 1.076 |
| few-shot | A | 0.909 / 0.903 / 0.878 | 0.864 / 0.835 / **0.832** |
| few-shot | B | 0.926 / 0.889 / 0.957 | 0.921 / 0.899 / 0.935 |
| few-shot | E | 0.940 / 0.916 / 0.919 | 0.921 / 0.864 / 0.875 |

Every few-shot number is below 1.0 and every zero-shot number is above it
except carved rung A. **Averaged over five enzymes with 77–323 test rows each,
a handful of labelled rows is what makes the difference between beating the
constant by 13–17% and losing to it by 3–21%.** That is the project's
objective stated as a measurement rather than as one enzyme's result, and it
is the clearest evidence yet that components 3 and 4 do the work: it is not
the physics layer or the shared trunk that crosses the line, it is having a
few rows of the target enzyme to fit an intercept from.

**Carving a validation enzyme improves the score itself, not only the
selection.** The carved cells train on *fewer* rows — three enzymes out rather
than two — and still score better on the same test rows, decisively on
zero-shot rung A (1.013 → 0.882) and few-shot rung E (0.916 → 0.864). The only
thing that changed is where the stopping epoch was chosen. §5.4's
`enz_select="zero"` scores validation with the offsets switched off, but in the
plain arm those rows are still all enzymes the trunk has seen; in the carved
arm they are dominated by one it has not. Choosing the epoch in the right
regime is worth more than the rows it costs.

**Can validation loss choose `lam_enz`? Thirty cells per regime, where chance
scores 10.**

| regime | agreed | one-sided binomial p | mean cost of a miss | worst |
|---|---|---|---|---|
| no validation enzyme | 10 of 30 | 0.57 | +0.062 | +0.431 |
| carved validation enzyme | 14 of 30 | 0.0898 | +0.043 | +0.240 |
| carved, few-shot family only | **10 of 15** | **0.0085** | | |
| carved, zero-shot family only | 4 of 15 | 0.79 | | |

**Without a carved validation enzyme, validation loss carries no information
about `lam_enz` at all** — 10 of 30 is the expected value under chance, and
the two families score 5 of 15 each. With one, it carries information in the
few-shot family and none in the zero-shot family. This is the properly powered
version of §5.5's and §5.6's six-cell counts, and it localises the effect they
could not: the carve repairs `lam_enz` selection where the target's intercept
is *fitted*, and not where it is zero.

The mechanism follows from what `b_t = Σ r_i / (n_t + λ)` does. In the few-shot
regime the validation enzyme keeps 40% of its compounds in training, so its
intercept is fitted from a handful of rows and λ acts on the validation rows
directly — the quantity being selected is the quantity being exercised. In the
zero-shot regime the validation enzyme's intercept is exactly 0, as the test
enzyme's is, so λ reaches the validation rows only indirectly, through how much
per-enzyme signal the *other* enzymes' offsets absorbed during training. There
is little for a selection rule to grip.

**And LOEO is the best selector in the project — but only when its donor cells
are built the way the real cell is.** Each protocol picks a penalty per cell;
the test rows say who was right. All three read GRID[0], so this compares
selection rules and nothing else.

| real cells | validation | LOEO plain | LOEO carved |
|---|---|---|---|
| uncarved, agreed | 2 of 6 | 2 of 6 | 3 of 6 |
| uncarved, mean cost / worst | +0.036 / +0.110 | +0.044 / +0.125 | +0.029 / +0.125 |
| carved, agreed | 4 of 6 | 3 of 6 | **5 of 6** (p = 0.0178) |
| carved, mean cost / worst | +0.015 / +0.079 | +0.035 / +0.108 | **+0.009 / +0.051** |

LOEO built on plain donor cells is no better than validation, and on the
carved splits it is worse. LOEO built on carved donor cells misses once, on
`enzyme_fewshot_ve` rung B, at a cost of +0.051. **The lesson is about
protocol construction, not about leave-one-enzyme-out:** a donor cell that
selects its own stopping epoch in the wrong regime inherits that error, and
averaging five such cells averages five contaminated numbers. Replicate the
real cell in every respect and the protocol works.

The sharpest case is the §5.6 milestone. On `enzyme_holdout_ve` rung B, plain
LOEO picks λ=10 and ships 0.647, skill **−0.170** — it throws the result away.
Carved LOEO picks λ=30 and ships 0.599, skill **+0.002**, agreeing with both
validation and the test rows. The same protocol, differing only in how its
inner cells were built, is the difference between keeping and losing the only
break-even zero-shot number the project has.

**A control worth stating plainly.** The plain CA VII donor cell trains on
8,280 rows — the identical training rows `enzyme_holdout_ve` uses, since both
remove CA IX and CA VII entirely and carve validation from the same eligible
set with the same seed. It then scores CA VII's 150 rows instead of CA IX's
29. At rung B, λ=10, it reaches **0.617 against a constant of 0.769, skill
+0.356** — far better than anything CA IX shows. Zero-shot transfer is
therefore not uniformly absent; it is present on CA VII and absent on CA IX,
from the same training data. The two cells are not the same fitted model: the
donor cell selects its epoch on 154 validation rows which are a strict subset
of `enzyme_holdout_ve`'s 304, the 150 missing ones being CA VII's own ITC rows.
That is the whole difference between them, and it is the difference §5.7
measures everywhere else.

**What to use, and it is wired in.** `src/train_itc.py` takes
`--select-lam-loeo`, which runs this protocol instead of choosing `lam_enz` on
validation loss. The protocol itself lives in `src/loeo.py`, which
`experiments/loeo_select.py` also imports, so the cells the trainer selects on
are bit-for-bit the cells §5.7 measured — verified against all 180 recorded
fits.

```powershell
$env:OMP_NUM_THREADS=3; $env:MKL_NUM_THREADS=3; $env:OPENBLAS_NUM_THREADS=3; .\.venv\Scripts\python.exe -E -P src/train_itc.py --data data/processed/plbd_merged.parquet --splits enzyme_holdout_ve enzyme_fewshot_ve --rungs A_direct B_direct_linkage E_physics_dCp --seeds 0 1 2 --epochs 1500 --no-tune --enz-effect --select-lam-loeo 10 30 100 --out results/enzyme_loeo.json
```

The three thread settings are not a performance choice and are not optional: §5.8 measures a single fit moving from 0.482 to 0.913 between three threads and four, and every table this run is read against was made at three.

That is the recommended invocation and it encodes every finding above:
`--no-tune` fixes the configuration at GRID[0], because §5.5 measured that
tuning it makes every zero-shot rung worse; the `_ve` splits put selection in
the right regime; and `--select-lam-loeo` chooses the penalty by donors rather
than by a validation loss that is at chance for it. The selection is cached on
(regime, rung), so a regime's two carvings share one selection and one bill:
5 donors times 3 candidates is 15 fits per regime and rung, and the run above
covers two regimes and three rungs, so **90 selection fits on top of its 18
final ones.** Selection is the expensive part by five to one, which is the
honest price of the 5-of-6 figure; `--loeo-donors` is there for when it is
too much.

`--tune-lam-enz` and `--select-lam-loeo` both choose `lam_enz`, so passing
both is refused rather than silently resolved. On a split that holds out no
enzyme there is nothing to average, so `--lam-enz` is kept and a line says so.
`--loeo-donors` shortens the roster (cheaper, noisier), `--loeo-plain`
reproduces the plain arm, and the chosen penalty, the candidates, the donors
and the whole per-donor table land in the output JSON under
`lam_enz_loeo_selection` — so a penalty can be audited without rerunning the
fits that chose it. Where validation loss is still the only affordable option,
it is sound for the few-shot family and no better than guessing for the
zero-shot one.

**Caveats, in order of how much they should bother a reader.**

1. **Every fit here is one seed, and §5.8 measures what that costs.** The
   same selection fit scored 0.482 at three BLAS threads and 0.913 at four,
   because a flat validation curve hands the stopping epoch to a different
   local minimum. Running the recommended configuration at four threads
   flipped 4 of these 6 penalties. All the numbers in this section were
   produced at three threads and are internally consistent, and the
   comparison against validation loss is on the same footing — but 5 of 6 is
   evidence of direction, not a stable count.
2. The answer key in the 30-cell audit is one seed per cell, so its
   "donor-preferred" penalty is itself noisy. That depresses every protocol's
   measured agreement equally, which makes 14 of 30 a floor rather than an
   estimate.
3. Six real cells remain six cells. LOEO-carved's 5 of 6 is significant only
   because chance is 2 of 6 (p = 0.0178); it is not a precise number.
4. The donors are all carbonic anhydrases, so none of this says anything about
   reaching a new *family*. §5.3 found pooling family-conditional and the
   HSP 90 held-out-family test is still unrun.
5. λ was selected over {10, 30, 100} at a fixed GRID[0]. Selecting the
   configuration by LOEO as well would cost 540 fits per arm and is not done.
6. Both arms used seed 0 for selection, matching what `tune()` does, while the
   test scores are 3-seed means.

---

### 5.8 A numerics warning that applies to every number above

Running §5.7's recommended configuration turned up something worth more than
the run itself. The same donor cell, the same seed, the same code, differing
only in how many BLAS threads the process was given:

| threads | test RMSE | over the constant | stopping epoch |
|---|---|---|---|
| 3 | 0.482 | 0.6497 | 450 |
| 4 | 0.913 | 1.2307 | 680 |

`experiments/runners/thread_probe.sh` runs exactly those two fits and writes
`results/thread_probe.log`, which also prints the value §5.7 recorded for the
same cell — 0.482 at epoch 450, matched to three decimals.

**A pure float-reduction reordering moves this fit's test RMSE by 90% and
turns a decisive win over the constant into a decisive loss.** Three threads
reproduces the recorded §5.7 value to three decimals; four does not come
close. Nothing about the seeding changed — `train_one` calls
`torch.manual_seed(seed)` on entry, so the initialisation and the dropout
masks are identical.

That is one cell, so the run was done twice in full — 90 paired selection
fits, identical in seed, code, cells and candidates, differing only in thread
count. `experiments/thread_sensitivity.py` reads both:

| absolute difference, 3 threads against 4, in units of the donor's constant baseline | |
|---|---|
| median | 0.0473 (5.5% relative) |
| mean | 0.0808 |
| max | 0.5811 (47.2% relative) |
| fits differing by more than 0.01 | 79 of 90 (88%) |
| fits differing by more than 0.05 | 44 of 90 (49%) |
| fits differing by more than 0.10 | 23 of 90 (26%) |

**A quarter of all fits move by more than a tenth of their own baseline, and
4 of the 6 chosen penalties flip.** This is not a tail event in one unlucky
cell; it is the typical size of the effect.

The mechanism is the stopping rule, not the arithmetic. Training is full-batch
Adam over ~860 ITC rows plus auxiliary rows for up to 1500 epochs, and the
epoch is chosen from a validation curve sampled every 10 epochs with a
patience of 250. Reordered reductions perturb the loss in the last digits, a
different local minimum of that noisy curve wins, and epoch 450 and epoch 680
are genuinely different models. On a test set of 124–323 rows they score
differently by a lot. The amplifier is the curve's flatness, not the
floating-point error.

**Thread count is therefore part of the experiment, and every table in
`results/` was produced at three threads per worker.** The runners now pin it
explicitly with that reason written next to it, and
`src/merge_ladders.py` records it in `threads_note`. An earlier version of
that field called the effect "the last digit or two"; that was wrong, and it
is the kind of wrong that invites someone to reproduce a number at a
different thread count and conclude the code is broken.

What this does and does not undermine:

- **Comparisons inside this document stand.** Every arm of §5.2 to §5.7 ran
  at three threads, so they are comparable to each other, which is what the
  ladder design is for. The headline numbers are also 3-seed means, which
  averages some of this away.
- **The implementation is faithful, and reproducibility at a pinned thread
  count is exact.** Re-running `--select-lam-loeo` at three threads
  reproduced all six of §5.7's penalties, its ratio tables to four decimals,
  and its shipped test numbers — 0.685, 0.599, 0.818, 0.590, 0.706, 0.693,
  with the same single miss on `enzyme_fewshot_ve` rung B at +0.051 and the
  same mean cost of +0.009. The trainer and the experiment script agree
  because they call the same `src/loeo.py`.
- **Single-seed decisions still do not stand up well.** §5.7's selection fits
  are one seed each, so the 5-of-6 agreement is a measurement of the protocol
  *in one numeric environment*. The protocol still beats validation loss on
  the same footing, which is the comparison that was being made, but a reader
  should take 5 of 6 as evidence of direction and not of precision.
- **The fix is seeds, and it is not done.** Averaging each selection fit over
  three seeds would cost 270 fits per regime-and-rung sweep instead of 90 and
  would make the choice far less sensitive. §5.7's caveat 1 already said the
  one-seed answer key depressed every protocol's measured agreement; this
  says the one-seed *selector* is noisy too.

---

## 6. Implemented vs specified

| component | status |
|---|---|
| PLBD ingest, linkage join, answer key | implemented, verified |
| Structure ingest, download, verification | implemented, verified (204/204 resolution) |
| Three structural physics terms + confound check | implemented, verified |
| Consistency gate | implemented, passing |
| Five-rung ladder, embedded Gibbs/van 't Hoff/Kirchhoff | implemented, 90 runs |
| Six condition splits, integrity assertions, training-fold stats | implemented |
| Aux-row offset + inverse-variance weight | implemented, now reachable via `--data` (a) |
| Structural columns as model features | implemented via `--struct` (b) |
| Per-subset structural scoring (§4.4) | implemented, always on |
| Hierarchical partial pooling, per-enzyme random effect | implemented via `--enz-effect`, helps 5 of 6 cells tuned (§5.5); `lam_enz` chosen by `--select-lam-loeo`, right in 5 of 6 cells against validation's 4 of 6 (§5.7) (g fixed) (h) |
| Few-shot adaptation without fine-tuning | implemented, closed form; beats each enzyme's own constant on **all five** held-out enzymes, ratios 0.832–0.957, where zero-shot does not (§5.7) |
| Enzyme-holdout and enzyme-few-shot splits | implemented, but neither carves a validation enzyme (h) |
| Stage-0 ligand encoder (L0) | **not built** (c) |
| Soft-residual rung, for comparison | **not built** (d) |
| PB solver for ΔG_elec | **not built** |
| ε_protein as an inverse problem | **not built** |

### Known gaps, with the fix

**(a) The aux design was implemented and never ran — now fixed.**
`train_itc.py` called `itc_data.load(verbose=True)` with no path and there was
no `--data` flag, so it always loaded `plbd_itc.parquet` — 1,198 rows, **0 aux
rows**. `make_splits` goes to real trouble to protect the auxiliary design
(training rows only, holdout rule applied to TSA too, val carved from ITC
alone) and none of it was exercised. `--data` now exists and its help text
names the trap. `data/processed/plbd_merged.parquet` brings 8,966 additional
affinity rows.

**(b) The structural columns were not wired in — now fixed.**
`plbd_merged_struct.parquet` loaded through `itc_data.load()` *identically* to
`plbd_merged.parquet`; the structural columns were ignored because nothing in
`load()` looked for them. `itc_data._struct_block` now builds the 16-column
block of §2.5 and `--struct` appends it to `pair_x`, with one mask per term and
no imputation. §4.4 scoring is emitted unconditionally.

What remains open on both is **the result, not the plumbing**: whether the
extra rows and the structural block actually help. §5.2 reports that.

**(c) No stage-0 ligand encoder.** The ladder uses a 512-bit Morgan
fingerprint of radius 2 and nothing else — no learned ligand representation, no
pretraining. One of the 728 distinct SMILES fingerprints to all zeros, and 8
compound ids share it, so those rows are represented by their protein alone.

**(d) No soft-residual rung.** The argument in §2.4 against a PINN is an
argument from identities and from the PB error budget, not from a head-to-head.
A soft-residual rung D′ would make it an empirical claim.

**(e) Feature dimension depends on the input file** (467 vs 527). This is not a
bug but it is a trap: a checkpoint is not portable between the two tables, and
any cached feature matrix must record which table produced it.

**(f) Components 3 and 4 were absent from the model, and wrong in the two
scripts that stood in for them — now fixed.** Three separate defects:

*The model had no enzyme term at all.* Rung E's complete parameter list was
`n_H, n_Zn, m_c, m_z`, the trunk, `head`, `head_dCp`, with `aux_offset` the only
buffer. No embedding, no isozyme term, no group-level parameter. Hierarchical
pooling and few-shot adaptation existed only as two standalone ridge scripts
that no result in `results/ITC_PHYSICS_RESULTS.md` referenced. They are now in
`ITCModel` — see §2.6.

*The ridge estimator had no random intercept.* Both scripts built
`K = G/λ_g + (G∘S)/λ_d`, a random *slope*, on a feature matrix with every
constant column dropped — so no per-enzyme offset was expressible. The
intercept is the only part of an enzyme effect a handful of rows can estimate.
`local_vs_global.py`'s module docstring claimed "a per-target intercept"
regardless. The estimator now lives once in `src/hier.py` with both terms, and
`tests/test_hier.py` makes the distinction executable.

*The warm regime leaked, and the penalties were fixed.* `ca9_curve.py` set
`ok_tsa` to the target's TSA rows unfiltered, so warm `hier+tsa` trained on
thermal-shift measurements of the very pairs it was scored on, contradicting its
own definition of "warm". And a single penalty triple served the whole curve,
which at N=2 is badly under-regularised — the reason the old curve showed two
rows being worse than none. Penalties are now selected per N on donor enzymes
with the target excluded (`hier.select_schedule`), which is what component 4
should have been all along.

Any number quoted from these scripts before this change should be discarded.

**(g) FIXED in §5.4 — the offset refresh starved the trunk, and the stopping
epoch was chosen on the wrong enzymes.** `train_one` re-solves the closed-form offset table
every 10 epochs while the trunk only takes gradient steps, so the table
reaches its optimum immediately and the trunk never gets the per-enzyme
signal. §5.3 measures the consequence: the median best epoch collapses from
480 with the effect off to 20 at `lam_enz=10`, and recovers to 535 at
`lam_enz=1000`; 56% of the `lam_enz=10` cells stop at the second refresh.
Compounding it, the validation set of both enzyme splits holds essentially
none of the held-out enzyme — 0 of 176 rows on `enzyme_holdout`, 3 of 178 on
`enzyme_fewshot` — so the stopping epoch is selected on enzymes whose offsets
already explain them and then applied to one whose offset is exactly 0. The
fix is a warm-up with the table pinned at zero, the refresh enabled only
after the trunk converges, and the stopping epoch chosen with the table in
the state it will be served in. All three are implemented as `--warmup-enz`
and `--enz-select`, which now default to 300 and `zero`; §5.4 measures them
over 162 fits. The stall is gone, the intercepts shrink to about half their
former size at the same penalty, and rung E on `enzyme_fewshot` gains a
decisive 0.814 → 0.659–0.670 that replicates across three arms. What is NOT
fixed: `enzyme_holdout` still has no configuration that beats a carried-over
constant except rung A at `lam_enz=30` (0.576, skill +0.094), so
`--enz-effect` stays off by default.

**(i) OPEN (§5.8) — a single fit's test score is not stable to BLAS thread count.**
Same cell, same seed, same code: test RMSE 0.482 at three threads and 0.913
at four, with the stopping epoch moving from 450 to 680. The cause is a flat,
noisy validation curve sampled every 10 epochs, not the arithmetic. Every
table in `results/` is therefore a three-thread table and the runners pin it.
The fix is to average each selection fit over seeds, at three times the cost,
and to make the stopping rule less sensitive — smoothing the validation curve,
or averaging the last few checkpoints rather than picking one epoch. Neither
is done. Until then, treat any single-seed decision in §5.5 to §5.7 as
evidence of direction rather than a stable number.

**(h) FIXED for `lam_enz` in the few-shot regime, OPEN for the configuration and for zero-shot (§5.6, §5.7) — the validation set of the enzyme splits contains no held-out enzyme.**
0 of 176 rows on `enzyme_holdout`, 3 of 178 on `enzyme_fewshot`. Everything
chosen by validation loss on these splits — the stopping epoch, the
hyperparameters, and `lam_enz` — is therefore chosen in a regime the test
rows never occupy, and §5.5 measures the damage twice over: tuning the
effect-off arm makes every `enzyme_holdout` rung worse, and validation picks
the test-preferred `lam_enz` in 1 of 6 cells when it searches configuration
and penalty together (2 of 6 at a fixed GRID[0]). §5.4's `enz_select="zero"`
patches the symptom for the stopping epoch by scoring validation with the
offsets switched off; it cannot patch hyperparameter selection, because
there the quantity being chosen is how the model behaves on an enzyme that
is not in the validation set at all. The fix is in the split, not the
model: hold one or two training enzymes out of the offset table and into
validation, so selection happens where the test rows live. That is implemented
as the `enzyme_holdout_ve` and `enzyme_fewshot_ve` splits and measured in §5.6
over 306 fits, and **it worked for `lam_enz` and not for the configuration.**
Tuning went from neutral to a clear gain on the few-shot family but still
degrades every rung of the holdout family. For `lam_enz` alone, at a fixed
GRID[0], validation's agreement with the test rows goes from 2 of 6 cells
uncarved to 4 of 6 carved, with the worst miss falling from +0.110 to +0.079
— so the regime mismatch was real and carving an enzyme in does repair it,
but only for the one scalar whose meaning is *how much an unseen enzyme's
zero offset hurts*. The configuration search stays broken, and when the two
are searched jointly it drags `lam_enz` down with it: 1 of 6 and 2 of 6. The
standing recommendation is therefore to fix the configuration at GRID[0] on
these splits and choose `lam_enz` on the carved variants — by carved
leave-one-enzyme-out where 90 fits are affordable, since §5.7 measures that at
5 of 6 cells against validation's 4 of 6, and by validation loss otherwise,
which §5.7 shows is sound for the few-shot family and no better than chance
for the zero-shot one.

---

## 7. Reproduce from scratch

Step 1 is listed for completeness but needs a PLBD CSV export that is not in
the checkout (§1 step 1). From the parquet files as they stand, start at the
second block.

```powershell
.\.venv\Scripts\python.exe -E -P src/plbd_data.py --cache <dir-with-plbd_tables> --out data/processed/plbd_merged.parquet
```

```powershell
.\.venv\Scripts\python.exe -E -P src/structure_data.py; if ($?) { .\.venv\Scripts\python.exe -E -P src/pdb_coords.py }
```

```powershell
.\.venv\Scripts\python.exe -E -P src/structure_physics.py; if ($?) { .\.venv\Scripts\python.exe -E -P src/structure_join.py }
```

```powershell
.\.venv\Scripts\python.exe -E -P experiments/consistency_check.py
```

```powershell
.\.venv\Scripts\python.exe -E -P src/train_itc.py --seeds 0 1 2 --epochs 1500 --out results/itc_ladder.json
```

Provenance for the raw snapshots, including the PLBD API paging trap and the
three unreleased structure ids, is in `docs/plbd_data_snapshot.md` — `data/` is
gitignored in full, so that file is the tracked record.
