# Enzyme_Inhibitor_Constant_Pred-

Prediction of enzyme inhibitor constants (Ki) using physics-informed neural
networks. Follow-on to EnzyCLIP (arXiv:2512.00379).

**The claim.** A model that predicts *condition-independent thermodynamic
parameters* and computes Ki through closed-form physical relations generalizes
to unseen temperatures, pH values, scaffolds and targets better than a model
that takes temperature and pH as input features.

Planning documents, in reading order:

| Document | Contents |
|---|---|
| [`PINN-enzyme-inhibitors-research-brief.md`](PINN-enzyme-inhibitors-research-brief.md) | the gap, biophysics reference, published SOTA, noise floor, candidate projects |
| [`physics-loss-design.md`](physics-loss-design.md) | identity chain, pH layer, Cheng-Prusoff bridge, loss terms, the identifiability trap |
| [`experiment-plan.md`](experiment-plan.md) | CatPred-DB audit result and why the data source moved to BindingDB |
| [`stage2-ki-bindingdb-plan.md`](stage2-ki-bindingdb-plan.md) | **the current plan** - phases, splits, architecture, ablation ladder, timeline |

---

## Status

| Phase | State |
|---|---|
| Repo skeleton (§12) | done |
| `physics.py` + unit tests (§5) | done - **47 tests passing** |
| **Phase 0b** synthetic recovery (§8) | done - see [`results/PHASE0B_FINDINGS.md`](results/PHASE0B_FINDINGS.md) |
| Phase 0b+ identifiability sweep | done - noise x T coverage x replicates |
| Phase 0b+ pH-layer gating | done - the pH layer can *hurt* |
| Phase 0b++ shared-encoder B vs C | done - **C beats B on all four splits** |
| `audit.py` written and tested | done - verified against a BindingDB-shaped fixture |
| BindingDB downloaded + md5-verified | done - full export and PDSP subset |
| **Phase 0** BindingDB audit (§3) | **done - BRANCH C**, see below |
| Phase 1 cleaning pipeline (§4) | `preprocess.py` done and tested |
| Phase 1 splits (§4) | `splits.py` done and tested (needs MMseqs2 clusters for a strict cold-target) |
| Phase 1 run on the full export | done - 563,731 clean rows, splits built |
| **Uncertainty pivot audited** | done - see [`results/PHASE0B_FINDINGS.md`](results/PHASE0B_FINDINGS.md) §11 |
| Censored (Tobit) likelihood + calibration metrics | done and tested |
| Model + ablation ladder | written, CPU baseline featurization |
| pLM encoders (ESM-2 650M / ChemBERTa) | not started - needs a CUDA torch build (~6 GB) |

Phase 0b changed four things in the plans. Read
[`results/PHASE0B_FINDINGS.md`](results/PHASE0B_FINDINGS.md) before Phase 1:
Branch A is retired, the "within 20%" pass criterion is unsound, the pH layer
must be gated on measured pH spread, and replicate depth matters more than
temperature coverage.

### Decision gate (stage2 §3) — **BRANCH C**, decided 2026-11-30

Measured on `BindingDB_All_202611_tsv.zip` (md5-verified). Full numbers in
`data/audit_report.json` and `results/condition_coverage.json`.

```
usable Ki rows             622,787      (52x CatPred-DB's 11,929)
unique pairs               492,253
pairs with >=2 records      71,774      (CatPred-DB: 0)
rows with temperature        33,161     5.32%
rows with pH                 37,167     5.97%
pairs with >=2 distinct T       283     0.06%   <-- the gate
pairs with >=3 distinct T        12
```

**Branch C: the thermodynamic layer is not buildable on this data.** The entire
multi-temperature subset is 283 pairs / 945 records / **38 unique sequences** —
too few to train an encoder that generalizes to unseen enzymes, which is the
whole contribution. Only 0.96% of temperature-bearing pairs have a second
temperature, so this is not fixed by more data: papers do not report the same
pair at two temperatures.

Do not revisit this without re-running `src/audit.py`.

| multi-T coverage | Branch | Build |
|---|---|---|
| ~~> 15%~~ | ~~A~~ | ~~3-parameter dH0, dS0, dCp~~ **retired on the Phase 0b dCp result** |
| >= 5% | B | 2-parameter: dH0, dS0 (dCp = 0, linear van 't Hoff) |
| **< 5%** | **C** | **selected** — predict dG, T as an input feature, pH layer only |

**What this costs:** temperature extrapolation, the paper's leading claim, is
not testable. pH extrapolation is very weak too (320 pairs with ≥2 pH). What
survives: scaffold and cold-target generalization, data efficiency, consistency
bounds on ΔG, and — the strongest remaining axis — heteroscedastic uncertainty.

See [`results/PHASE0B_FINDINGS.md`](results/PHASE0B_FINDINGS.md) §10 for the
full reasoning.

---

## The uncertainty pivot — audited, and it holds

The replicate axis got the same scrutiny the thermodynamic claim did
([findings §11](results/PHASE0B_FINDINGS.md)). Two corrections and one
decisive result:

**Half the "replicates" are not replicates.** 46% of pairs appearing in ≥2
publications report pKi identical to seven decimal places — one measurement
reached via two references. The honest count is **9,673 genuine replicate
pairs**, not 21,209. `preprocess.py` flags these as `value_propagated` and
`train.py` collapses them, or the σ-head gets rewarded for predicting zero
noise on pairs that only look consistent.

**The measured noise matches the literature.** Among genuine replicates,
65.4% of pairs differ by >0.3 log units and 29.2% by >1.0 — against published
figures of 65% and 27%. Pooled σ brackets the quoted 0.44 from both sides
(0.513 including propagated, 0.760 conditioned on disagreement).

**The noise is predictable from what the model sees.** Bias-corrected variance
components (ω², since plain η² is inflated by group count):

| feature | ω² | available at inference? |
|---|---|---|
| target sequence | **0.242** | yes |
| ligand | **0.221** | yes |
| affinity | 0.019 | yes, but not predictive |
| publication count | 0.0005 | no |
| curation source | −0.0000 | no |

About a quarter of label-noise variance is target-attributable and a fifth
ligand-attributable — exactly what a σ-head conditioned on (sequence, ligand)
can learn. The metadata effects are nil, so there is nothing to leak.

### Claims, with first results

CPU baseline, random split, 200k rows. Full table in
[findings §13](results/PHASE0B_FINDINGS.md).

| claim | status |
|---|---|
| σ is **calibrated** | **yes** — model E: ECE 0.0056, coverage 50.5/90.9/95.3 vs 50/90/95 |
| σ **ranks errors** | **yes** — ρ(σ,\|err\|) = 0.326, RMSE monotone across quartiles |
| most-confident quartile is better | **yes** — R² 0.486 → **0.721**, RMSE 1.11 → 0.74 |
| Tobit beats the shortcuts | **unresolved** — naive joint training collapsed; re-running with a warm-up |

Baseline for scale: model A reaches RMSE 1.011 / R² 0.575 / 72.3% within 1 log
unit, against CatPred's published Ki R² of 0.639 (which uses pLM embeddings;
this is Morgan fingerprints plus amino-acid composition on a subsample).

Two honest costs. Heteroscedastic training **trades accuracy for
calibration** — C's RMSE 1.113 vs A's 1.011 — so both are always reported.
And naive conditioning adds nothing (A 1.0112 vs B 1.0136), because 94% of
condition values are imputed; the B-vs-C comparison that was to be the paper's
centrepiece is moot on this data.

> **Training trap worth knowing.** Joint mean/variance training on a censored
> likelihood collapses: `-log Φ(z)` saturates at log 2 as σ grows while a
> Gaussian density keeps paying `log σ`, so inflating the variance is cheaper
> than learning that "inactive at 10 µM" means weak binding. Model D drove σ
> to exp(2), the clamp ceiling — 100% coverage, which *looks* like success on a
> calibration plot, with R² −0.10. Fixed by a two-stage ramp
> (`train.py::warmup_loss`): censored MSE with the variance head frozen, then
> the full likelihood. See [findings §13](results/PHASE0B_FINDINGS.md).

Evaluation is `src/calibration.py`. Coverage and **sharpness** are always
reported together: a large constant σ buys perfect coverage and is useless,
and there is a test asserting exactly that.

> **Branch A is retired.** Phase 0b found dCp unrecoverable at the real
> 0.44-log noise floor at *any* temperature coverage - Pearson r <= 0.24 for a
> per-pair fit, 0.11 +/- 0.19 with a shared encoder - and a 2-parameter fit
> matches or slightly beats the 3-parameter one on held-out truth. `audit.py`
> will therefore never select Branch A, and there is a test asserting that.
>
> Two further gates the audit now reports:
> - **pH layer**: enabled only if the Ki pH p1-p99 span is >= 3 units. In a
>   realistic pH 6.5-8.0 window the Dixon-Webb layer raises dG error by 84%.
> - **replicate depth**: records per *(pair, T, pH)* cell. Three replicates
>   lift per-pair dH0 recovery from r = 0.65 to r = 0.84; this matters more
>   than temperature coverage.

---

## ⇒ The physics route is back on, with different data: PLBD

BindingDB killed the thermodynamic layer because ΔH had to be **inferred** from
Ki at several temperatures (283 pairs, 38 sequences — [findings §10](results/PHASE0B_FINDINGS.md)).
That was the wrong framing: **ITC measures ΔH directly**, so with calorimetric
data ΔH is a *label* and the identifiability trap never arises.

[PLBD](https://plbd.org/) (Vilnius University) is the only live source of
calorimetric binding enthalpies at scale — SCORPIO returns HTTP 503 and
`pdbcal.org` no longer resolves. Audited in full with `src/audit_plbd.py`:

| | BindingDB Ki | **PLBD ITC** |
|---|---|---|
| records | 622,787 | 1,217 |
| **calorimetric ΔH** | **0%** | **97.45%** |
| temperature recorded | 5.32% | **100%** (7–43 °C, 9 values) |
| pH recorded | 5.97% | **99.75%** (5.5–11.5, 16 values) |
| pairs with ≥2 distinct T | 0.06% | **7.36%** |
| buffers recorded | no | **13** |
| distinct proteins | 3,813 | 31 batches, 2 families |

PLBD also stores compound pKa/ΔHa, **protein** pKa/ΔHa, buffer protonation
thermodynamics, and both *observed* and *intrinsic* parameters — so every
quantity a physics layer predicts is independently measured. And the pH span
(5.5–11.5) is the regime where [findings §5](results/PHASE0B_FINDINGS.md)
measured the Dixon–Webb layer *helping* by 31%, with sulfonamide pKa ≈ 10 and
Zn-bound-water pKa ≈ 7 both inside the window. `physics-loss-design.md` §2's
worked metalloenzyme example is a carbonic anhydrase — PLBD's own subject.

**The cost:** 199 compounds, 693 pairs, two families. "Generalizes across
enzymes" is out. Temperature extrapolation, pH extrapolation and recovery of
the intrinsic/observed decomposition are all in — and none were testable on
BindingDB. See [findings §16](results/PHASE0B_FINDINGS.md).

```
# audit PLBD yourself (pages politely at 250 rows; rows=12000 crashes their DB)
.venv\Scripts\python.exe -I src\audit_plbd.py --fetch experiment_itc --max-rows 1500
```

---

## Data

The plan calls for BindingDB, which is the only large public source recording
assay pH and temperature:

| File | Size | Purpose |
|---|---|---|
| `BindingDB_All_202611_tsv.zip` | 567.34 MB | the full export (updated 2026-11-26) |
| `BindingDB_PDSPKi_202611_tsv.zip` | 5.33 MB | Ki-only PDSP subset, for prototyping the audit |

Listed at <https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp>,
served from `https://www.bindingdb.org/rwd/bind/downloads/<name>`, with an md5
for each at `.../<name>.md5`.

### ⚠ bindingdb.org serves an expired TLS certificate

Verified 2026-11-30: HTTPS fails with `SEC_E_CERT_EXPIRED` (`curl` exit 35);
plain HTTP returns 200. Both archives above were therefore fetched over
**plain HTTP** and checked against the published md5:

| file | bytes | md5 | verified |
|---|---|---|---|
| `BindingDB_All_202611_tsv.zip` | 594,896,655 | `0e2ca3bdd059e85014994b7c6f02769e` | yes |
| `BindingDB_PDSPKi_202611_tsv.zip` | 5,590,095 | `2994e326fd250239bed18dc4dfc2de36` | yes |

A same-channel md5 confirms an intact transfer but does not defend against a
man-in-the-middle, since an attacker able to alter the archive could alter the
digest too. **For independent confirmation**, open
`http://www.bindingdb.org/rwd/bind/downloads/BindingDB_All_202611_tsv.md5` in a
browser over *HTTPS*, accept the certificate warning once, and check the digest
matches the table above. Worth doing before any published result leans on this
data. Re-check any archive with:

```
python -I src/verify_download.py data/raw/BindingDB_All_202611_tsv.zip
```

`data/raw/` is gitignored. Keep the unmodified archives there; every reviewer
will ask about filtering.

---

## Setup

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install numpy pandas scipy matplotlib pyarrow pytest
```

CPU torch is sufficient for Phase 0 and 0b. The ESM-2 650M embedding pass in
Phase 1 needs a CUDA build:

```
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu124
```

---

## Running things

```
# physics unit tests + Cheng-Prusoff limits + audit tests        (33 tests)
.venv\Scripts\python.exe -m pytest tests -q

# Phase 0b - synthetic recovery exactly as the plan specifies it
#            (exits 1: it does not meet the plan's criteria - see the findings)
.venv\Scripts\python.exe experiments\run_synthetic_recovery.py

# Phase 0b+ - why it fails: sweep over noise, T coverage, replicates
.venv\Scripts\python.exe experiments\run_identifiability_sweep.py

# Phase 0b+ - whether the pH layer helps, against the assay pH window
.venv\Scripts\python.exe experiments\run_ph_identifiability.py

# Phase 0b++ - the B-vs-C claim with a shared encoder and known ground truth
.venv\Scripts\python.exe experiments\run_encoder_recovery.py

# verify an archive before trusting it
.venv\Scripts\python.exe -I src\verify_download.py data\raw\BindingDB_All_202611_tsv.zip

# Phase 0 - the audit and decision gate
.venv\Scripts\python.exe -I src\audit.py data\raw\BindingDB_All_202611_tsv.zip

# deeper condition-coverage analysis, straight from the cached parquet (fast)
.venv\Scripts\python.exe -I experiments\analyse_conditions.py

# which endpoint carries the most condition metadata - Ki vs Kd vs IC50 vs EC50
.venv\Scripts\python.exe -I experiments\compare_endpoint_coverage.py data\raw\BindingDB_All_202611_tsv.zip

# Phase 1 - cleaning, then splits
.venv\Scripts\python.exe -I src\preprocess.py data\processed\ki_raw.parquet
.venv\Scripts\python.exe -I src\splits.py data\processed\ki_clean.parquet

# the uncertainty-pivot audit: is the label noise real, and is it predictable?
.venv\Scripts\python.exe -I experiments\measure_label_noise.py

# train the ablation ladder A-E and report calibration
.venv\Scripts\python.exe -I src\train.py data\processed\ki_splits.parquet --split split_random
```

---

## Layout

```
src/
  physics.py          parameter-free closed-form layers   <- most important file
  losses.py           L_Ki (heteroscedastic), L_bounds, L_multi, L_prior
  synthetic.py        forward simulator + encoder task generator
  recovery.py         per-pair maximum-likelihood fitting and metrics
  audit.py            Phase 0 audit + decision gate
  preprocess.py       Phase 1 cleaning rules (stage2 §4)
  splits.py           the five splits (stage2 §4)
  features.py         CPU featurization: Morgan FP + protein composition
  model.py            Branch C model: dG + sigma heads, optional pH layer
  train.py            the uncertainty ablation ladder A-E
  calibration.py      coverage, ECE, sharpness, RMSE-by-confidence
  verify_download.py  md5 integrity check for the BindingDB archive
tests/
  test_physics.py     the six mandated unit tests + Cheng-Prusoff limits
  test_audit.py       audit against a BindingDB-shaped fixture
  test_preprocess.py  cleaning rules, incl. replicate preservation
  test_splits.py      pair integrity across folds
  test_uncertainty.py Tobit likelihood + calibration metrics
experiments/
  run_synthetic_recovery.py     Phase 0b as specified
  run_identifiability_sweep.py  noise x temperature x replicates
  run_ph_identifiability.py     pH window vs pH layer on/off
  run_encoder_recovery.py       shared-encoder B vs C
  analyse_conditions.py         condition coverage from the cached parquet
  compare_endpoint_coverage.py  Ki vs Kd vs IC50 vs EC50 metadata
results/
  PHASE0B_FINDINGS.md  <- read this before Phase 1
  *.json, *.png        reports and figures
data/raw/             BindingDB archive, untouched (gitignored)
data/processed/       parquet per split (gitignored)
```

`src/physics.py` must keep **zero learnable parameters** - there is a test that
enforces it (`test_physics_module_has_no_learnable_parameters`). If a parameter
creeps in there, the central claim is compromised.

---

## Conventions

Ki is a dissociation constant in molar units. `pKi = -log10 Ki`, and BindingDB
reports nM, so `pKi = 9 - log10(Ki_nM)`.

```
dG(T) = R*T*ln Ki(T)              dH(T) = dH0 + dCp*(T - T0)
dG(T) = dH(T) - T*dS(T)           dS(T) = dS0 + dCp*ln(T/T0)
```

Units: dH0 kJ/mol, dS0 J/mol/K, dCp kJ/mol/K, T kelvin, T0 = 298.15 K.
At 298 K, 1 log10 unit of Ki = 5.71 kJ/mol = 1.364 kcal/mol.
