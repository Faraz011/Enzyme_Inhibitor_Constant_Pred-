# Which data can feed every layer?

Measured, not assumed. Sources: `results/cond_all.json` (full 3,247,008-row
BindingDB export, one pass, `experiments/audit_conditions.py`),
`results/condition_coverage.json`, `results/plbd_join_summary.json`,
`data/processed/preprocess_summary.json`, `data/processed/splits_summary.json`.

## 1. What each layer actually requires

| layer | needs per row | needs across rows |
|---|---|---|
| 1 encoders | SMILES, sequence | — |
| 2 shared trunk | a pKd/pKi label | — |
| 3 hierarchical enzyme effect | enzyme identity | several enzymes, several rows each |
| 4 few-shot adaptation | enzyme identity | a sparse target plus donors |
| 5 physics | T, pH, buffer id → pKa_buf/dHa_buf, compound pKa + dHa_cmpd, **metal-site pKa_Zn + dHa_Zn** | **the same pair at ≥2 distinct T and ≥2 distinct pH** |
| 6 assay layer | assay technique | the same pair on ≥2 techniques |

Two requirements in row 5 are the binding ones, and they are different in kind.

`pKa_Zn` / `dHa_Zn` describe a zinc-bound water deprotonating. That is a
carbonic anhydrase mechanism, not a generic one: on a non-metalloenzyme the
term is not merely unmeasured, it is undefined. Porting the physics layer to
pan-enzyme data is a rewrite, not a re-fit.

The across-rows requirement is what makes ΔH₀, ΔS₀ and ΔCp identifiable. One
measurement per condition fixes nothing, however many pairs there are.

## 2. The gate, and that it fails everywhere in BindingDB

`stage2-ki-bindingdb-plan.md` §3 fixed the rule in advance: multi-temperature
pairs below 5% of condition-bearing pairs ⇒ thermodynamic layer not
identifiable. Measured over the whole export:

| endpoint | rows | with T | with pH | both | pairs ≥2 T | % of bearing | pairs ≥2 pH | % of bearing |
|---|---|---|---|---|---|---|---|---|
| Ki | 622,716 | 33,161 | 37,167 | 23,758 | 283 | **0.96%** | 308 | **0.91%** |
| Kd | 132,114 | 2,427 | 4,028 | 2,243 | 18 | 0.89% | 77 | 2.29% |
| IC50 | 2,223,279 | 149,331 | 163,358 | 98,001 | 1,352 | 0.99% | 2,156 | 1.47% |
| EC50 | 270,785 | 14,735 | 7,490 | 5,717 | 307 | 2.32% | 15 | 0.22% |
| **pooled** | | | | | **2,294** | **1.30%** | **2,925** | **1.57%** |

Pooling endpoints is worth doing — 283 → 2,294 multi-T pairs, an 8× gain, and
legitimate if component 6 bridges the endpoints the way it already bridges ITC
and TSA. It still misses the gate by a factor of four. The gate fires at the
bottom branch: **T and pH as conditioned inputs, no recovered thermodynamics.**

CatPred-DB is worse, and the plan already audited it: 11,929 Ki records, zero
pairs with ≥2 records, no temperature column, no pH column.

## 3. The carbonic anhydrase subset is the real find

Restricting the export to targets named carbonic anhydrase:

| | value |
|---|---|
| rows | **58,014** (Ki 49,372 · Kd 5,773 · IC50 2,867) |
| unique sequences / ligands / pairs | 56 / 10,978 / 42,758 |
| rows with T / pH / both | 1,842 / 3,019 / 1,691 |
| pairs with ≥2 distinct T | 54 |
| pairs with ≥2 distinct pH | 158 |
| **pairs measured on ≥2 endpoints** | **631** |
| T values present | 4, 20, 22, 23, 25, 30, 37 °C |
| pH values present | 6.0 – 10.0 |

Three things follow. It is 5.7× our current PLBD table (10,217 rows) on the
one family where the Zn term is meaningful. The 631 two-endpoint pairs are a
Ki↔Kd bridge, which is component 6 applied to a new pair of techniques. And
54 multi-T pairs is still far too few for the thermodynamic layer, so this
enlarges layers 1–4 and 6, not layer 5.

## 4. Ranking

| source | layers served | rows | blocker |
|---|---|---|---|
| **PLBD** (ours) | 1–6, all of them | 10,217 | only **793 rows complete for physics**; limit is compound pKa (4,636) and dHa_cmpd (2,779) |
| **BindingDB CA subset** | 1–4, 6 | 58,014 | 54 multi-T pairs; no buffer id, no compound pKa |
| **BindingDB clean Ki** | 1–4 | 563,731 | layer 5 dead; Zn term undefined off-family |
| Assay-Aware BindingDB | 1–4, 6 | 74,425 pairs | one context per pair, no within-pair variation; no download link published |
| CatPred-DB | 1–4 | 11,929 Ki | no T, no pH, no replicates |
| PDBcal | 1–6 in principle | small | ITC + structures + conditions; size not yet audited |

**No public dataset satisfies every layer. PLBD is the only one that does, and
it does so for 793 rows.** That is not a gap in the search; it is why the
project started there.

## 5. What is already built on the Ki side

`data/processed/ki_splits.parquet` — 563,731 rows, 468,472 pairs, 3,732
sequences, 244,242 ligands, pKi mean 6.908 sd 1.572. Censoring kept with
direction: 57,232 upper-bound, 17,860 lower-bound rows (13.1%). 9,673 genuine
replicate pairs.

| split | train | test | note |
|---|---|---|---|
| random | 450,985 | 56,373 | comparability only |
| cold_target | 450,985 | 56,373 | **exact-sequence holdout — `seq_clusters_supplied: false`, so homologues leak. Not an identity-clustered split.** |
| scaffold | 450,985 | 56,373 | 86,892 Murcko scaffolds |
| temperature | 21,732 | 10,068 | the central claim |
| pH | 26,109 | 9,989 | the secondary claim |

Only the random column of the ladder had ever been run. The temperature and
pH columns are what `experiments/runners/run_ki_holdouts.sh` fills in.

---

## 6. The ladder result on BindingDB Ki: the predicted pattern did not happen

`experiments/runners/run_ki_holdouts.sh` filled in the two columns
`results/` had never held. Table from `experiments/ki_ladder_report.py`,
RMSE in pKi / R² against the test set's own variance:

| rung | random (pan-enzyme) | T holdout | pH holdout |
|---|---|---|---|
| A — MSE, no conditions | **1.011** / 0.575 | 1.458 / −0.046 | 1.488 / 0.202 |
| B — + (T, pH) as inputs | 1.014 / 0.573 | **1.411** / **0.021** | **1.462** / **0.230** |
| C — + heteroscedastic σ | 1.113 / 0.486 | 1.485 / −0.086 | 1.520 / 0.167 |
| D — + Tobit censoring | 1.624 / −0.096 | 1.475 / −0.070 | 1.533 / 0.153 |
| E — + Dixon–Webb pH layer | 1.195 / 0.406 | 1.486 / **−0.087** | 1.622 / **0.051** |

§7 of `stage2-ki-bindingdb-plan.md` predicted "A/B to win random and C–F to
win the last two columns. That pattern *is* the result."

The observed pattern is the opposite. B wins all three columns. E is the worst
rung in both holdouts, the pH holdout included — the split it exists for,
where it gives up 0.16 RMSE to naive conditioning. On the temperature holdout
no rung clears the test mean (best R² 0.021) and the σ head stops ranking
errors (spearman −0.009, RMSE not monotone in σ).

Read this as the §3 decision gate arriving a second time rather than as a
surprise: the thermodynamic layer was retired because it is unidentifiable
here, so rung E carries only a pH term, and a pH term cannot extrapolate
temperature. The informative cell is the pH column, where E was the right tool
and still lost. **On BindingDB Ki the physics does not merely fail to help; it
costs accuracy.** D's collapse on the random split (RMSE 1.624, coverage 1.000,
ECE 0.379) is a separate and already-known defect, fixed by `--warmup 4`:
`ladder_random_warmup.json` puts the same cell at 1.083.

## 7. PLBD carries 82 chimeric rows, and they are not what breaks anything

Found while mapping sequences, recorded because it looks alarming and is not.
Three PLBD constructs are **chimeras** — a CA II scaffold with the target
isozyme's active-site residues grafted in — so they are 97–98% identical to
CA II by construction:

| construct | isozyme label | rows | identity to CA II |
|---|---|---|---|
| `chCA XII` | CA XII | 62 | 0.977 |
| `chCA IX(6 mut.)` | CA IX | 10 | 0.977 |
| `chCA VI` | CA VI | 10 | 0.981 |

82 rows of 10,027, 0.8%. The real target is `CA IXm`, 788 rows, 0.151 identity
to CA II — a genuinely different protein. So the §5.6/§5.7 enzyme-holdout and
LOEO results are **not** measuring transfer to a CA II mutant with CA II left
in training; that worry does not survive the count. What remains is a small
contaminant: 62 chCA XII rows sit inside a LOEO donor at 0.977 identity to
CA II, which deserves a mask eventually, not a re-run.

Two methodological notes for anyone repeating the mapping. Chimeras must be
excluded from the *reference* set or every true CA II query looks ambiguous
against them and the 15,653-row CA II block is silently dropped. And identity
must not be computed with `difflib`: its matching blocks are a longest-common-
*subsequence*, free to match single residues scattered across the chain, and
over a 20-letter alphabet it rated CA II against CA VI at 0.981. An ungapped
best-offset identity puts distant isozymes at 0.08–0.58, which is the right
order of magnitude.

## 8. The carbonic anhydrase Ki ladder

48,484 rows, one family, pair-grouped splits, zero straddling pairs.
`experiments/runners/run_ca_ki.sh`, same settings as §6 so the columns compare.

| rung | CA random | CA cold isozyme (CA IX) | CA scaffold |
|---|---|---|---|
| A | **0.719** / **0.721** | **1.128** / **0.118** | 1.032 / 0.562 |
| B | 0.723 / 0.718 | 1.136 / 0.106 | **1.015** / **0.576** |
| C | 0.725 / 0.716 | 1.180 / 0.036 | 1.022 / 0.570 |
| D | 0.771 / 0.679 | 1.424 / −0.404 | 1.041 / 0.554 |
| E | 0.770 / 0.680 | 1.386 / −0.331 | 1.075 / 0.524 |

Test spreads: random 1.361, cold isozyme 1.201, scaffold 1.558. Restricting to
one family nearly halves the pan-enzyme error, 1.011 → 0.719 pKi.

**Rung E wins no column anywhere in this project's Ki work.** Best rungs over
all seven columns: A, C, B, B, A, A, B. On the cold isozyme D and E do not
merely lose, they fall below the test mean while A stays above it.

### The confident-quartile claim is a denominator artefact

CatPred reports Ki R² rising 0.639 → 0.78 on filtering to the low-uncertainty
quartile. `src/calibration.py` records both conventions, so this is checkable.
CA random, rung C, overall R² 0.716:

| quartile | RMSE | R² vs the quartile's own variance | R² vs global variance |
|---|---|---|---|
| most confident | **0.555** | **+0.683** | +0.834 |
| 2 | 0.654 | +0.749 | +0.769 |
| 3 | 0.723 | +0.681 | +0.718 |
| least confident | 0.918 | +0.683 | +0.545 |

The RMSE improvement is real and large: 0.725 → 0.555, a 23% reduction,
monotone in σ in every CA column. But R² against the quartile's **own**
variance *falls*, 0.716 → 0.683, because a confident quartile is a
narrower-spread quartile. The headline rise only appears against the global
variance. **The gain is in RMSE, not in R²**, and quoting the R² version
overstates it. Report the error reduction.

### σ is informative exactly where the point prediction is not

Cold isozyme, rung E: overall R² −0.331, worse than CA IX's own mean. Yet
spearman(σ, |err|) = **+0.369**, the highest in the whole table, and the most
confident quartile predicts at RMSE **0.876** against a label spread of 1.201 —
usable, while the least confident quartile sits at 2.118. On an unseen enzyme
the model cannot predict, but it can tell you which rows it cannot predict.
That is the one claim from `stage2-ki-bindingdb-plan.md` §1 that survives.

### What was NOT tested here

`src/train.py` implements no enzyme random effect and no few-shot adaptation —
components 3 and 4 do not exist in the Ki pipeline. The cold-isozyme split is
precisely where closed-form partial pooling and few-shot offsets should earn
their keep, and on PLBD they do (§5.7: +0.35 R² on CA IX from 16 labelled
rows). The 0.118 in the table above is therefore a floor for this framework,
not its result.

## 9. Components 3 and 4 wired into the Ki pipeline: no reproduction of the PLBD gain

`src/model.py` now carries the closed-form per-enzyme intercept and
`src/train.py` solves it by coordinate descent with leave-one-out offsets
(`tests/test_ki_enz.py`, 16 tests). Rung A, λ chosen on the validation isozyme,
never on CA IX. `experiments/runners/run_ca_ki_enz.sh`.

| setting | val loss | RMSE | R² | b_sd | isozymes seen |
|---|---|---|---|---|---|
| **CA IX held out entirely** | | | | | |
| off | **1.613** | **1.128** | **+0.118** | – | – |
| λ=10 | 1.954 | 1.234 | −0.055 | 0.493 | 7/9 |
| λ=30 | 1.942 | 1.231 | −0.050 | 0.463 | 7/9 |
| λ=100 | 1.909 | 1.222 | −0.034 | 0.382 | 7/9 |
| **CA IX with 40% of its ligands in train** | | | | | |
| off | 0.5983 | 0.791 | +0.564 | – | – |
| λ=10 | 0.5942 | 0.791 | +0.565 | 0.329 | 9/9 |
| λ=30 | **0.5940** | **0.790** | **+0.565** | 0.298 | 9/9 |
| λ=100 | 0.5947 | 0.790 | +0.565 | 0.225 | 9/9 |

**Zero-shot: it hurts, consistently.** All three penalties lose to the
baseline on validation and on test, monotonically in λ — weaker shrinkage,
worse result — and validation and test agree on the ordering. The mechanism is
the predicted one: once the offsets absorb each seen isozyme's mean, the trunk
has less reason to encode isozyme level from the sequence features, and CA IX,
receiving an offset of exactly 0, lands nearer the grand mean than the pooled
model put it. The term that makes the estimator safe at n_t = 0 is the same
term that makes it useless there.

**Few-shot: no measurable effect.** −0.001 RMSE, +0.001 R². §5.8 measured cell
RMSE moving a median 0.047 on BLAS thread count alone, so this is two orders of
magnitude inside the noise. Report it as null, not as a win.

### Why, and what would actually test it

The split is misnamed. CA IX contributes **2,883 training rows** here — 40% of
a 7,413-row block — against the 10 to 21 rows the PLBD curve covers. The
shrinkage estimator is a low-data device: `b_t = Σr_i/(n_t + λ)` earns its keep
when n_t is small enough that nothing else can place the enzyme. At n_t = 2,883
the trunk learns CA IX's level from CA IX's own rows and the offset has nothing
left to add. The +0.35 R² on PLBD came from N = 16, not from 40%.

This is the same error as the LOEO donor arm, which gives donors 92–182 rows
and was read as few-shot evidence. **A fraction of a data-rich enzyme is not
few-shot.** The test that would settle it is the CA IX curve on Ki: subsample
CA IX's training rows to N = 0, 2, 5, 10, 16, 21, 50, 100, 500, 2883 and find
where the offset starts paying. That experiment is not run.

---

## 10. The CA IX N-curve, and why component 3 is dead on this dataset

Section 9 found the enzyme intercept doing nothing on the few-shot split and
blamed the row count: CA IX had 2,883 training rows there, and shrinkage is a
low-data device. This section swept the low-data range the estimator was built
for, and then measured the thing that should have been measured first.

### 10.1 Design

The trunk is trained **once** per arm with CA IX entirely absent, and the
offset is solved in closed form at each N. That is not an economy — it is the
scenario the project's objective names, accuracy on one enzyme from few rows
*without fine-tuning*. Retraining on the N rows would be fine-tuning.

| | |
|---|---|
| test set | 4,384 CA IX rows, **fixed at every N**, ligands disjoint from the sampling pool |
| sampling pool | 2,757 CA IX rows, 2,490 ligands — at N ≤ 50, N rows ≈ N distinct compounds |
| trunk train | 30,123 rows, no CA IX; CA XII keeps a compound-grouped 40% so epoch selection sits in the fitted-offset regime (the §9 bug) |
| arms | **cold** = no enzyme effect in training; **warm** = effect active on the other isozymes |
| λ | reported three ways: `lam30` fixed a priori, `sel` picked on CA XII at the same row budget, `oracle` = best per N on the CA IX test set |
| repeats | 30 per N |

λ had to be handled carefully: picking it on the CA IX test set would make the
whole curve an oracle. `sel` is the protocol someone could actually run.

### 10.2 The curve (cold trunk; CA IX label sd 1.198)

| N | lam30 | sel | ±se | oracle | N-mean | sel R² | gain |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.996 | 0.996 | — | 0.996 | — | +0.309 | 0 by construction |
| 2 | 0.997 | 1.003 | .004 | 0.995 | 1.444 | +0.299 | −0.007 |
| 5 | 0.997 | 0.998 | .002 | 0.995 | 1.324 | +0.306 | −0.002 |
| 10 | 0.996 | 0.999 | .003 | 0.994 | 1.252 | +0.304 | −0.003 |
| 21 | 0.998 | 1.006 | .006 | 0.994 | 1.224 | +0.295 | −0.010 |
| 100 | 0.995 | 0.997 | .001 | 0.993 | 1.205 | +0.308 | −0.001 |
| 2757 | 0.993 | 0.993 | .000 | 0.993 | 1.199 | +0.313 | +0.003 |

The warm arm is the same shape and worse everywhere (pooled 1.011; −0.012 to
−0.025 against cold at matched N), consistent with §9: training with the
effect on makes the trunk worse at an enzyme it has never seen.

Two bars, not one. With 30 repeats on a fixed 4,384-row test set the standard
error falls to 0.000, so a +0.002 gap is "significant" while being physically
meaningless. A gain also has to clear **0.047** — the run-to-run spread this
pipeline shows from BLAS thread count alone (§5.8). **No N in the grid clears
both.** The offset never pays, at any row count, in either arm.

One thing the selection protocol got right: in the cold arm CA XII chose
λ = 100, the most aggressive shrinkage on offer, at every N ≤ 50, and only
switched to λ = 3 once it had 100+ rows. Given a free choice it elected to
turn the mechanism nearly off at low N. The cost of not knowing λ is small
either way (sel − oracle: mean +0.004, worst +0.012).

### 10.3 Why — the measurement that settles it

A flat curve has two possible causes with opposite implications: the estimator
is poor, or there is no per-enzyme shift to estimate. So measure the **oracle
constant shift** — the single b minimising RMSE on an isozyme's own held-out
rows, fitted on those rows' labels. It is unattainable, which is the point: no
estimator can beat it, so it bounds component 3 from above regardless of λ, of
how the offset is pooled, or of how many rows the enzyme has.

| isozyme | rows | oracle b | RMSE b=0 | b=oracle | buys |
|---|---:|---:|---:|---:|---:|
| CA IX | 4,384 | +0.0869 | 0.9961 | 0.9923 | **+0.0038** |
| CA XII | 3,456 | −0.0789 | 0.8473 | 0.8436 | **+0.0037** |

**The best any per-enzyme constant can do is +0.004 log units — 8% of the
noise floor.** Component 3 is not badly estimated here; there is nothing for
it to estimate.

The arithmetic says why, and generalises. A constant shift b reduces RMSE² by
exactly b², so the RMSE gain is ≈ b²/(2·RMSE). At RMSE ≈ 1.0 a shift must
reach

  b ≳ √(RMSE² − (RMSE − 0.047)²) = **0.30 log units**

before it is worth more than the noise floor. CA IX's is 0.087, about
3.5× too small. The 23-dim protein descriptors already place CA IX's level
correctly even though the trunk never saw it; what is left is ligand-specific
error, which no enzyme-level constant can touch.

That also explains the sign of the §9 result and the small losses at N ≤ 21
above: an offset estimated from few rows is almost all noise (the mean
residual on all 2,757 labelled rows is +0.130, still 50% above the +0.087 that
turns out to be optimal), and adding a noisy constant to a prediction that
needed no constant can only hurt.

### 10.4 What this does and does not rule out

Ruled out for BindingDB Ki, firmly: component 3 **as specified** — enzyme
random *intercepts* with partial pooling — and component 4 built on it. The
bound is tight, the mechanism is arithmetically incapable of mattering, and
more data or a better λ cannot change that.

Not ruled out: a per-enzyme **slope** or enzyme × ligand-feature interaction.
The headroom calculation bounds a constant only. If CA IX's error is
structured in ligand space rather than shifted, a random-intercept model is
exactly the wrong shape for it and a random-slope model is the next
experiment, not a reiteration of this one.

Also untouched: this says nothing about PLBD, where the offset carried the
CA IX curve. The regimes differ — PLBD has small per-enzyme blocks across ITC
and TSA channels with genuinely different assay levels, while BindingDB Ki is
one endpoint pooled across labs with the per-enzyme level already in the
descriptors. The honest reading is that the mechanism's value is a property of
the dataset, not of the architecture.

### 10.5 Two secondary results

**The pooled model beats "measure it yourself" at every N.** Predicting the
mean of N CA IX labels gives 1.444 at N=2 and still 1.199 with all 2,757 rows;
the pooled model, which has never seen CA IX, gives 0.996. A lab with 2,757
CA IX measurements in hand is better off using a model trained without them
than using their own mean. That is the useful form of the transfer claim, and
it does not depend on components 3 or 4 at all.

**Caveat on the headline number.** 0.996 / R² +0.309 is better than the
§8 cold-isozyme figure of 1.128 / +0.118, but the two are **not comparable**:
this test set is 4,384 CA IX rows (60% of ligands) against that one's full
7,413, and this trunk has CA XII's 40% as extra training data. The gain is
split bookkeeping, not progress. Both trunks were also still improving at
epoch 9 — more epochs would likely lower the pooled RMSE further and shrink
the offset's role again.

---

## 11. Random slopes: the shape §10 could not rule out

§10's bound covers a per-enzyme **constant** only. This tests the other shape.
The model makes the two exactly comparable, because `head_mean` is a single
Linear on the 512-dim trunk output:

    random intercept  = per-enzyme perturbation of head_mean.BIAS
    random slope      = per-enzyme perturbation of head_mean.WEIGHT too

Ridge on X = [1, Z] with penalty `diag(lam_b, alpha·I)`, fitted on the
enzyme's N labelled rows with the trunk **frozen**. At `alpha -> inf` the
slopes vanish and the intercept becomes exactly `sum(r)/(N + lam_b)` — the §9
estimator. So `alpha = inf` is not a separate baseline, it *is* the intercept
model, and any gain from finite alpha is specifically the slope's. The script
asserts that identity numerically before it runs anything
([ca9_ki_slopes.py](../experiments/ca9_ki_slopes.py), `_check_nesting`); a
nesting claim that is only asserted in a comment is worthless.

Solved in the dual, so cost is O(N) not O(512):
`G(a) = J/lam_b + K/a`, `c = (G+I)⁻¹ r`, `corr = sum(c)/lam_b + (Z_test Zs')c/a`.

### 11.1 The control that decides what a gain means

A correction fitted on CA IX's rows could be doing one of two things, with
opposite consequences: capturing how CA IX specifically differs (component 3
lives, in slope form), or patching residual structure the trunk underfits for
*every* enzyme (nothing per-enzyme is happening and the right fix is a better
trunk). So `global` fits the identical correction on N rows drawn from the
**training** isozymes and applies it to the CA IX test set.

This mattered. A first pass on a deliberately under-trained 1-epoch trunk
(pooled 1.106) showed the slope buying +0.117 at N=1000 — and on that trunk
the *intercept* also "worked" (1.106 → 1.070 at N=10), flatly contradicting
§10. Both were artifacts of underfitting. The numbers below are the 10-epoch
trunk, where the intercept is correctly flat.

### 11.2 Result (trunk pooled RMSE 0.996, CA IX label sd 1.198)

Ligand-feature space (d = 1024); `enzyme-specific` = global − slope:

| N | intercept | slope | ±se | global ctrl | oracle | slope buys | enzyme-specific |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.996 | 0.993 | .001 | 0.999 | 0.987 | +0.003 | +0.005 |
| 21 | 0.995 | 0.989 | .001 | 1.001 | 0.980 | +0.006 | +0.011 |
| 50 | 0.995 | 0.980 | .003 | 0.999 | 0.958 | +0.015 | +0.020 |
| 100 | 0.995 | 0.967 | .003 | 0.998 | 0.937 | +0.029 | +0.032 |
| 250 | 0.995 | 0.935 | .009 | 1.005 | 0.903 | +0.060 | +0.070 |
| 500 | 0.994 | 0.872 | .006 | 1.021 | 0.871 | +0.122 | +0.148 |
| 1000 | 0.993 | 0.836 | .002 | 1.022 | 0.836 | **+0.157** | **+0.185** |

Trunk-embedding space (d = 512) is the same shape, better at low N and
slightly worse at high N: slope 0.977 at N=16 (oracle 0.920), 0.956 at N=100,
0.834 at N=1000.

Four things to read off it:

1. **The intercept is flat at 0.993–0.998 at every N, in both spaces.** §10
   reproduced from a completely different code path. That is the control on
   the control.
2. **The slope is real and it is enzyme-specific.** The global control never
   helps and at large N actively hurts (1.022 at N=1000), so the gain is not
   the trunk being patched. The enzyme-specific margin grows from +0.005 at
   N=10 to +0.185 at N=1000.
3. **It clears the 0.047 floor from about N = 250** (N ≈ 100 in trunk space).
4. **At low N the bottleneck is λ/α selection, not the mechanism.** At N=16 in
   trunk space the oracle reaches 0.920 while the CA XII-selected version gets
   0.977 — a 0.057 gap, itself bigger than the noise floor. The signal is
   present at 16 rows; a single surrogate enzyme cannot reliably find the
   hyperparameters that extract it. CA XII picked a finite alpha in only 12 of
   30 draws at N=16, against 30 of 30 at N=100.

### 11.3 What this changes, and what it does not

Component 3 splits in two. As **intercepts** it is dead on BindingDB Ki, now
twice measured. As **slopes** the mechanism is genuine, enzyme-specific, and
has a large ceiling — but with the current one-surrogate selection rule it
needs ~100–250 rows to clear the noise floor, and the standing objective asks
for high accuracy from *few* rows. In the genuinely few-row region (N ≤ 21)
the honest gain is +0.006 to +0.021, still under the floor.

So this is not yet a win against the objective. It is the first mechanism in
this project whose ceiling is demonstrably worth chasing, which the intercept's
never was: §10 bounded the intercept at +0.004 forever, whereas the slope
oracle at N=16 is +0.076.

Three caveats, stated rather than buried:

- **At N ≥ 250 "few-shot" no longer applies.** The trunk stays frozen, so no
  shared parameters are fine-tuned, but fitting 1024 ridge coefficients on 500
  CA IX rows is better described as per-enzyme last-layer adaptation than as
  few-shot transfer. The claim should be made in those words.
- **Pool and test ligands are disjoint** (verified: zero overlap), so the gain
  is not ligand-level leakage. Those ligands do appear in training bound to
  *other* isozymes, which is precisely the enzyme × ligand interaction being
  measured, not a leak.
- **An assay/lab confound is not excluded.** If CA IX's BindingDB rows carry
  lab-specific bias correlated with ligand chemistry, a slope in ligand space
  would absorb some of it and look like biology. Nothing here separates those.

### 11.4 The next experiment this implies

Not more N. Better selection, since §11.2 item 4 says that is what is binding
at low N: pick (lam_b, alpha) by leave-one-isozyme-out over the seven training
isozymes instead of on CA XII alone, and consider restricting the slope to the
top-k trunk directions so the low-N fit is better conditioned. If LOIO
selection recovers even half of the N=16 oracle gap, component 3 in slope form
becomes a real answer to the objective rather than a promising ceiling.

---

## 12. Why we lag: four candidate causes, measured

The question was whether the deficit against published Ki models is a training
problem, a framework problem, or a data problem. All four candidates were
measured rather than argued. One of them is the answer and it is not the one
the framework was built around.

### 12.1 The comparison that actually matters

CatPred is the wrong yardstick. It regresses log10(Ki) on 11,929
BRENDA/SABIO-RK records, never reports RMSE or its test-label sd, and reports
Ki R² inconsistently across its own text (0.6319 / 0.637 / 0.639). Derived
from its MAE under a Gaussian assumption its label sd is **≈1.8**, so its
absolute error (~1.1 log units) is probably *worse* than our 1.011 — its
higher R² is substantially a wider denominator. §6's metric trap, again.

The right yardstick is the published **BindingDB Ki** benchmark: 144,525
pairs, labels verified as `-log10(Ki[M])` = our pKi, random pair split — our
protocol family, our label scale, our database.

| model | Ki RMSE (pKi) |
|---|---:|
| Ada-kNN-DTA | 0.735 |
| kNN-DTA | 0.750 |
| SSM-DTA | 0.792 |
| BACPI | 0.800 |
| DeepAffinity | 0.840 |
| **Random Forest** | **0.970** |
| **ours, rung A** | **1.011** |

We are last, by 0.28 from the best and **0.04 behind a Random Forest**. That
ordering is what needed explaining.

### 12.2 Not the data

From the label audit: the replicate noise floor on BindingDB Ki is
**0.52–0.63 pKi** (52% of nominal replicate pairs are citation copies; among
genuine remeasurements 26% of pairs disagree by >1.0 log unit). Our 1.011 is
**1.62×** that floor. The implied ceiling is **R² 0.84** on our own test fold,
0.68 even by the most pessimistic split-half reliability measurement. There is
0.10–0.26 R² of headroom. We are not noise-limited.

### 12.3 Not censoring — and it flatters us

14.35% of test rows are censoring thresholds (">10 µM" stored as pKi 5.000).
This was the one component worth defending as "their data, not our model", so
it was measured directly ([censoring_decomposition.py](../experiments/censoring_decomposition.py),
which also reproduces the published number: 1.0133 against 1.0112, inside the
0.047 floor).

| score | n | RMSE | R² |
|---|---:|---:|---:|
| all rows, pKi as written | 20,475 | 1.0133 | +0.5734 |
| uncensored only | 17,537 | 0.9926 | +0.5427 |
| censored only | 2,938 | 1.1291 | +0.3527 |
| bound-aware (one-sided on censored) | 20,475 | 1.0044 | +0.5808 |

Scoring inequalities as equalities costs **0.0089 RMSE** — a fifth of the
noise floor, and 11% of the gap. Deleting censored rows outright leaves 0.9926,
still short. And R² *falls* when they are removed, because they widen the
denominator more than the numerator: **censoring inflates our R², it does not
penalise it.** The excuse is void.

One real finding hides here: only **19.7%** of ">" bounds are predicted on the
consistent side, against the 73.5% rate at which a real measurement falls
below such a bound. The model pulls weak binders toward the population mean.

### 12.4 Not undertraining — we overfit

The prior was that 10 epochs with validation still falling meant we never
converged. Measured over 20 epochs on 95,317 training rows, the full
validation trajectory bottoms at **epoch 12 (1.1820)** and rises after, while
train loss runs 1.8754 → **0.2460**. A 4.8× train/val gap is severe
overfitting, not underfitting.

The 10-epoch setting was accidentally near-optimal: `CosineAnnealingLR` with
`T_max=epochs` anneals the LR to ~0 exactly at the val minimum, which both
masks the plateau and makes the epoch count silently load-bearing. Extending
to 20 epochs is *worse*, because the schedule hands the model more LR budget
to memorise with.

### 12.5 The protein representation carries no biochemistry

Three arms, identical rows/seed/epochs, differing only in the protein table
([protein_ablation.py](../experiments/protein_ablation.py)):

| arm | what it does | RMSE | R² |
|---|---|---:|---:|
| full | the real 423-dim descriptors | 1.1029 | +0.4968 |
| shuffled | descriptors permuted across distinct sequences — identity still a usable key, values biologically wrong | 1.1033 | +0.4965 |
| blind | protein features zeroed | 1.1779 | +0.4261 |

**Shuffling the descriptors costs +0.0004 RMSE** — one hundredth of the noise
floor. The protein side is worth +0.0750 in total and **+0.0746 of that is
enzyme identity alone.** The 423 dimensions function as an arbitrary lookup
key, not as biochemistry.

That is a structural ceiling, and it explains results elsewhere in this
document rather than merely sitting beside them: a representation that encodes
*which* enzyme but nothing *about* it cannot transfer to an unseen enzyme by
similarity (§8's cold-isozyme R² 0.118), and it leaves no systematic
per-enzyme offset for a random intercept to recover once identity is already
memorised (§10's +0.004 bound). For contrast, CatPred's own Ki ablation moves
R² 0.525 → 0.639 by adding protein features that do carry content.

### 12.6 It is the model — a tree beats it on our own features

Identical rows, identical features, identical split
([classical_baseline.py](../experiments/classical_baseline.py)):

| learner | RMSE | R² | cost |
|---|---:|---:|---:|
| train-mean constant | 1.5584 | −0.0046 | 0s |
| Ridge (α=1) | 1.3421 | +0.2549 | 13s |
| **our neural net (rung A)** | **1.1029** | **+0.4968** | — |
| HistGradientBoosting, 300 it | 1.0256 | +0.5649 | 16 min |
| **HistGradientBoosting, 1000 it** | **0.9285** | **+0.6434** | 48 min |

**A gradient-boosted tree on our own features beats our neural network by
0.174 pKi — 3.7× the noise floor — and reaches R² 0.6434, above CatPred's
0.6319, on harder data and with 40% fewer rows than our published run.**

Ridge at 1.3421 shows the signal is strongly non-linear, so this is not "a
linear model was enough". The features already contain enough information to
reach 0.93; our MLP extracts 1.10 from them.

### 12.7 Verdict, and what it costs the rest of this document

Ranked by measured effect:

1. **The learner (+0.147 R²).** Not the data, not the features, not the
   physics. An MLP that overfits 4.8× is leaving the most on the table, and a
   50-line scikit-learn baseline beats it.
2. **The protein representation (+0.05 to +0.20 R², literature).** Ours is
   ID-only, measured. This is the structural fix and the one that matters for
   unseen enzymes rather than for the random split.
3. **Regularisation and model selection.** Early stopping on patience, and an
   LR schedule not tied to the epoch count.
4. **Ensembling.** CatPred's published Ki numbers are a 10-model ensemble with
   an NLL mean+variance objective; we train one model.

Explicitly **not** worth building, on measured evidence: cross-attention
(≈+0.03 R², negative in 3 of 16 published cells, 2× the parameters) and a
ligand GNN (costs ~0.08 RMSE against ECFP on chemical splits; wins only when
drug *and* target are simultaneously out-of-distribution). Morgan fingerprints
are not the bottleneck.

**What this costs the ladder.** §8's conclusion — rung A wins, the physics
rungs B–E add nothing — stands as a *relative* statement and is unaffected.
But the whole ladder was benchmarked against a baseline that is itself 0.17
too weak. "Rung A is our best Ki model" was true only of the models we built;
a stock gradient-boosted tree beats every rung. Any future claim that a
physics layer helps must clear the GBM, not rung A.

Two things not yet done: the strict head-to-head at the published 200,000-row
setting (the GBM above had 95,317 training rows against rung A's 159,178 and
still won, so the gap is if anything understated), and `src/encoders.py` —
195 lines that cache frozen ESM-2 650M and ChemBERTa embeddings, written,
never imported anywhere, never run, with no cached output on disk. The
top-ranked structural fix is already in the repository, switched off.

---

## 13. ESM-2 wired in: a real win on the easy split, nothing on the hard one

§12.7 named `src/encoders.py` as the top-ranked structural fix sitting unused.
It is now wired in and measured.

**What was built.** `src/encoders.py` gained `--model` and `--threads` so a
checkpoint can be chosen (the 650M is ~2.5 GB and hours on CPU; the 35M proves
the path in minutes). `src/features.py` gained `load_protein_embeddings`,
returning a table and a `{sequence: row}` dict in `build_tables`' own format,
so swapping representations swaps two values and changes nothing else — it
raises on a cache miss rather than letting `Batcher`'s `.map()` produce a
silent NaN. `src/train.py` gained `--protein-emb` and records
`protein_features` / `protein_dim` in every report, so no future result file
is ambiguous about which representation produced it. 260 tests still pass.

**Cache:** all 3,732 unique sequences, `esm2_t12_35M_UR50D`, 480-dim,
1,431 s on 4 CPU threads, 327 sequences (8.76%) truncated at the 1,022-token
context. CUDA is unavailable on this machine, so the 650M checkpoint
extrapolates to roughly 8 hours and has **not** been run — everything below is
the 35M model.

### 13.1 Random split (test sd 1.555)

| protein representation | net, full | net, shuffled | net, blind | GBM 1000 it |
|---|---:|---:|---:|---:|
| handcrafted, 423-dim | 1.1029 | 1.1033 | 1.1779 | 0.9285 |
| **ESM-2 35M, 480-dim** | **1.0083** | 1.0086 | 1.1773 | 0.9267 |

**ESM-2 improves the network by 0.0946 RMSE (+0.083 R², 1.1029 → 1.0083)** —
twice the noise floor, a real gain, and the largest single improvement any
change has produced in this project.

And it is not biochemistry. **Shuffling the ESM-2 embeddings across sequences
costs +0.0003** — the same null as the handcrafted descriptors in §12.5. What
changed is the *quality of the identifier*: enzyme-ID alone was worth +0.0746
with handcrafted features and is worth **+0.1687** with ESM-2. 480 continuous
pLM dimensions separate 2,788 sequences more learnably than 423 handcrafted
ones, and a permutation preserves that separation perfectly.

The gradient-boosted tree is **indifferent** to the representation
(0.9285 → 0.9267, +0.0018) and still beats the best network by 0.082. It had
already extracted the identity information from the handcrafted features.

### 13.2 Cold-target split — zero sequence overlap (test sd 1.747)

| protein representation | net, full | net, shuffled | net, blind |
|---|---:|---:|---:|
| handcrafted, 423-dim | 1.5198 | 1.5337 | 1.5243 |
| ESM-2 35M, 480-dim | 1.5346 | 1.5873 | **1.5198** |

**For an unseen enzyme, the best model ignores the protein entirely.** ESM-2
with real embeddings (1.5346) is *worse* than the same network with the
protein features zeroed (1.5198). Handcrafted features are worth +0.0045,
inside the floor. The whole +0.169 that ESM-2 bought on the random split was
identity, and it vanishes exactly when identity is removed.

ESM-2 is not pure noise: on this split, wrong embeddings cost +0.0526 against
right ones, just clearing the 0.047 floor. So there is *some* content — just
not enough to beat having no protein information at all.

### 13.3 Why the content does not transfer

Two measurements explain it.

**The split is not as cold as its name — but not as badly as first stated.**
`requirements.txt` already flagged that `splits.py` falls back to
exact-sequence holdout and needs `mmseqs easy-cluster --min-seq-id 0.3`.

A first pass measured nearest-neighbour *cosine in ESM-2 space* — median
0.9846, 40.5% above 0.99 — and read that as near-duplicates leaking across
folds. **That inference was wrong and is corrected here.** §14 built an
honestly separated split and found 87% of its test sequences still exceed 0.95
cosine to a training sequence. Mean-pooled ESM-2 embeddings occupy a narrow
cone, so cosine in that space is not a homology measure and cannot establish
leakage.

Measured instead by 3-mer Jaccard on the sequences themselves, the leak is
real but confined to a tail: median nearest-train similarity is only **0.1508**,
yet **30.7%** of test sequences have a training neighbour at ≥0.40, 11.9% at
≥0.80 and **5.5% at ≥0.95** — the last group being effectively the same
protein under a different exact string, which exact-sequence holdout does not
catch. So these numbers remain a *lower bound* on cold-target difficulty, for
a 30% tail rather than for most of the fold.

**Per-target affinity level does not follow sequence similarity.** Predicting
a test row from the nearest training sequence's mean pKi gives RMSE **1.9172,
R² −0.2173** — worse than the global training mean (1.7800). CatPred reports
0.332 for its own nearest-neighbour Ki baseline, so this is not a universal
property of the task; it is a property of this corpus. The likely reason is
that a target's mean pKi here reflects **which ligands were assayed against
it** — patent series against screening sets, 9 sources, 354 organisms — not
the enzyme's intrinsic affinity. Any protein representation that tries to
predict a target's affinity level from sequence is therefore fitting
assay-corpus structure, and near-duplicate sequences from different
organisms or submission batches carry genuinely different label distributions.

This is the measured version of a skepticism the literature only asserts: the
kinase-benchmark preprint argues ESM-2 "functions largely as an implicit
target identifier", and Avdiunina et al. (JCIM 2025) find protein embeddings
contribute minimally under permutation — but neither isolates it on Ki, and
neither runs the shuffle control against a *no-protein* arm. §13.1 and §13.2
do, on pKi, and both land on identity.

### 13.4 Revised ranking

| change | random split | cold target | status |
|---|---|---|---|
| gradient-boosted tree instead of the MLP | **+0.147 R²** | not yet run | measured, §12.6 |
| ESM-2 instead of handcrafted descriptors | **+0.083 R²** | **−0.015 RMSE, i.e. nothing** | measured here |
| both together | GBM indifferent (+0.0018) | not yet run | measured, §13.1 |

The two top-ranked fixes do not compose: the tree does not care about the
representation, and the representation only helps the learner that was
underperforming. The honest reading is that **ESM-2 partly fixed the network's
weakness rather than adding information** — it closed 54% of the gap between
the MLP and the tree without closing the gap itself.

Three things this leaves open, in order of value:

1. **A real identity-clustered split.** Every cold-target number in this
   project, §8's included, is measured on exact-sequence holdout with 40% of
   test sequences at >0.99 cosine to training. Until `mmseqs easy-cluster
   --min-seq-id 0.3` is run, we do not know what unseen-enzyme performance is,
   and that is the project's stated objective.
2. **The 650M checkpoint**, ~8 CPU-hours. 35M carrying no transferable content
   does not prove 650M carries none; capacity is exactly what might differ.
   The conclusions above are scoped to the 35M model and should not be quoted
   for ESM-2 in general.
3. **Binding-site-focused pooling rather than whole-sequence mean pooling.**
   Mean-pooling 1,022 residues to one vector is where per-target biochemistry
   would most plausibly be lost, and it is the one design choice in the
   encoder that was never varied.

---

## 14. An honest identity split, and what it reverses

§13 drew its cold-enzyme conclusions on `split_cold_target`. That split holds
out enzymes by *name*, which is not the same as holding out *sequences*, so the
first job here was to measure whether it leaked and then rebuild it.

### 14.1 The old split leaked, and the first diagnosis of it was wrong

A first pass measured nearest-neighbour **cosine in ESM-2 space** between test
and train sequences: median 0.9846, 40.5% above 0.99. That looked like
near-duplicates leaking across folds. **That inference was wrong.** The
honestly-separated split built below still shows 87% of pairs above cosine
0.95, which means mean-pooled ESM-2 embeddings occupy a narrow cone and cosine
is simply not a homology measure. Any conclusion resting on embedding cosine as
a proxy for sequence identity is unsafe.

Re-measured with 3-mer **Jaccard** instead, `split_cold_target` does leak, but
less dramatically than the cosine reading suggested: median nearest-train
Jaccard 0.1508, yet **30.7% of test sequences sit at ≥0.40, 11.9% at ≥0.80, and
5.5% at ≥0.95, with a maximum of 1.0000** — i.e. some test sequences appear
verbatim in training under a different target name.

### 14.2 The replacement split, and its guarantee

`experiments/build_identity_split.py` builds `data/processed/cold_cluster_split.json`:
3-mer Jaccard, single-linkage via connected components at threshold 0.40,
largest-cluster-first row packing to hit 80/10/10. From 3,732 sequences it
forms **2,432 clusters** (largest 65) and lands exactly on 95,241 / 12,019 /
11,952 rows. The script then **asserts** the property it claims: maximum
cross-fold Jaccard **0.3981**. This is the conservative choice — unlike sphere
exclusion it guarantees *every* cross-fold pair is below threshold, not just
every pair involving a cluster representative.

The honest split is harder, as it should be: test label sd rises to 1.739 and
the best model goes from 1.52 on the leaky split to 1.5766.

### 14.3 On unseen enzymes, ESM-2 carries biochemistry and descriptors do not

Same three-arm decomposition as §13, on the honest split (floor 0.047):

| features | full | blind | shuffled | protein total | **content** | ID alone |
|---|---:|---:|---:|---:|---:|---:|
| handcrafted (423-dim) | 1.6126 | 1.5999 | 1.5958 | −0.0127 | **−0.0169** | +0.0042 |
| **ESM-2 35M (480-dim)** | **1.5766** | 1.6109 | 1.6193 | **+0.0344** | **+0.0427** | −0.0084 |

This is the **mirror image of the random split**, where ESM-2's gain was
+0.1687 identity and +0.0003 content. Here identity is worth nothing (−0.0084)
— there is no lookup table to learn, by construction — and the whole of the
ESM-2 effect is content (+0.0427). The handcrafted descriptors do not merely
fail to transfer, they **hurt** (−0.0169).

**This reverses §13.3.** The claim that "the best unseen-enzyme model ignores
the protein entirely" was measured on the leaky split; on the honest one the
best unseen-enzyme model is the ESM-2 model and it is using biochemistry.

**The caveat that stays attached:** +0.0427 is 0.9× the 0.047 noise floor. The
sign and the decomposition are internally consistent and point the same way,
but the magnitude is at the edge of what one seed can establish. Three seeds
would be needed to call it real, and that is not yet done.

Both arms overfit far worse here than on the random split — the shuffled arm
reaches train 0.198 against val 2.60, a 13× gap — which is the expected
consequence of removing the identity shortcut.

### 14.4 The unused IC50 block: large, and not poolable

`experiments/ic50_feasibility.py` streams the full export on disk
(`data/raw/BindingDB_All_202611_tsv.zip`, 3,247,008 rows) to price the largest
untouched asset in the project. Measured, not cited:

| endpoint | values | usable (seq+SMILES) | proteins |
|---|---:|---:|---:|
| Ki (what we train on) | 622,822 | 622,751 | 3,815 |
| **IC50 (never used)** | **2,223,450** | **2,223,449** | **7,702** |

IC50 covers **5,119 proteins with no Ki data at all**, more than doubling
protein coverage, and needs no download.

But the bridge does not hold. **Km and substrate concentration are both absent
from the export**, so a Cheng–Prusoff conversion is impossible — exactly as
`stage2-ki-bindingdb-plan.md` predicted ("expect absent"). And on the **36,714
(protein, ligand) pairs measured both ways**:

- pKi − pIC50: median **+0.367**, mean +0.492, **sd 1.071**, IQR [0.000, +0.934]
- |offset| ≤ 0.5 for 47.3% of pairs, ≤ 1.0 for 72.6%

**That sd of 1.071 exceeds our entire model RMSE (1.011) and is roughly double
the 0.52–0.63 replicate noise floor.** Pooling IC50 into the Ki target as one
"pX" label would inject more noise than our current total error. The offset is
real and signed, but it is not a constant, so the defensible design is a shared
trunk with an endpoint-specific head and a down-weighted IC50 loss — never
pooling.

---

## 15. Retrieval, and how much of our R² was never chemistry

§12 ranked the learner as the problem. The literature on the published
BindingDB Ki benchmark says something more specific: kNN-DTA tops it, and its
own ablation attributes −0.031 of its −0.036 gain to the **label**-aggregation
arm rather than the representation arm. That is the one kind of method our
§13.1 permutation result does not price at zero, so it was worth building.

### 15.1 Retrieval works, and the predictions were calibrated

`experiments/knn_retrieval.py` retrieves the k nearest **same-protein** training
ligands by Morgan-fingerprint Tanimoto and mixes their labels into the model's
prediction, `y = λ·ŷ + (1−λ)·Σ αᵢyᵢ` with `αᵢ = softmax(−dᵢ²/τ)`. Retrieving
within protein is free here precisely *because* §13.1 showed identity is all our
protein side carries; kNN-DTA needed Smith-Waterman (hundreds of seconds per
target) only because its keys were learned. (Note: their Eq. 2 prints
`exp(s/τ)` with no minus sign while the text calls `s` a distance, which as
written up-weights the farthest neighbour. The kNN-LM convention is used here.)
`(k, τ, λ)` are chosen on validation and reported once on test.

| model | test RMSE | R² | vs tree |
|---|---:|---:|---:|
| net | 1.1029 | +0.4968 | — |
| tree (§12 baseline, reproduced exactly) | 0.9285 | +0.6434 | — |
| blend tree/net (w=0.75) | 0.9151 | +0.6536 | +0.0134 |
| tree + kNN (k=4, τ=0.03, λ=0.7) | 0.8973 | +0.6670 | +0.0312 |
| net + kNN (k=8, τ=0.1, λ=0.4) | 0.9075 | +0.6593 | — |
| **blend + kNN (k=16, τ=0.03, λ=0.7)** | **0.8836** | **+0.6770** | **+0.0449** |

Three independent predictions came out right: the blend was worth +0.0134
against a predicted 0.004–0.010; the final landing point of 0.8836 sits in the
predicted 0.88–0.90 band for a CPU-only model; and the net chose λ=0.4 against
the tree's λ=0.7 — heavier neighbour weight for the model with the worse prior.
Retrieval is worth **+0.1954 to the net**, more than double what ESM-2 bought
it, which is the same lesson again: this task rewards neighbour labels over
better features.

### 15.2 But 96.4% of test rows share a publication with training

`experiments/source_only.py` fits models given **no ligand structure at all**.

| features | n | random split R² | honest split R² |
|---|---:|---:|---:|
| publication overlap with train | — | **96.4%** | 44.9% |
| global train mean | 0 | −0.0046 | −0.0256 |
| protein id only | 2 | +0.2766 | **−0.0880** |
| publication id only | 2 | **+0.3672** | +0.0016 |
| protein + publication + source | 7 | **+0.4852** | **−0.1049** |
| ligand structure only | 1026 | +0.4048 | **+0.1869** |
| ligand + protein id | 1028 | +0.5036 | +0.1469 |
| ligand + protein + publication | 1031 | +0.5669 | +0.0884 |

On the random split, **seven metadata features recover 86% of the full model's
R²** (0.4852/0.5669), publication identity alone comes within 0.04 R² of all
1,026 structural features, and adding publication id to the structural model is
worth +0.072 RMSE — larger than almost any modelling change in this project.
This reproduces Blevins & Quigley (protein-id + author-identity ≈ a
structure-based model) on our data, in RMSE.

On the honest split all of it **inverts**: metadata-only becomes *worse than
predicting the global mean*, and ligand structure alone becomes the best arm.
Adding protein identity to it costs 0.038 and adding publication identity costs
0.092. The signal was a lookup, and separating sequences removes it.

This also reproduces §13.2's nearest-enzyme result (R² −0.217) in cleaner form:
enzyme-level means carry *negative* information about unseen enzymes. The
literature explains why — between-assay spread (0.83) exceeds
within-assay-category spread (0.66), so the stable offset lives at the
**assay/publication** level, not the target level. §13.2 normalised at the wrong
level of aggregation.

*Caveat: the arms above use lighter GBM settings than §12 (400 iters, 63
leaves), so arm 5's 1.0954 is not comparable to §12's 0.9285. Only the
within-table comparisons are valid.*

### 15.3 Is the retrieval gain itself just same-paper lookup? Mostly not

A congeneric series from one paper is a set of near-identical ligands against
one enzyme, so the nearest same-protein neighbour could simply be another
compound from the query's own publication.
`experiments/neighbour_provenance.py` measures it: 28.7% of retrieved
neighbours share the query's publication, 34.6% of queries have none at all,
and only 5.8% have all k from one paper. Same-paper neighbours are both more
similar (Tanimoto 0.592 vs 0.456) and better label predictors (gap 0.775 vs
1.129) — which is confounded, so the comparison has to be made **within**
Tanimoto bands:

| Tanimoto band | n same | n diff | gap same | gap diff | same-paper advantage |
|---|---:|---:|---:|---:|---:|
| [0.0, 0.3) | 1,352 | 15,624 | 1.027 | 1.488 | **+0.461** |
| [0.3, 0.5) | 5,625 | 20,947 | 0.901 | 1.189 | +0.289 |
| [0.5, 0.7) | 11,446 | 21,038 | 0.774 | 0.900 | +0.126 |
| [0.7, 0.9) | 6,374 | 7,880 | 0.638 | 0.706 | +0.068 |
| [0.9, 1.0) | 676 | 361 | 0.616 | 0.669 | **+0.053** |

The advantage decays monotonically with chemical similarity. Retrieval selects
the *nearest* neighbours (median Tanimoto 0.701, the [0.7, 0.9) band), where
the corpus component is only +0.068 — so the +0.0449 is predominantly chemical.
It never reaches zero, which is a real residual shared-conditions effect.

### 15.4 Retrieval is structurally unavailable for an unseen enzyme

Run on the cluster split, **0.0% of test rows have a same-protein neighbour** —
by construction, since that split holds out whole sequences. Every retrieval arm
collapses exactly onto its base model. The +0.0449 is available only when the
target enzyme already has training rows.

For the project's actual objective — a particular enzyme with *few* rows — that
is the applicable regime, and retrieval should help there. It is the zero-row
enzyme where this mechanism has nothing to offer, and where cross-protein
retrieval would have to replace it.

The model ranking also **reverses**:

| | random split | cluster split |
|---|---:|---:|
| tree | **0.9285** | 1.6547 |
| net | 1.1029 | **1.6126** |
| blend | 0.9151 (w=0.75, tree-heavy) | 1.5792 (w=0.40, net-heavy) |

The tree wins by 0.174 when enzymes are seen and loses by 0.042 when they are
not, with the fitted blend weight flipping to match. The tree exploits
identity-shaped structure; the net's smoother function extrapolates.

### 15.5 The honest headline

| split | best model | RMSE | R² |
|---|---|---:|---:|
| random pair-disjoint | blend + kNN retrieval | **0.8836** | **+0.6770** |
| identity-clustered (cold enzyme) | GBM on ligand structure alone | **1.5683** | **+0.1869** |

0.8836 beats the published Random Forest (0.970) and approaches DeepAffinity
(0.840) without a GPU. But §15.2 shows the random-split number is substantially
corpus-assisted, which is an argument for reporting the cold-enzyme number as
the headline — and for reading the published random-split leaderboard, 0.735
included, as partly scoring corpus recall.

---

## 16. What the literature search produced, measured on our own data

Three questions were researched against the measured state of §12–§15:
training strategies that win the published benchmark, model classes that beat a
gradient-boosted tree, and auxiliary-label transfer. Everything below was then
run here. The point of this section is that most of it did **not** work, and the
failures are more informative than the one success.

### 16.1 What worked

| change | effect on test RMSE | predicted |
|---|---:|---|
| kNN label retrieval on the tree | **+0.0312** | −0.018 to −0.022 |
| kNN label retrieval on the net | **+0.1954** | — |
| scalar blend of tree and net | **+0.0134** | 0.004–0.010 |
| all three combined → **0.8836** | **+0.0449** | "0.88–0.90" |
| ESM-2 content on unseen enzymes | +0.0427 | — |

Retrieval was the one large win, and the weak-backbone calibration row from
kNN-DTA's Table 6 predicted its size almost exactly. The blend came in at the
top of its predicted range. Both predictions were made before running.

### 16.2 What failed, having been ranked first

**Collapsing the protein block to a target encoding cost 0.078 RMSE.** The
tabular literature ranks regularized out-of-fold target encoding first for
gradient boosting among twelve strategies, and our §13.1 permutation result says
the 423 protein columns carry only identity, so replacing them with a 1-column
shrunk mean plus a count looked near-lossless. It was not:

| arm | features | test RMSE | R² |
|---|---:|---:|---:|
| baseline, full protein block | 1449 | **0.9285** | **+0.6434** |
| target encoding replaces it | 1028 | 1.0068 | +0.5807 |
| + lr 0.02, 5000 iters | 1028 | 0.9855 | +0.5983 |
| + best of 12 (mf/l2/msl) cells | 1028 | 0.9832 | +0.6001 |

Every one of the fourteen cells lost to the baseline. The slow learning rate and
column subsampling each recovered part of what the encoding gave away
(1.0068 → 0.9832) but never got back to 0.9285.

**The mechanism, and the error in my reasoning.** The permutation test shows the
423 columns carry no *biochemistry*. It does not show they carry no *capacity*:
the tree uses them as a high-dimensional identity code, where 423 columns let it
carve arbitrary subsets of enzymes, while a 1-D shrunk mean forces every enzyme
onto a single ordered axis and makes two enzymes with similar mean pKi but
different structure–activity behaviour indistinguishable. Grinsztajn et al.'s own
finding — that GBTs are barely affected by removing up to half their features
while MLPs are hurt by uninformative ones — should have been read as predicting a
gain for the *net*, not the tree. That test has not been run.

### 16.3 Scaling the protein language model changes nothing

| pLM | params | full | blind | shuffled | **content** | ID alone |
|---|---:|---:|---:|---:|---:|---:|
| ESM-2 35M | 35M | **1.5766** | 1.6109 | 1.6193 | **+0.0427** | −0.0084 |
| ESM-2 650M | 650M | 1.5986 | 1.6167 | 1.6412 | **+0.0426** | −0.0246 |

18.6× the parameters and 17.1 hours of CPU for a change of **0.0001** in the
biochemical-content term, and a *worse* absolute RMSE. Both sit just under the
0.047 floor. Cold-enzyme protein signal is not capacity-limited.

Since both models share the same whole-sequence mean pooling, that is now the
prime suspect: averaging 1,022 residues into one vector discards binding-site
specificity however good the per-residue states are. Testing it needs pooling
applied *inside* the forward pass — `src/encoders.py` stores mean-pooled vectors
only, and per-residue states for 3,732 sequences at 1280 dims would need ~19.5 GB
against 21 GB free.

### 16.4 Ruled out on evidence, not tried

- **Tobit / censored likelihood.** Two independent lines agree against it: a
  pre-registered test on 158 IC50 targets found Tobit worse than treating bounds
  as values by 0.1077 log units, losing on 156 of 158; the paper usually cited in
  favour measures NLL rather than RMSE and gains only above ~35% censoring. We are
  at 13.4%, and §12 priced the whole effect at 0.0089. Keep the bounds as values.
- **Pooling the 2,223,450 IC50 rows into the Ki target.** Our own measurement
  kills it: on 36,714 pairs measured both ways the pKi−pIC50 offset has sd
  **1.071**, larger than our entire model RMSE. Km and substrate concentration are
  absent from the export, so Cheng–Prusoff is impossible. No paper reports a
  measured gain on a Ki test set from adding IC50 data at all.
- **Per-target mean normalisation.** §13.2's −0.217 and §15.2's −0.0880 are both
  consistent with published cold-protein R² being negative, and the offset lives
  at the assay level, not the target level.

### 16.5 The state of the board

| split | best model | RMSE | R² | vs CatPred |
|---|---|---:|---:|---|
| random pair-disjoint | blend + kNN retrieval | **0.8836** | **+0.6770** | ahead of 0.639 |
| identity-clustered | GBM, ligand structure alone | **1.5683** | **+0.1869** | behind 0.409 |

The random-split number now passes CatPred's published in-distribution Ki R², and
beats the published Random Forest (0.970) without a GPU. But the R² comparison is
weak — different corpus (11,929 rows vs our 622,787), unknown test label spread,
unverified split equivalence — and §15.2 shows our random-split figure is
substantially corpus-assisted. The cold-enzyme row is the honest headline, and
there we are 0.222 behind with a generalization drop twice CatPred's.

### 16.6 Open, in rough order of expected value

1. **Binding-site or layer-selected pooling** instead of whole-sequence mean
   pooling — the one encoder choice never varied, and §16.3 makes it the leading
   explanation for the cold-enzyme ceiling.
2. **Cross-protein retrieval**, so the §15.1 mechanism works when the target
   enzyme has zero rows (§15.4 shows within-protein retrieval has 0% coverage
   there). §14.3 says ESM-2 content, not identity, is the signal to retrieve on.
3. **Target encoding on the net**, which is what the literature actually predicts
   a gain for (§16.2).
4. **SQRL relative-difference learning** — measured MLP-on-Morgan MAE 0.94 → 0.67
   on ChEMBL pKi/pEC50 tasks, and measured to *hurt* tree models, so it is a path
   for the net specifically. Transfer is uncertain: those tasks are small and
   single-target.
5. **IC50 as a separate head with a within-assay pairwise ranking loss** (weight
   ~0.3), never pooled — after removing from pretraining all 36,714 pairs that
   appear in the Ki val/test folds, or any measured gain is fake.
6. **A publication-disjoint split**, since §15.2 shows a random split scores
   corpus recall and 96.4% of test rows share a publication with training.

---

## 17. The ceiling, corrected — and where the remaining headroom actually is

This section corrects two numbers this document has been quoting, and the
correction changes what the project should aim at.

### 17.1 The R² 0.84 ceiling was contaminated by duplicate records

`measure_label_noise.py` stores two split-half R² values. The project quoted the
wrong one. Split-half R² is the agreement between two independent halves of the
*same* measurements for a pair, so it is a hard upper bound: no function of
protein and ligand can beat the labels' agreement with themselves.

| estimate | pairs | split-half R² | 95% CI (300 bootstrap) |
|---|---:|---:|---|
| all multi-publication pairs *(previously quoted)* | 21,209 | 0.8348 | [0.8215, 0.8453] |
| **excluding exact duplicates only (≤1e-9)** | 11,441 | **0.6990** | **[0.6825, 0.7164]** |
| excluding agreement ≤0.01 | 9,673 | 0.6571 | [0.6361, 0.6756] |

The top row includes pairs that are **46.1% exact duplicates** and 54.4%
agreeing to within 0.01 pKi — one measurement reached through two references,
which correlates trivially. The bottom row excludes every pair that agrees
closely, which *selects for disagreement* and deflates. The middle row removes
only provable record duplication and keeps every real disagreement, so
**R² ≈ 0.699 is the defensible ceiling.**

The matching noise figure: the "0.52–0.63 replicate floor" quoted throughout is
`pooled_sigma_all_multipub = 0.5132`, contaminated the same way. The genuine
figure in the same file is **0.7599**, and a clean recomputation excluding only
exact duplicates gives **0.6988**, with 24.7% of genuinely remeasured pairs
disagreeing by more than a full log unit.

**The ceiling transfers without a denominator mismatch:** the replicated
subset's consensus label sd is 1.5371 against the random test fold's 1.5548.
And **89.2% of pairs carry only one measurement**, so consensus averaging cannot
de-noise the bulk of the data.

### 17.2 Curating to a quieter stratum does not work in this corpus

The published hope is that same-lab measurements are far tighter than
cross-publication ones. Measured here (`experiments/noise_by_stratum.py`):

| stratum | groups used | pooled σ | > 1 log |
|---|---:|---:|---:|
| within one publication | 158 | **0.9256** | 39.9% |
| within one curation source | 21,980 | 0.7183 | 27.3% |
| across publications | 11,441 | 0.6988 | 24.7% |

Within-publication noise is **worse**, not better. The reason is mundane: when
one paper reports the same pair twice it is usually under deliberately different
conditions, not as a replicate. Only 158 usable groups exist, so this is a weak
estimate — but it gives no support for a low-noise stratum hiding inside
BindingDB.

### 17.3 Where the headroom is

| | current | hard limit at R² 0.699 | headroom |
|---|---:|---:|---:|
| random split RMSE | 0.8836 | **0.8530** | 0.03 |
| cold-enzyme RMSE | 1.5683 | **0.9542** | **0.61** |
| random split, share of achievable signal | **97%** | — | — |
| cold split, share of achievable signal | **27%** | — | — |

Two consequences.

**R² 0.80 is above this dataset's ceiling on both splits**, and 90% of
predictions within 1 log unit needs RMSE 0.608 — past even the ceiling's 0.853.
Neither is reachable by improving the model; both are statements about the
labels.

**The random split is finished.** At 97% of achievable signal, that is why this
session's wins there were worth hundredths (§16.1) and why the target-encoding
and pLM-scaling experiments returned nothing (§16.2, §16.3) — there was almost
nothing left to find.

So the project's target should be restated as **R² ≈ 0.70 on unseen enzymes**,
from today's 0.187. That is the most the data permits, it is 0.61 RMSE of real
headroom, and it would clear CatPred's 0.409 on the comparison that matters
rather than on a metric technicality. Anything beyond 0.70 on either split
requires labels that agree better than BindingDB's — a data-sourcing problem,
not a modelling one.

---

## 18. The accuracy target, settled against the literature and our own measurements

Three research threads ran in parallel on the question "can we reach R² 0.80 on
seen and unseen enzymes". The answer is no, and the reason is now specific
enough to act on. This section records the verdict and the resulting plan.

### 18.1 A near-exact replication of our setup exists

"Beyond Random Splits" (arXiv:2610.03456, 2 Oct 2026, preprint) uses:

| | that paper | this project |
|---|---|---|
| endpoint | Ki only, pKi | Ki only, pKi |
| source | ChEMBL + BindingDB | BindingDB |
| pairs | 718,800 | 622,787 |
| proteins | **3,704** | **3,732** |
| label sd | **1.52** | 1.5548 (random) |
| OOD split | protein cluster, **3-mer Jaccard <= 0.40** | identical criterion |
| protein encoder | frozen `esm2_t12_35M_UR50D` | identical model |

Their protein-OOD test RMSE across 12 architectures (4 ligand representations
x 3 fusion strategies): **1.2263 - 1.4268, mean 1.3538**. On their stated label
sd of 1.52 that is R^2 0.207 mean, 0.349 best. Our cold-cluster result is
R^2 0.187 at RMSE 1.5683.

So our cold number sits at the published 12-architecture mean for this exact
task and split definition. It is not a deficit relative to the field.

Their table also independently reproduces four of our own dead ends: attention
pooling loses to mean pooling in 2 of 4 ligand families on the protein split,
cross-attention wins in only 2 of 4, and a ligand GNN is the worst ligand
encoder on scaffold splits (1.0660 vs ECFP 0.9872).

### 18.2 No published R^2 >= 0.80 on unseen proteins exists, at any scale

| system | data | cold/OOD result | implied R^2 |
|---|---|---|---|
| Beyond Random Splits (12 archs) | 718,800 Ki pairs | RMSE 1.2263-1.4268 | 0.207 mean / 0.349 best |
| CatPred | CatPred-DB Ki 11,929 | R^2 0.409 aggregate OOD | 0.409 |
| Serine-protease PCM, leave-one-target-out | 20,213 pts, 67 targets | R^2 0.42 +- 0.15 | 0.42 |
| Ruby (2026 SOTA) | 5.41M curated + proprietary | zero-shot Pearson 0.59 | <= 0.35 |
| FLOWR.ROOT, leakage-controlled ChEMBL35 | PLABench | Pearson 0.392 | ~0.15 |
| Boltz-2, same | PLABench | Pearson 0.321 | ~0.10 |
| Papyrus DNN, temporal split | 1.24M high-quality | Pearson 0.42 | ~0.18 |
| pQSAR single-assay RF | 18.3M Novartis | median R^2_ext **0.05** | 0.05 |

The published range is **0.05 - 0.42**. Our 0.187 is inside it.

### 18.3 Where the random-split ceiling actually is

Per Section 17 the defensible reproducibility ceiling on our labels is
**R^2 0.699 [0.6825, 0.7164]**. Independent confirmation that this is also the
field's practical ceiling on in-distribution data:

- Papyrus DNN on curated high-quality data: Pearson 0.81 -> **R^2 <= 0.66**
- pQSAR on 18.3M pharma-internal single-assay rows: median R^2_ext **0.53**
  (binding assays 0.55, kinases 0.56)
- Ruby within-series Pearson 0.74 -> **r^2 0.55**
- best BindingDB Ki leaderboard (144,525 pairs): RMSE 0.735, Pearson 0.884

Our 0.677 already matches or exceeds every one of these. Pushing it to 0.80
would require beating the ceiling of the labels themselves.

### 18.4 Why curation cannot raise the ceiling

Ross et al. 2023 decompose experimental pairwise error: total RMSE 0.91
kcal/mol, of which repeatability is only ~0.33. Per single measurement:

| component | sigma (log units) | share of variance |
|---|---|---|
| assay repeatability | 0.170 | ~10% |
| between-assay systematic offset | 0.437 | **~90%** |
| total | 0.469 | 100% |

So the sigma ~0.2 regime quoted in the literature is *same-assay
repeatability*, reachable only by not pooling across assays at all. Curation
that still pools leaves us at sigma 0.47-0.54.

And the volume cost is prohibitive: only **5.0% of ChEMBL Ki data points appear
in more than one assay** (CAPRICHO 2026), so for 95% of our rows the noise is
not even measurable. Flag-based cleaning of the multi-assay Ki pairs retains
361 of 3,611. Landrum & Riniker's maximal-curation Ki subsets are 282 assays /
2,434 compounds, or 9-17 assays / 115-255 compounds after pruning.

Worse, curation shrinks the denominator with the numerator. Landrum & Riniker,
Ki activity-only -> Ki maximal: **MAE improved 0.52 -> 0.47 while R^2 collapsed
0.13 -> -0.33**, because the label spread fell from ~0.70 to ~0.51. This is the
published precedent for our own Section 9 confident-quartile artefact.

### 18.5 Our cold-split number is mostly trivial

Measured on the cluster split (test sd 1.7393):

| arm | features | RMSE | R^2 | share of our best |
|---|---:|---:|---:|---:|
| predict training mean | 0 | 1.7614 | -0.0256 | - |
| molecular weight alone | 1 | 1.6642 | +0.0845 | **45%** |
| six physicochemical descriptors | 6 | 1.6073 | +0.1460 | **78%** |
| Morgan 1024, ligand only (our best cold model) | 1026 | 1.5683 | +0.1869 | 100% |

1024 Morgan bits buy 0.039 RMSE over six trivial numbers - below the 0.047
noise floor. Our cold-enzyme R^2 contains almost no protein generalisation.
Corroboration from the literature: MW alone reaches Pearson 0.436 on ATOM3D
LBA30, and beats Boltz-2 on a low-support target.

### 18.6 Routes that are now closed, with the evidence

| route | status | evidence |
|---|---|---|
| bigger protein language model | **closed** | ours: 35M -> 650M changes cold content term by 0.0001 (Section 16.3) |
| binding-site / pocket-restricted pooling | **closed** | HonestAffinity: Pocket vs whole-sequence on strict no-leak tiers **-0.018 / -0.007 / -0.022** Pearson, using PDBbind's *deposited* pocket files. ESM-2 itself is -0.024/-0.042/-0.064 on the same tiers |
| protein 3D structure | **closed** | PLABench: FLOWR.ROOT shows negligible variance from 3.72 A down to crystal coordinates; NCI recovery rises 35%->73% but total contact counts hit 103.6% of crystal, so models cannot separate driving from compensatory contacts. Several structure-based models fail to beat a sequence-only baseline even on crystal structures |
| attention / cross-attention fusion | **closed** | ours (Section 13) and Beyond Random Splits' 12-cell table independently |
| narrowing to a protein family | **closed** | pQSAR: family-specific models **worse** than all-assay (0.40-0.50 vs 0.54-0.59), authors declined to maintain them |
| curating to a low-noise subset | **closed** | Section 18.4 |
| target-mean encoding | **closed** | ours: +0.078 RMSE, all 14 tuning cells lost (Section 16.2) |
| censored / Tobit loss for IC50 | **closed** | ours: 0.0089 effect (Section 11) |
| relative / pairwise (delta-delta) learning | **closed for absolute values** | PADRE's separability theorem: for f(x_i,x_j) = g(x_i) - g(x_j), the averaged absolute reconstruction collapses algebraically to g(x) - b, an ordinary absolute model plus one global constant. Per-assay offsets do not cancel. Non-separable forms gain ~9% MAE at n=50-200, never shown on protein-ligand data. In SQRL's own tables the best absolute number is a plain Random Forest, and SQRL makes RF and XGBoost *worse* |
| Boltz-2 fine-tuning | **closed on cost and construction** | its wins require labels for the target being predicted, so cannot address a cold enzyme; trunk precompute over 120k rows is ~1,500 L4-GPU-hours (~$660) |

### 18.7 Revised targets

R^2 0.80 is dropped on both splits: above the label ceiling on the random
split, and never achieved by anyone on a cold-protein split.

| split | current | target | basis |
|---|---:|---:|---|
| random pair-disjoint | R^2 0.677 / RMSE 0.8836 | **R^2 0.699** / RMSE 0.854 | the measured reproducibility ceiling, Section 17 |
| identity-clustered (cold) | RMSE 1.5683 / R^2 0.187 | **RMSE < 1.2263** | the best published cell on our exact split criterion |
| cold, ranking | not yet measured | **within-target Spearman > 0.61** | Ruby's zero-shot mean, the metric the 2026 field reports |
| cold, honesty gate | descriptors reach 78% | **beat six descriptors by > 0.047** using protein information | our own noise floor |

Reporting rules adopted, both with published backing: RMSE is primary and the
test label sd is printed beside every R^2 (MoleculeACE declined R^2 outright
for this reason); the test-to-train nearest-neighbour ligand similarity is
reported with every metric (pQSAR measured 0.62 for random splits vs 0.34 for
realistic ones and calls metrics on the former "unreliable").

### 18.8 The plan

Build a STORM-style multi-endpoint fingerprint ensemble (arXiv:2611.23777).
It is the only 2026 result reachable on this hardware: ~20M parameters, no
PLM, no structure, no pretrained weights, measured at **under 30 min on one L4
and 2 h 04 min on a laptop CPU**, and it beats Boltz-2 - a 515M-parameter model
trained on 128 A100s - by +0.052 within-assay Pearson on a ChEMBL time split
(95% CI [+0.036, +0.069], Holm p = 0.0029).

1. **Use the 2.2M IC50 rows with a 4-dimensional endpoint encoding**, not as
   pooled labels. Section 14.4 ruled out naive pooling (offset sd 1.071 exceeds
   our model error); the endpoint code plus Boltz-2's **within-assay
   pairwise-difference Huber loss, weighted above the absolute term**, is the
   published mechanism that makes it safe - the Cheng-Prusoff correction term
   cancels within an assay. This replaces the Tobit idea.
2. **Nine ligand fingerprint families**, one RDKit call each, one MLP per
   family (384-384-192-1, ~1.2M params). Measured worth +0.0411 Pearson.
   Representation diversity is the lever, not representation size.
3. **Protein block = hashed accession ID + GO + InterPro annotations**, worth
   +0.0619 over matched ligand-only. Note the distinction from Section 16.2's
   failure: this is an identity hash plus functional annotation, not a target
   label mean. For unseen sequences, borrow the donor hash of the best MMseqs2
   hit by bitscore/identity/coverage.
4. **Stack prediction smoothing on the existing kNN retrieval** (Section 15.1),
   not in place of it: 3-pass smoothing over a within-assay similarity graph,
   worth +0.0038 [+0.0020, +0.0059].
5. **Ensemble per protein family.** PLABench documents "substantial inter-model
   complementarity obscured by aggregate metrics" and its ensemble beats every
   single model on several families (0.559 vs 0.492 best-single on Family A
   GPCRs). We already hold two complementary models.

Budget: the whole build is CPU-only. The one worthwhile GPU spend is ~$26 -
one ESM-2 650M residue-embedding pass (~$3, ~5 GB), Pseq2Sites binding sites
(1.07 s/protein, ~70 CPU-min, free), three pooling heads to close out 18.6's
second row in our own metric (~$12), and 50 ensemble training runs for a
hyperparameter sweep (~$11). Everything reachable from here is under $50; the
$5,000+ tier is pretraining a co-folding foundation model, which is pointless
for us.

### 18.9 Corrections to earlier claims in this document

- TabPFN is **not** GPU-gated. It runs on CPU, capped at 5,000 samples
  (overridable, slow); the weights are non-commercially licensed and the code
  is Apache-2.0. The earlier claim was wrong on the gating, right on the licence.
- The sigma ~0.20 same-lab figure is **not** measured by Lo-Hi, which cites it,
  and does **not** appear in Kalliokoski 2013 as a dataset-wide estimate - that
  paper reports sigma 0.22 and 0.17 for two individual control compounds in two
  in-house PDE assays. The figure survives from Kramer 2016 (AstraZeneca whole
  database, 0.21-0.26) and Ross 2023 (350 compounds x 15 assays, 0.168).
- The "Extended Vina 0.652 vs Vina 0.591" comparison reported earlier is
  withdrawn: ten targeted searches found no such paper, and the numbers appear
  to belong to two unrelated works.

### 18.10 Within-target ranking and the structural leakage diagnostic (random split)

Measured with the two reporting rules adopted in 18.7. Test label sd 1.5548,
244 targets with >= 10 test rows covering 8,870 of 11,857 test rows.

| model | RMSE | R^2 | within-target rho (mean) | (median) |
|---|---:|---:|---:|---:|
| tree | 0.9285 | +0.6434 | +0.650 | +0.679 |
| net | 1.1029 | +0.4968 | +0.561 | +0.589 |
| blend tree/net (w=0.75) | 0.9151 | +0.6536 | +0.667 | +0.694 |
| tree + kNN | 0.8973 | +0.6670 | +0.676 | +0.705 |
| net + kNN | 0.9075 | +0.6593 | +0.680 | +0.706 |
| **blend + kNN** | **0.8836** | **+0.6770** | **+0.693** | **+0.725** |

The ranking under within-target Spearman is identical to the ranking under
RMSE, and retrieval improves both. That matters: Spearman has no denominator to
inflate, so the retrieval gain of Section 15.1 is confirmed in a metric immune
to the trap of Sections 9 and 18.4.

**The leakage diagnostic is worse than expected.** Test-to-train nearest
ligand Tanimoto on the random split: **median 0.808**, with **34.7% of test
rows at >= 0.90** and 98.3% at >= 0.40.

pQSAR measured 0.62 for random held-out splits against 0.34 for realistic
ones, and wrote that "metrics based on this test set would be unreliable for
estimating the accuracy of the models in most real drug discovery scenarios."
Our random split sits at 0.808 - materially leakier than the regime that
paper already rejects, and better than a third of its test rows have a
near-duplicate in training.

This is an independent, purely structural confirmation of Section 15.2, which
reached the same conclusion from publication overlap (96.4%). The random-split
R^2 of 0.677 is measured in a regime the literature considers uninformative
about real-world accuracy. It should not be presented as this project's
headline number, and the CatPred in-distribution comparison should be dropped
rather than defended.

### 18.11 Cold-split baseline in both metrics, and a second leakage finding

Full identity-clustered test fold, test label sd 1.7393, 250 targets with >= 10
test rows covering 10,417 rows.

| model | RMSE | R^2 | within-target rho (mean) | (median) |
|---|---:|---:|---:|---:|
| tree | 1.6547 | +0.0949 | +0.154 | +0.176 |
| net | 1.6126 | +0.1404 | +0.202 | +0.210 |
| **blend tree/net (w=0.40)** | **1.5792** | **+0.1757** | **+0.212** | **+0.230** |
| any + kNN retrieval | collapses to base | - | - | - |

Every retrieval arm selected lambda = 0 on validation, i.e. it switched itself
off. That is Section 15.4 confirmed by hyperparameter search rather than by
inspection: with 0.0% of test rows having a same-protein training neighbour,
there is nothing to retrieve.

Note the ordering against Section 18.5: ligand-only Morgan scored 1.5683,
slightly BETTER than this blend's 1.5792. Adding the protein channel to a cold
enzyme still costs accuracy.

**The cold split is protein-honest but ligand-leaky.** Test-to-train nearest
ligand Tanimoto, now measured on both splits:

| split | median | >= 0.90 | >= 0.40 |
|---|---:|---:|---:|
| random pair-disjoint | 0.808 | 34.7% | 98.3% |
| identity-clustered (cold) | **0.565** | **22.9%** | 69.4% |

pQSAR's realistic reference is 0.34 and its random-split reference 0.62. So our
cold split sits between the two: the enzymes are genuinely unseen, but 22.9% of
test rows still have a near-duplicate ligand in training, on a different
protein. That is not leakage against the unseen-ENZYME claim, and it does not
affect the protein-channel ablations, but it does mean the ligand channel faces
an easier problem here than in a novel-chemistry setting, and any cold number
we report should be read with it.

### 18.12 Annotation transfer across the sequence split (the feasibility check)

GO and InterPro resolved for 8,213 of 8,434 accessions (97.4%); 99.7% carry at
least one GO term, median 13 per protein; 14,701 distinct GO terms and 9,774
distinct InterPro entries overall.

The question that decides whether the annotation channel can work at all is
whether held-out proteins share annotations with training proteins, given that
the split caps cross-fold sequence similarity at 3-mer Jaccard 0.3981:

| | median share of a test protein's terms seen in TRAIN | zero overlap | >= 50% overlap |
|---|---:|---:|---:|
| GO | **85.4%** | 1.0% | 95.2% |
| InterPro | **80.0%** | 10.7% | 77.0% |

So functional annotation transfers across a split that sequence identity does
not. This is the mechanism the plan rests on, and it is also a candidate
explanation for Section 16.3's null: a PLM can only read the sequence, and the
sequence is precisely what the split makes uninformative.

Not label leakage: GO and InterPro are independently curated facts about
function, not derived from any Ki measurement, and the vocabulary is built from
the training fold alone, so a term appearing only in held-out proteins is
dropped. Exact multi-hot replaces STORM's hashing here because the training
fold carries only 4,729 GO terms and 1,548 InterPro entries, where hashing to
2,048 buckets would force collisions for no benefit.

Whether any of this converts into accuracy is the ablation now running: STORM's
five protein configs (all / GO-only / InterPro-only / ID-only / target-blind),
where `blind` trained on Ki alone reproduces our ligand-only baseline on
identical test rows.

### 18.13 The STORM-style model, measured: every protein channel hurts

Built `experiments/multiendpoint_ensemble.py` to the STORM recipe (shared
384-384-192 head, 4-d endpoint code, within-(assay, endpoint) pairwise-difference
loss at weight 2.0, exact multi-hot GO/InterPro from a train-fold-only vocabulary)
and ran the protein-channel ablation on the cold cluster split.

Train pool is leakage-safe by construction: train rows come from train-fold
proteins across all four endpoints; val and test are **Ki only**. Test is
55,426 rows, label sd 1.7008, 487 targets with >=10 non-constant test rows.
98.2% of test rows have annotations. Train-fold vocabulary is 5,690 GO and
2,194 InterPro on the full pool; the 300,000-row first pass below subsamples
rows, so it sees fewer train proteins and builds a smaller vocabulary
(5,506 GO, 2,015 InterPro). Runs are deterministic given the seed: the
eight-family run reproduces seed 0's `blind` validation curve exactly.

**First pass, 300,000 train rows, single seed** — the result that looked good:

| arm | dims | RMSE | R2 | vs blind |
|---|---:|---:|---:|---:|
| `morgan\|blind` | 1 | 1.6124 | +0.1013 | — |
| `morgan\|go` | 5,506 | 1.6017 | +0.1132 | +0.0107 |
| `morgan\|interpro` | 2,015 | 1.6132 | +0.1005 | -0.0008 |
| `morgan\|all` | 7,649 | 1.5564 | +0.1626 | **+0.0560** |
| `morgan\|id` | 128 | 1.5821 | +0.1347 | +0.0303 |
| ensemble of 4 | — | 1.5283 | +0.1926 | +0.0841 |

`all` cleared the 0.047 noise floor and was superadditive over its parts, which
is not a shape a real effect usually has. Ruled out the obvious mechanism first:
only **8 of 938 test sequences (0.9%)** and **154 of 55,426 rows (0.3%)** share a
UniProt accession with a train-fold sequence, so the 128-bit ID block is not an
identity channel. Then ran three seeds on the full 1,157,609-row pool.

**Three seeds, full data — the first pass does not replicate, and the sign flips:**

| arm | mean RMSE | sd | range | vs blind |
|---|---:|---:|---|---:|
| `morgan\|blind` | **1.5716** | 0.0094 | [1.5624, 1.5812] | — |
| `morgan\|go` | 1.6350 | 0.0210 | [1.6170, 1.6581] | **-0.0634** (clears floor) |
| `morgan\|id` | 1.6247 | 0.0122 | [1.6115, 1.6357] | **-0.0531** (clears floor) |
| `morgan\|all` | 1.6000 | 0.0391 | [1.5556, 1.6289] | -0.0284 (inside floor) |
| ensemble of 4 | 1.5521 | 0.0142 | [1.5358, 1.5607] | +0.0195 (inside floor) |

**`blind` is the best single arm.** GO-only and ID-only are each worse than
no protein channel at all by more than the noise floor, in the negative
direction, on every seed. `all`'s +0.0560 was single-seed variance: that arm has
sd 0.0391, four times `blind`'s, so it is also the least stable of the four.

This retracts §18.12's hypothesis. Annotation *transfer* is real — GO terms
overlap train-fold proteins at 85.4% median across a split that sequence
identity does not cross — but transferable annotation is not **predictive**
annotation. An enzyme's GO terms say what reaction it catalyses; they do not
say how tightly it binds an arbitrary small molecule, and supplying 5,506
sparse columns of them to a 20M-parameter net on 1.16M rows costs more in
added variance than it returns in signal.

It also puts §18.11 on a firmer footing. There, ligand-only Morgan (1.5683) was
slightly better than the tree/net protein blend (1.5792) and every retrieval arm
selected lambda=0. Three different protein channels — handcrafted descriptors
(§14.3), ESM-2 at two scales (§16.3), and now curated functional annotation —
all fail to beat target-blind on an unseen enzyme. That is now the most
replicated finding in this document.

**Multi-endpoint volume, measured twice.** At matched 300,000 rows the auxiliary
endpoints add nothing (Ki-only 1.6068 vs mixed 1.6124, inside floor). At full
volume, 1,157,609 mixed rows beat 437,883 Ki-only rows by +0.0171 on `blind` and
+0.0132 on the ensemble — both inside the floor, both positive. So 2.6x the data
buys roughly 0.015 RMSE. The pairwise loss is doing its job (the mix does not
*hurt*, which it would if endpoint offsets were leaking into absolute
predictions), but mixed-endpoint pooling is not a route to the target.

**What the ensemble gain actually was.** +0.0841 over `blind` in the first pass
shrinks to +0.0195 over `blind` across three seeds, because most of that
headline number was `blind` being unusually weak on one seed at 300k rows.
Averaging four arms that differ only in a protein channel now shown to be noise
is close to averaging four runs of the same model. The honest ensemble test is
over arms that differ in **ligand** representation, which is where every
measurement in this document says the signal lives.

### 18.14 The target-blind ceiling, and what it says about where the error is

Three protein channels now fail on an unseen enzyme (§14.3 descriptors, §16.3
ESM-2 at two scales, §18.13 GO/InterPro), and `blind` is the best single arm.
So the operative model is **target-blind**: it maps ligand -> pKi and cannot
condition on which enzyme it is asked about. The obvious worry is that this is
itself the ceiling — that without protein information, R2 0.6 is unreachable by
construction. That is measurable, so it was measured rather than assumed.

A target-blind model's best possible output for a given ligand is one number. If
the same ligand is measured against several test enzymes with different pKi, the
spread is irreducible for **any** target-blind model. Bound it with an oracle
allowed to see test labels, predicting each ligand's own mean — the same
construction as the split-half label ceiling in §17.

On the cold cluster split, 6,040 of 38,296 test ligands (15.8%) are measured
against >=2 test enzymes, giving 14,427 (ligand, enzyme) pairs after collapsing
replicates, label sd 1.5930:

| predictor | RMSE | R2 |
|---|---:|---:|
| **oracle target-blind ceiling** | **0.8005** | **+0.7475** |
| our 4-arm ensemble (seed 1) | 1.4557 | +0.1649 |
| `morgan\|blind` (seed 1) | 1.5242 | +0.0845 |

**Only 25% of cold-split test variance is target-driven.** The other 75% is
ligand-driven and in principle reachable with no protein information at all.
Selectivity is real but is a minority of the variance: median per-ligand range
across test enzymes is 0.870 log units, 45.3% exceed 1 log unit, 21.8% exceed 2.

So target-blindness is not *inherently* what limits us: being unable to tell
enzymes apart costs at most 25% of the variance on this subset.

**But this bound is not an achievability claim, and an earlier draft of this
section wrongly treated it as one.** The oracle is handed each ligand's mean
*over its test enzymes*. No model can know that. The reachable analogue is the
ligand's mean over its **train** enzymes, and the two are far apart:

| target-blind predictor | full-test RMSE | R2 |
|---|---:|---:|
| ligand's own TEST mean (oracle, unknowable) | 0.5371 | +0.9003 |
| ligand's TRAIN mean (perfect memory, reachable) | 1.6602 | +0.0472 |

For the 12,852 ligands with Ki data on both sides, a ligand's train-enzyme mean
predicts its test-enzyme mean at Pearson r 0.591 (r2 0.349), rising to r 0.757
only for the 62 ligands with >=10 observations each side. So perfect ligand
*memory* is worth little by itself; the rest has to come from structure
generalising to enzymes the ligand was never measured against, which is the
hard problem rather than a shortcut around it.

**What the 64% overlap does and does not mean.** 64.2% of these test ligands
(68.2% of pairs) appear verbatim in the train fold, but what exists in training
is that ligand's affinity against *different* enzymes, not the quantity the
oracle uses:

| stratum | pairs | sd | oracle | ours | gap |
|---|---:|---:|---:|---:|---:|
| ligand IS in train fold | 9,841 | 1.5347 | 0.8780 (R2 +0.673) | 1.4233 (R2 +0.140) | 0.545 |
| ligand is novel | 4,586 | 1.6490 | 0.6015 (R2 +0.867) | 1.5229 (R2 +0.147) | 0.922 |

On ligands it has already trained on, measured against enzymes it has not, the
model reaches R2 0.140 where a target-blind predictor *with oracle knowledge*
could reach 0.673. Read carefully, that gap is not evidence of a learning
failure — most of it is the unknowable part above. The measurement that does
show underfitting is narrower and comes below: for well-observed ligands a
plain shrunk mean beats the network outright.

#### The cross-protein ligand prior

§15.4 found within-protein retrieval switches itself off on the cold split
(every arm selected lambda=0), correctly, since an unseen enzyme has no
same-protein neighbours. But that is only one kind of retrieval. Affinity has a
compound-intrinsic component — size, lipophilicity, general promiscuity — that
transfers across enzymes, and the decomposition above says that component is
most of the variance. **Cross-protein** ligand retrieval was never tested.

Predict a test ligand as its mean pKi over **train-fold enzymes only**, shrunk
toward the global mean by evidence count:

    prior(l) = (n_l * mean_l + k * global) / (n_l + k)

`k` is fitted by splitting the train fold's 1,482 proteins in half, building the
prior on half A and scoring on half B — no val or test fold involved, so it
costs nothing a later blend weight needs. `k* = 1`.

| predictor | test RMSE | R2 |
|---|---:|---:|
| raw prior (k=0) | 1.6602 | +0.0472 |
| **shrunk prior (k=1), no model at all** | **1.6021** | **+0.1127** |
| `morgan\|blind`, 20M params, 1.16M rows | 1.5716 (3-seed mean) | +0.1458 |

A one-number-per-ligand lookup table nearly matches the network. Broken down by
how often the ligand appears in training (seed 1 ensemble as the comparison):

| train observations of that ligand | rows | bare prior | model | prior better by |
|---|---:|---:|---:|---:|
| 1 | 9,018 | 1.6031 | 1.4110 | -0.192 |
| 2-3 | 6,831 | 1.5443 | 1.4477 | -0.097 |
| 4-9 | 3,576 | 1.4621 | 1.4291 | -0.033 |
| **10+** | 3,036 | **1.3563** | 1.4104 | **+0.054** |

For well-observed ligands a plain shrunk mean **beats** the network. The model is
underfitting ligand identity while spending capacity on a protein channel that
§18.13 shows is noise.

**Blending, with the weight chosen off the reported rows.** An earlier w=0.30
was picked by minimising test RMSE, which is a leak. Redone by splitting the
test fold's 938 proteins in half, choosing `w` on one half and reporting on the
other, then swapping and pooling:

| seed | model alone | + ligand prior | w | gain |
|---|---:|---:|---:|---:|
| 0 | 1.5607 | 1.5224 (R2 +0.1988) | 0.40 / 0.43 | +0.0383 |
| 1 | 1.5358 | **1.5037 (R2 +0.2183)** | 0.33 / 0.40 | +0.0320 |
| 2 | 1.5599 | 1.5216 (R2 +0.1997) | 0.38 / 0.43 | +0.0384 |

Mean gain **+0.0362, sd 0.0036**. Below the 0.047 noise floor in magnitude, but
the floor governs comparisons between independently trained models; this is a
paired comparison on identical predictions and it replicates at sd 0.0036 with
stable selected weights. Best cold-split result to date: **1.5037, R2 +0.2183**.

The Ki-only prior beats a prior built from all four endpoints (1.6021 vs 1.6786
raw), which is the same endpoint-offset effect as §18.13 and further evidence
the pairwise loss is not fully removing it from pooled absolute values.

**One property of the split this exposes.** The prior works partly because the
cold-protein split holds out enzymes, not ligands: 64.2% exact ligand overlap,
on top of §18.11's median nearest-neighbour Tanimoto of 0.565. This is
legitimate under a held-out-enzyme benchmark, and CatPred's held-out-sequence
split shares the property, but our cold-split numbers are not cold in the
ligand dimension and should not be described as fully out-of-distribution.

### 18.15 The signal we had been measuring past: the enzyme's affinity level

Decomposing the cold-split test rows three ways turned up something the whole
protein-channel investigation had walked around. Alongside the two ligand-side
oracles, score a **per-enzyme** oracle that knows only each test enzyme's own
mean pKi and nothing whatever about the ligand:

| oracle | RMSE | R2 |
|---|---:|---:|
| ligand's own test mean | 0.5371 | +0.9003 |
| **enzyme's own test mean** | **1.2764** | **+0.4368** |
| our best model (§18.14) | 1.5037 | +0.2183 |

**Knowing nothing but which enzyme it is, and how potent its ligands typically
are, beats everything we have built.** This is the largest single signal
measured anywhere in this document, and it is precisely what a target-blind
model cannot express — so §18.13's conclusion that `blind` is the best arm was
correct about our *implementations* while being badly misleading about the
*information*.

Why every protein channel failed is now legible. §18.13 handed a net 5,690
sparse GO columns and asked it to predict individual pKi values while
simultaneously fitting ligand structure from 2,048 fingerprint bits. The signal
those columns carry is one-dimensional. Asked as its own regression, it is
learnable (`experiments/enzyme_level.py`, 1,005 train-fold enzymes with >=5 Ki
rows, enzyme-mean sd 1.3971):

| features | unseen-enzyme mean pKi RMSE | R2 |
|---|---:|---:|
| global train mean | 1.4845 | -0.0466 |
| amino-acid composition + length only | 1.4888 | -0.0528 |
| **ridge on GO + InterPro, alpha=10** | **1.3220** | **+0.1699** |
| ridge on annotations + AA composition | 1.3276 | +0.1628 |
| GBM on SVD(annotations, 128) + AA comp | 1.3236 | +0.1679 |

Composition alone is worthless, so the signal is functional annotation and not
sequence length or residue frequency. Three model classes agree within 0.006.

#### The leakage trap this sits on, and how it was closed

A train-fold enzyme's mean is known exactly; an unseen enzyme's is not known at
all. Feed the exact mean for train rows and a prediction for test rows and the
net learns to trust a feature that is reliable in training and noisy at test —
which is exactly how target encoding cost 0.078 RMSE in §12. So every row gets
a *prediction* from a model that never saw its own enzyme.

The first attempt used a plain random K-fold over the 1,005 fitting enzymes and
reported out-of-fold R2 **+0.3272** — nearly double the 0.1699 available on
genuinely held-out clusters. The fold assignment was the bug: homologues landed
in different folds, so the out-of-fold feature was measured under easier
conditions than the test-side feature would ever see. Recomputing 3-mer Jaccard
single-linkage clusters at the split's own 0.40 threshold (1,005 enzymes ->
574 clusters) and switching to `GroupKFold` gives out-of-fold R2 **+0.1772**,
which now matches the held-out-cluster 0.1699 to within 0.008. Train-side and
test-side features are the same quality by construction.

Two further guards: `n_obs` is **not** fed as a feature, because for a test
enzyme it counts test-fold rows and would make the model transductive; and
ridge predictions are clipped to the observed enzyme-mean range (0 clipped in
practice). `alpha` is selected inside the fitting pool, not on test enzymes —
the isolation study above picked 10 by looking at test, and the honest in-pool
selection happens to agree, but only the second is usable.

#### What this predicts

Projected naively, the enzyme-level feature should carry about
`0.177 x 0.437 ~ 0.077` of row variance if orthogonal to the ligand signal,
putting a landing zone near R2 0.29. **Measured, it is worth much less than
that.** Scoring the raw scalars on cold-split test rows:

| signal | RMSE | R2 | corr with label |
|---|---:|---:|---:|
| enzyme level alone | 1.6846 | +0.0190 | +0.231 |
| ligand prior alone | 1.6021 | +0.1127 | +0.345 |
| 4-arm model alone | 1.5358 | +0.1847 | +0.475 |

The two scalars are nearly orthogonal to each other (r 0.179), so that was not
the problem. The problem is that the model already contains the level: they
correlate at r 0.403. Least-squares combinations, fitted on one
protein-disjoint half of the test fold and scored on the other:

| combination | RMSE | R2 |
|---|---:|---:|
| level + prior | 1.5746 | +0.1429 |
| level + model | 1.4975 | +0.2248 |
| prior + model | 1.4770 | +0.2459 |
| **all three** | 1.4772 | **+0.2457** |

Adding the enzyme level on top of prior + model changes nothing (0.2459 ->
0.2457). This is a weaker test than feeding the scalar to the network, which
can interact it with ligand structure in ways a linear fit cannot, so the
feature is still worth running — but the linear evidence says not to expect
0.29 from it, and the projection above should be read as superseded.

Both scalars remain distilled versions of channels that failed when handed over
raw: one number each instead of thousands of sparse columns.

### 18.16 The enzyme level is not noise-limited, and that revises the verdict

Two corrections first.

**"Predicted from sequence alone" was the wrong description.** §18.15's R2
+0.170 comes from GO and InterPro annotations plus amino-acid composition.
Structure was not in it, and no result in this document tests structure against
the enzyme-level target. The published negatives on structure (PLABench's
crystal-versus-3.72A comparison, HonestAffinity's pocket tiers) and our own
§18.6 pocket-pooling result all concern predicting individual pKi values, which
is a different question.

**The UniProt HTTP 400 diagnosis in §18.12 was incomplete.** Malformed
space-separated accessions do break a batch, but there is also a hard server
limit, which the error body states plainly: *"Too many OR conditions in query.
Maximum allowed is 100."* Any batch above 100 fails regardless of input
hygiene. Verified by bisection: n=5/25/60/90 succeed, n=120 returns 400. Both
fetch scripts defaulted to 120 and now default to 90, so a rerun does not
silently return nothing.

**What structure this project actually holds:** 226 verified PDB files with 223
physics descriptor sets, and every one of them is a carbonic anhydrase isoform
from the PLBD work (78 CA II, 41 CA XII, 20 CA XIII, 20 CA IX, ...). Against
3,404 Ki enzymes that is 6.6% coverage concentrated in what the split would
treat as one or two clusters. Structure here is not an unused asset; it would
have to be acquired.

#### Whether it is worth acquiring

The question is whether R2 +0.170 is near a ceiling. The enzyme-level target is
itself an estimate, so measure its reliability by split-half — each enzyme's Ki
rows split in two, correlate the halves' means, correct by Spearman-Brown
(1,299 enzymes with >=10 Ki rows):

| enzyme's Ki rows | enzymes | split-half r | full-mean reliability |
|---|---:|---:|---:|
| 10-19 | 299 | 0.9270 | 0.9621 |
| 20-49 | 332 | 0.9582 | 0.9786 |
| 50-199 | 334 | 0.9786 | 0.9892 |
| 200+ | 334 | 0.9925 | 0.9963 |
| **all** | **1,299** | **0.9580** | **0.9785** |

**The enzyme mean is very nearly noise-free: reliability 0.9785, so the ceiling
for predicting it is R2 ~0.98 and annotations reach 0.170. Headroom +0.81.**

This reframes every protein-channel failure in this document. They do not show
that enzyme identity is unpredictable or that the protein channel is
information-poor. They show that the channel was pointed at the wrong target:
asked to predict individual pKi values, where ligand variation dominates and
the enzyme contribution is swamped. The enzyme's affinity level is a clean,
almost noise-free quantity, worth R2 +0.4368 as an oracle on test rows, and we
capture 17% of it.

So the structure test is justified — not by analogy with the published pKi
results, which do not apply, but because the target has 0.81 of headroom and
pocket geometry is the obvious candidate for what GO terms cannot express.
Pocket volume, buriedness and apolar fraction plausibly set how potent an
enzyme's ligands can get; a GO term saying "carbonic anhydrase activity" does
not.

#### Revised arithmetic for the target

Row-level R2 contributed by the enzyme channel is roughly
`(enzyme-level R2) x 0.4368`:

| enzyme level reached | row R2 from that channel | plus ligand side (~0.20) |
|---|---:|---:|
| 0.177 (annotations today) | 0.077 | ~0.22 observed |
| 0.40 | 0.175 | ~0.35 |
| 0.60 | 0.262 | ~0.42 |
| 0.90 | 0.393 | ~0.55 |

This supersedes the flat statement in §18.9 that R2 0.6 is unreachable. It is
unreachable **through the ligand side**, which is where all our effort has
gone, and reaching it needs the enzyme level predicted at ~0.9 — just under the
reliability ceiling, so not forbidden but not demonstrated by anyone. The
0.35-0.45 band, which would match or pass CatPred's 0.409, needs enzyme level
at 0.40-0.60. That is the first version of this target that has a measured
mechanism behind it rather than a hope.

### 18.17 ESM-2 works on the enzyme-level target, and what structure would cost

The ESM-2 caches from §14.3/§16.3 were already on disk
(`embeddings/esm2_35M/protein.npy` 3,732x480, `esm2_650M` 3,732x1280, 100%
coverage of these enzymes). There they were asked to predict individual pKi
values and effectively failed. Asked the §18.16 question instead — an unseen
enzyme's mean affinity level, 1,005 train enzymes in 574 clusters, 619 test
enzymes, mean sd 1.4510, ridge with alpha chosen on cluster-aware folds:

| features | oof R2 | test R2 | test RMSE |
|---|---:|---:|---:|
| predict global train mean | — | -0.0466 | 1.4845 |
| GO + InterPro | +0.1772 | +0.1699 | 1.3220 |
| ESM-2 35M | +0.1705 | +0.1845 | 1.3103 |
| ESM-2 650M | +0.1579 | +0.2278 | 1.2751 |
| **GO+InterPro + ESM-2 35M** | **+0.1911** | **+0.2058** | 1.2931 |
| GO+InterPro + ESM-2 650M | +0.1773 | +0.2190 | 1.2823 |

619 test enzymes is a small sample, so bootstrap it (2,000 replicates, paired):

| vs GO+InterPro | mean diff | 95% CI | |
|---|---:|---|---|
| ESM-2 35M | +0.0141 | [-0.0619, +0.0865] | includes 0 |
| ESM-2 650M | +0.0566 | [-0.0146, +0.1230] | includes 0 |
| **GO+InterPro + ESM-2 35M** | **+0.0358** | **[+0.0091, +0.0604]** | **excludes 0** |

So the eye-catching cell is not the real one. **ESM-2 650M's apparent jump to
0.2278 is within noise**; the effect that survives is adding ESM-2 35M *to*
annotations, +0.0358 with a CI excluding zero — and that is also what
out-of-fold selection picks, so no selection-on-test is needed to claim it.
Enzyme level therefore goes 0.170 -> 0.204.

**This is still the sharpest contrast in the document.** §16.3 scaled the PLM
18.6x and moved the cold pKi content term by 0.0001, from +0.0427 to +0.0426.
The same cached vectors carry a measurable, CI-backed contribution to the
enzyme-level target. The representation was never the problem; the target was.

**In row terms the lever is small.** By §18.16's arithmetic, level 0.204 gives
`0.204 x 0.4368 ~ 0.089` of row variance against 0.077 at level 0.177 — about
+0.012 row R2. Reaching the 0.35-0.45 band needs level 0.40-0.60, two to three
times anything measured here.

#### Structure: available, but it is not all new information

Probed availability by UniProt cross-reference rather than by downloading
(`experiments/fetch_structure_xrefs.py`; 8,213 accessions resolved):

| | count | share |
|---|---:|---:|
| >=1 experimental PDB entry | 4,822 | 58.7% |
| AlphaFold DB model | 8,036 | 97.8% |
| median PDB entries where present | 7 | |

Of the 2,133 accessions behind the 2,248 enzymes with >=5 Ki rows, **2,125
(99.6%) have an AlphaFold model**. So structure is obtainable for essentially
every enzyme that matters here.

What this project holds today is not: 226 verified PDB files, all carbonic
anhydrase isoforms from the PLBD work. And no structural tooling is installed —
no Biopython, gemmi, freesasa or MDAnalysis, and no `fpocket` on PATH — so
pocket descriptors would have to be built, not just computed.

One distinction worth keeping straight before spending on this. **An AlphaFold
model is predicted from sequence**, so pocket descriptors derived from it are a
deterministic function of the sequence and add no information a perfect
sequence model could not extract. They can still help in practice, and §13.4's
standing hypothesis says exactly why: whole-sequence mean pooling averages
1,022 residues into one vector and destroys binding-site specificity, so making
pocket geometry explicit recovers something the pooled embedding buried. That
is a representation argument, not an information argument. **Experimental PDB
structures are different — they are measurements**, and at 58.7% coverage with
a median of 7 entries each they carry genuinely new information, at the cost of
heterogeneous constructs, bound ligands and multi-chain assemblies to resolve.

### 18.18 Acquiring structure, and calibrating a pocket detector against ligands

Route chosen: experimental entry where one exists, AlphaFold model otherwise.
Scope is the 2,133 accessions behind the 2,248 enzymes with >=5 Ki rows.

**Coverage, corrected.** §18.17 reported 99.6% AlphaFold coverage of these
accessions. That used a loose `len > 2` test on the cross-reference column and
counted non-empty but invalid values. Applying the accession regex gives:

| | accessions | share |
|---|---:|---:|
| experimental PDB entry available | 1,294 | 60.7% |
| AlphaFold only | 763 | 35.8% |
| **resolvable to some structure** | **2,057** | **96.4%** |
| no source at all | 76 | 3.6% |

**Two external details that silently return nothing if assumed.** AlphaFold DB
has moved to `model_v6`; both `v4` and `v3` now 404, so the fetcher tries the
versioned path and falls back to `api/prediction/{acc}`, which names the live
file. And `fetch_annotations.py` / `fetch_structure_xrefs.py` both defaulted to
batches of 120 against a documented server maximum of 100 OR conditions
(§18.16); both now default to 90.

#### The pocket detector, and the bug ground truth caught

No `fpocket` on this machine, so pockets are found with a buriedness field:
occupancy grid at 1.5 A, local protein fraction in an ~8 A ball, free space
above a threshold, connected components. `experiments/pocket_descriptors.py`.

The first threshold was a guess at 0.42 and it was wrong in a way that only
ground truth revealed. Experimental entries carry a bound ligand, so the test
is direct: does the detected pocket contain the ligand? It did not — **the
ligand fell in no detected pocket at all 62% of the time**, while sitting at a
local protein fraction of 0.78-0.90.

The cause was inflating every atom by its vdW radius **plus a 1.4 A solvent
probe**. That is correct for a solvent-accessible surface and wrong here: at
1.5 A grid spacing it seals narrow binding cavities shut before detection.
Dropping the probe to 0.0 took ligand recovery from 38% to **92%**.

Threshold sweep over 25 experimental structures with ligands:

| threshold | ligand in largest pocket | median rank of true site | median volume |
|---|---:|---:|---:|
| 0.40 | 52.0% | 1.0 | 7,334 A^3 |
| 0.50 | 36.0% | 2.0 | 938 A^3 |
| **0.60** | **36.0%** | **2.0** | **408 A^3** |
| 0.75 | 36.0% | 1.0 | 169 A^3 |
| 0.85 | 36.0% | 1.0 | 84 A^3 |

0.40 maximises top-1 but merges the protein's whole surface into one 7,300 A^3
blob, which is not a binding site. 0.60 gives physically pocket-sized cavities
and finds the ligand in some pocket 76% of the time at median rank 2 — so
descriptors are computed over the **union of the top 3 pockets** rather than
betting on the largest. Median largest-pocket volume is then 358 A^3.

**Stated plainly: this is a crude detector.** Top-1 accuracy is about 36% where
a purpose-built tool reaches far higher, and the calibration rests on 25
structures. The aggregate descriptors (total cavity volume, global buriedness,
compactness, radius of gyration) do not depend on identifying the right pocket
and are the trustworthy ones; the lining-composition features do depend on it
and should be read with that in mind. Calibration will be rerun on the full
experimental set once the fetch finishes.

Descriptors come in two families so the sources stay comparable: SHAPE and
POCKET for every structure, and SITE — the real ligand-contact residues —
only for experimental entries that have a ligand, kept as a separate arm since
AlphaFold models cannot have one.

**In flight:** multi-statistic ESM pooling over 2,247 enzymes (mean, max, min,
std, q25, q75 computed inside the forward pass so per-residue states are never
materialised, which is what blocked this test in §13.4), and the structure
fetch at 100 of 2,133 accessions and 61 MB.

### 18.19 A preprocessing bug, and the ESM-2 gain does not survive fixing it

Consolidating §18.15-18.17's scratch analyses into
`experiments/eval_level_features.py` exposed a bug in them, and fixing it
retracts a claim.

**The bug.** Ridge penalises every coefficient equally, so feature blocks on
different scales are penalised unevenly. The structure descriptors span orders
of magnitude — atom counts in the thousands beside a Kyte-Doolittle mean of
+-4 and volumes in the hundreds — and they were fed in raw. Scikit-learn said
so plainly (`LinAlgWarning: ill-conditioned matrix, rcond = 1.1e-13`), and the
consequence was not subtle:

| features | before standardizing | after |
|---|---:|---:|
| GO+IPR + struct: shape | -0.0171 | +0.1787 |
| GO+IPR + struct: shape+pocket | **-0.4978** | +0.1698 |
| GO+IPR + struct: +site | -0.1583 | +0.1615 |

The -0.50 was an artefact of conditioning, not a finding about structure.
Continuous blocks are now standardized with train-fold statistics; binary
annotation columns are deliberately left alone, since scaling a rare one-hot
by its tiny standard deviation amplifies it rather than balancing it.

**What that costs.** §18.17 reported that adding ESM-2 35M to annotations gave
+0.0358 with a 95% CI of [+0.0091, +0.0604], excluding zero, and called it the
one effect that survived. With the ESM block standardized, alpha selection
moves from 10 to 300 and the same comparison gives:

| | mean diff | 95% CI | |
|---|---:|---|---|
| unstandardized (as reported in §18.17) | +0.0363 | [+0.0106, +0.0611] | excludes 0 |
| **standardized** | **+0.0254** | **[-0.0405, +0.0896]** | **includes 0** |

Confirmed at a matched 2,000 resamples, so this is the preprocessing choice and
not bootstrap noise. **The ESM-2 contribution to the enzyme-level target is not
robust to a reasonable preprocessing decision and should not be treated as
established.** Enzyme level stands at 0.170 from annotations, with ESM-2 a
plausible but unproven ~+0.02 to +0.03 on top.

Neither choice is obviously correct — that is the point. A result that flips on
a defensible preprocessing decision is a result the sample is too small to
support. 619 test enzymes is the binding constraint.

#### Structure, preliminary at 22% coverage

The fetch is incomplete (469 structures described: 309 experimental, 160
AlphaFold, 192 with a bound ligand, median largest pocket 513 A^3, zero parse
failures). On the full enzyme set, structure features are zero-filled for 78%
of rows plus an availability flag, which lets ridge key on *whether* an enzyme
has a structure — a proxy for how well studied it is. So the clean test
restricts to enzymes that have one (`--covered-only`):

| features | test R2 | vs GO+InterPro | 95% CI | |
|---|---:|---:|---|---|
| GO+InterPro (baseline) | +0.1495 | — | | |
| struct: shape alone | +0.0669 | -0.0796 | [-0.1839, +0.0316] | noise |
| GO+IPR + struct: shape | +0.1876 | +0.0381 | [-0.0080, +0.0782] | noise |
| GO+IPR + struct: shape+pocket | +0.1840 | +0.0353 | [+0.0006, +0.0730] | real, barely |
| GO+IPR + struct: +site | +0.1735 | +0.0241 | [-0.0177, +0.0670] | noise |

One arm clears zero with a lower bound of +0.0006, which is as marginal as a
confidence interval gets, and the arms with *more* structure information are
not better — not the pattern a real effect makes. Structure alone is far worse
than annotations. Read this as inconclusive pending the full fetch, not as
support either way.

### 18.20 Pooling is not the bottleneck either, and the test set is now the limit

§13.4 proposed that whole-sequence mean pooling is what caps the protein
channel: averaging up to 1,022 residue vectors destroys binding-site
specificity, which would explain why §16.3 saw nothing from an 18.6x scale-up
— both scales hit the same pooling. The test was blocked on memory (19.5 GB
for per-residue states). `experiments/esm_pooling.py` computes the statistics
inside the forward pass instead, so nothing per-residue is ever materialised;
2,247 enzymes, six statistics, 480 dims each, in one pass.

The right contrast is mean against richer pooling of the same states — not
either against annotations:

| pooling | alpha | enzyme-level R2 | vs mean | 95% CI | P(better) |
|---|---:|---:|---:|---|---:|
| **mean** (the existing cache) | 300 | **+0.1835** | — | | |
| max only | 1000 | +0.1393 | -0.0439 | [-0.1035, +0.0155] | 0.070 |
| std only | 1000 | +0.1595 | -0.0234 | [-0.0786, +0.0340] | 0.211 |
| **mean+max+min+std** | 1000 | **+0.2087** | **+0.0253** | [-0.0113, +0.0633] | **0.907** |
| all six | 1000 | +0.2021 | +0.0187 | [-0.0112, +0.0489] | 0.883 |

4,000 paired resamples. Richer pooling is better in 91% of them — a consistent
direction, roughly one-sided p ~ 0.09 — but the 95% interval includes zero.

**So mean pooling is not the limiting step.** Fixing it buys about +0.025 on
the enzyme-level target. Mean alone also beats max alone and std alone, so the
mean carries most of the signal and the extremes add a little at the margin.
§13.4's hypothesis is answered in the negative: it is a real but small effect,
not the explanation for §16.3's null.

#### Everything tried on this target, and the honest ceiling on knowing

| representation | enzyme-level R2 | status |
|---|---:|---|
| global train mean | -0.047 | — |
| amino-acid composition + length | -0.053 | useless |
| GO + InterPro | **+0.170** | the working baseline |
| + ESM-2 35M (mean-pooled) | +0.196 | **not robust** to standardizing (§18.19) |
| ESM-2 mean+max+min+std | +0.209 | positive in 91% of resamples, CI includes 0 |
| GO+IPR + richer pooling | +0.213 | CI includes 0 |
| + structure (covered subset) | +0.184 | marginal, inconclusive at 22% coverage |

Every improvement over the annotation baseline lands in +0.02 to +0.04, and
**not one of them clears a 95% interval on 619 test enzymes.** The reliability
headroom from §18.16 is +0.81; nothing available moves more than +0.04 of it.

That has a methodological consequence worth stating. The paired bootstrap's
width on these comparisons is roughly +-0.07 R2, so **the cold-split test fold
cannot resolve the size of effect this work now produces.** Two findings have
already flipped on it this session — §18.13's `all` arm (single-seed variance)
and §18.19's ESM gain (a preprocessing choice). Development guided by a
measurement this noisy will keep producing results that do not replicate. The
fix is to stop scoring on 619 enzymes: pool the val and test folds (1,242) or
cross-validate over all 2,248 cluster-grouped enzymes, accepting that the
held-out fold is then spent and a fresh split is needed for any final number.

**Where the target stands.** Row R2 ~= (enzyme-level R2) x 0.4368 plus the
ligand side's ~0.20. At enzyme level 0.21 that is ~0.29; observed best is
0.2186. The 0.35-0.45 band needs enzyme level 0.40-0.60, two to three times
anything measured here, and R2 0.6 needs ~0.9. The mechanism identified in
§18.16 is real and the headroom is real, but no representation tried — curated
annotation, protein language models at two scales, six pooling schemes, or
predicted and experimental structure — gets more than a twentieth of it.

### 18.21 The way round the wall: measure the enzyme instead of predicting it

What "unreachable through the ligand side" means precisely. A pKi belongs to a
pair, and its variance splits into a ligand effect, an enzyme effect, their
interaction and noise. Everything this project has built — nine fingerprint
families, kNN retrieval, the ligand prior, tree/net blending, the pairwise
loss — addresses the ligand side. On a **cold** enzyme such a model emits one
number per ligand regardless of which unseen enzyme is asked about, so the
enzyme effect is not merely hard for it, it is **inexpressible**. §18.14
measured that term at R2 +0.4368, twice the whole current model.

Predicting it from the enzyme's sequence caps at 0.21 (§18.20). But it does not
have to be predicted. **It can be measured** — and the project's standing
objective was always accuracy on a particular enzyme from few rows without
fine-tuning, which is exactly that.

Protocol: reveal k measured ligands on a test enzyme, use their mean residual
as a single scalar offset, score only on rows never revealed. Each enzyme's
rows are permuted once, the last 5 held aside for scoring, the k revealed rows
drawn from the rest — so the scoring rows are identical for every k. No
gradient, no fine-tuning, one number per enzyme. 326 test enzymes with >=25 Ki
rows, 20 draws.

| k revealed | raw offset | shrunk offset | within-enzyme rho |
|---:|---:|---:|---:|
| 0 | +0.2584 | +0.2584 | 0.2484 |
| 1 | +0.2038 | **+0.4174** | 0.2484 |
| 2 | +0.4018 | +0.4744 | 0.2484 |
| 3 | +0.4689 | **+0.5045** | 0.2484 |
| 5 | +0.5257 | +0.5390 | 0.2484 |
| 10 | +0.5602 | +0.5642 | 0.2484 |
| 20 | +0.5800 | **+0.5812** | 0.2484 |

**Three measured ligands pass R2 0.50. Twenty reach 0.58.** Against 0.2186
zero-shot, this is the only thing in this document that moves the number by
more than a rounding error.

**Shrinkage is not optional.** The raw offset at k=1 scored *worse* than no
adjustment at all (0.2038 vs 0.2584): one measurement carries the full assay
noise of sigma ~0.70 (§17), so a single residual is a poor estimate of an
enzyme's offset and using it raw injects more noise than it removes. Shrinking
by evidence count,

    offset = k / (k + lam) * mean_residual

with `lam` selected on **val**-fold enzymes under the identical protocol, picks
lam=1 at every k and turns k=1 from -0.055 into +0.159 against baseline. The
val selection used a different base predictor (the ligand prior alone), so the
transfer of lam=1 to the test fold is more convincing rather than less.

#### Three things this is not

1. **It is not a better model.** It is a different and easier problem —
   few-shot on the target enzyme rather than zero-shot. The zero-shot wall in
   §18.20 stands untouched. What changes is which problem is worth solving,
   and the project's own objective was never the zero-shot benchmark these
   sections have been optimising.
2. **It buys scale, not discrimination.** Within-enzyme Spearman is **0.2484
   at every single k** — a constant offset cannot reorder ligands within an
   enzyme. So for "what is the pKi against my enzyme" this is transformative,
   and for "which of these ligands is most potent against my enzyme" it is
   worth exactly nothing. The 0.58 is entirely the enzyme's level being right.
   Improving within-enzyme ranking remains a ligand-side problem, and it is
   still at 0.25.
3. **The subset is favourable.** These are the 326 of 938 test enzymes with
   >=25 Ki rows, i.e. well-measured ones; the zero-shot baseline on them is
   0.2584 against 0.2186 on the full test fold. Sparsely measured enzymes will
   sit lower, and an enzyme with no measurements at all gets nothing here.

So the honest shape of the answer: R2 0.6 is out of reach zero-shot, and
roughly in reach with a handful of measurements on the target enzyme — about
10 to 20 of them, which is one afternoon of assay work rather than a modelling
breakthrough. What no amount of measurement fixes is ligand ranking within an
enzyme, which is where the remaining scientific difficulty actually lives.

### 18.22 Physics and the interaction term: right target, wrong form

The question raised is whether the interaction term — the wall in §18.21 — can
be reached by physics, since interaction is a physical process and this project
already has a physics framework. The answer splits cleanly: **the target is
right, a PINN is the wrong form, and the real obstacle is poses, not
modelling.**

**On PINNs specifically, this was already settled here.** `FRAMEWORK.md` §2.4
rejects them for two measured reasons. First, Gibbs, van 't Hoff and Kirchhoff
are *identities*, so the framework computes them exactly
(`dS0_from_dH_and_pKd`) rather than paying a soft residual penalty for a
relation that can be made exact — the hard-constrained family, not the PINN
family. A soft residual would be the same physics satisfied approximately, plus
a hyperparameter. Second, for the one term that *is* a PDE (Poisson-Boltzmann
desolvation), published PB-PINN error runs 10.35 kcal/mol on protein G (855
atoms) and 17.77 on ubiquitin (1,231 atoms), against a replicate-noise floor of
0.378 kcal/mol — 27-47x over, on proteins smaller than our ~2,000-atom
average, for an absolute quantity whose *difference* we would need.

A literature check adds a third point: **no published work applies a true
PDE-residual PINN to binding affinity at all.** The 2026 papers that call
themselves physics-informed are graph networks given physical or energetic
features — SPIN, StructureNet, CPES, AGNN — which is a different method with
different failure modes. So "PINN layer" is not an available technique here;
"physics-featured interaction model" is.

**On that live version, the literature's verdict for absolute affinity is
largely negative, and its reasoning is ours.** Independent studies report that
explicit protein-ligand noncovalent interaction descriptions give no advantage
over ligand or protein descriptors alone, that protein encodings contribute
little and essentially all learned correlation runs through the ligand, and
that a more precise chemical description of the complex does not improve
accuracy. The stated reason — simple nearest-ligand baselines already match the
networks, so memorisation dominates — is exactly what §15.1, §18.11 and §18.14
measured independently here. There is counterevidence (models with explicit
interaction terms beating no-interaction ablations; MD time-series descriptors
adding signal), so this is contested rather than closed.

#### Where physics is unambiguously the right tool

For **relative** affinity within a target, physics and physics-adjacent ML
work, and that is precisely the deficit §18.21 could not touch:

| method | within-target rho | needs |
|---|---:|---|
| FEP+ (gold-standard physics) | ~0.70, RMSE ~1.1 kcal/mol | crystal structure, congeneric series, hours of GPU per pair |
| PBCNet2.0 (Cartesian-tensor Siamese) | ~0.67-0.70 | complex structure, reference ligand |
| **ours, cold enzymes** | **0.2759 mean / 0.3154 median** | nothing |

That is the size of the prize: 0.28 against 0.70, on the one axis few-shot
recentring leaves untouched.

**And the structural reason our number is stuck is now confirmed
empirically.** For a fixed enzyme the protein block is constant across that
enzyme's rows, so it cannot contribute any within-enzyme varying signal — it
can only shift ranking indirectly, by changing the ligand function learned
during training. Measured over 487 test enzymes with >=10 non-constant rows:

| predictor | RMSE | within-enzyme rho |
|---|---:|---:|
| `morgan\|id` | 1.6357 | 0.1353 |
| `morgan\|blind` | 1.5624 | 0.1792 |
| `morgan\|go` | 1.6170 | 0.1892 |
| `morgan\|all` | 1.5556 | 0.1982 |
| `morgan\|blind` + ligand-prior feature | 1.5260 | 0.2507 |
| **ligand prior alone** | 1.6021 | **0.2613** |
| **enzyme level alone** | 1.6846 | **undefined** |
| best combined (6 runs + prior) | 1.5035 | 0.2759 |

The enzyme level's rho is undefined *by construction* — one constant per
enzyme has no within-enzyme variance to rank with. Every gain in ranking this
project has ever made came from ligand-side features, and the plain ligand
prior out-ranks every neural arm. That is the interaction wall, visible
directly.

#### Why it cannot simply be bolted on, and where it can

Physics needs a **pose**. Our data has 915,041 distinct (enzyme, ligand) pairs
across train and test:

| | cost |
|---|---:|
| fast docking at ~30 s/pose | **318 CPU-days** |
| rescoring an existing pose at ~3 s/pose | **32 CPU-days** |

So a physics-featured interaction model is not available as a global layer over
this dataset on this machine. But the arithmetic inverts per target: **one
enzyme with 100 candidate ligands is 100 poses, under an hour** — and we now
hold structures for the enzymes (§18.18: 60.7% experimental, 96.4% resolvable).

That is the same conclusion §18.21 reached from the other direction. The
zero-shot global benchmark is the wrong frame for both routes. For a single
enzyme of interest: a handful of measurements fixes the level (R2 0.50 at k=3),
and structure-based relative scoring is the only candidate for fixing the
ranking. Neither helps the 938-enzyme zero-shot number, and the project's own
objective was never that number.

**Sources:** [SPIN](https://arxiv.org/pdf/2407.11057),
[StructureNet](https://doi.org/10.3390/bioengineering12050505),
[CPES](https://arxiv.org/html/2606.14217v1),
[AGNN](https://doi.org/10.1515/cmb-2025-0035),
[PBCNet2.0 (Nat Chem Biol)](https://www.nature.com/articles/s41589-026-02241-x),
[PBCNet2.0 preprint](https://www.biorxiv.org/content/10.1101/2025.06.04.657800v3.full),
[PBCNet](https://www.nature.com/articles/s43588-023-00529-9),
[frustration to predict affinities](https://pubmed.ncbi.nlm.nih.gov/35608179/),
[proteins to ligands review](https://pmc.ncbi.nlm.nih.gov/articles/PMC11005465/),
[more precise description?](https://pubmed.ncbi.nlm.nih.gov/24528282/),
[learning from the ligand](https://academic.oup.com/bioinformatics/article/36/3/758/5554651),
[MD time-series descriptors](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/670e21ea51558a15ef1d17ea/original/assessment-of-molecular-dynamics-time-series-descriptors-in-protein-ligand-affinity-prediction.pdf)

### 18.23 Pilot: refitting fixes ranking, within explored chemistry

§18.21 fixed an unseen enzyme's affinity *level* by measuring k of its ligands,
but left within-enzyme Spearman at 0.2484 for every k, because a constant
offset cannot reorder anything. §18.22 then closed the pose-free structural
route: within one enzyme the pocket is constant, so every pocket-derived
feature is constant or a monotone transform of a ligand feature, and Spearman
is invariant to monotone transforms. **Structure-based ranking on a single
enzyme requires docking as a matter of arithmetic, not convenience.**

Docking is not available here. `pip install vina` fails for want of Boost
headers and there are no Windows wheels, and no docking binary is on PATH. That
leaves one route needing nothing we lack: **refit** rather than recentre. Use
the k revealed ligands to fit a local ligand->pKi model for that enzyme —
ordinary per-target QSAR. Unlike an offset, a refit model can reorder.

Protocol as §18.21: permute once, hold the last 10 aside for scoring (same rows
for every k), draw the k revealed rows from the rest, 20 draws. Local model is
a half-and-half average of Tanimoto-weighted kNN and ridge on Morgan counts,
both fitted on the revealed rows only. Neighbour count, ridge alpha and blend
weight were selected on **val**-fold enzymes under the identical protocol and
applied to test unchanged. 224 test enzymes with >=50 Ki rows.

| k revealed | recentre only | + local refit | gain | config |
|---:|---:|---:|---:|---|
| 5 | +0.2935 | +0.3619 | **+0.0684** | n=5 a=10 w=0.75 |
| 10 | +0.2935 | +0.4298 | **+0.1363** | n=3 a=1 w=0.5 |
| 20 | +0.2935 | +0.4876 | **+0.1940** | n=5 a=10 w=0.75 |
| 40 | +0.2935 | +0.5615 | **+0.2680** | n=3 a=10 w=0.75 |

The recentre column is **identical at every k**, which is the §18.21 result
reproduced as an internal control: the offset moves RMSE a long way and ranking
not at all. Refitting moves ranking from 0.2935 to 0.5615, against FEP+'s
~0.70 and PBCNet2.0's ~0.67-0.70 — reached with no structure, no docking and no
physics, just 40 measurements.

#### The banded control, which is where the result gets qualified

§15.1 and §15.2 both showed this project's largest apparent wins shrinking once
you control for similarity to what the model has seen. Same control here: band
each scored ligand by its maximum Tanimoto to the 20 revealed ones.

| max Tanimoto to revealed | n | recentre | + refit | gain |
|---|---:|---:|---:|---:|
| 0.0-0.4 | 9,397 | +0.5910 | +0.5843 | **-0.0067** |
| 0.4-0.6 | 10,273 | +0.6870 | +0.7640 | +0.0770 |
| 0.6-0.8 | 21,071 | +0.7372 | +0.8293 | +0.0922 |
| 0.8-1.0 | 18,009 | +0.7661 | +0.8549 | +0.0888 |

**For genuinely new chemistry the refit gain is zero** (-0.0067 below Tanimoto
0.4). The whole effect lives where the candidate resembles something already
measured, and the median scored ligand sits at 0.702 with 30.7% above 0.80. So
this is **local interpolation inside explored chemistry**, not a solution to
ranking novel scaffolds. It is the right tool for lead optimisation along a
series and worth nothing for scaffold hopping.

Two caveats on the table itself. The band figures are *pooled* Spearman across
enzymes, so they carry between-enzyme variance that the per-enzyme column does
not — their absolute values are not comparable to 0.2935, only the gains are
interpretable. And the blend weight was selected on val using the ligand prior
as base, since val has no saved model predictions; that base is weaker than
test's, biasing the chosen weight upward, so the test gains are honest but
possibly not at the best available weight.

Worth noting the comparison is fairer than it first looks: **FEP+ and
PBCNet2.0 are themselves benchmarked on congeneric series.** Both routes work
within a chemical series. Physics needs a structure and no measurements; local
refitting needs measurements and no structure.

#### Where this leaves the two routes

| | fixes level | fixes ranking | needs |
|---|---|---|---|
| recentring (§18.21) | yes, R2 0.26 -> 0.58 | **no, provably** | 3-20 measurements |
| local refit (§18.23) | yes | yes, rho 0.29 -> 0.56 | 20-40 measurements, similar chemistry |
| structure-based scoring | — | the only zero-shot candidate | a pose; 318 CPU-days globally |

For one enzyme of interest, measuring 20-40 ligands and refitting locally is
the best available option and needs no structure at all. None of this moves the
938-enzyme zero-shot number, which stands at R2 0.2186 / rho 0.2759.

**Structure acquisition is complete**: 2,048 of the 2,057 available (99.6%) —
1,285 experimental, 763 AlphaFold, 1.5 GB, no partial files. 612 of 938 test
enzymes (65.2%) are covered. The full-coverage pocket evaluation that §18.19
left inconclusive at 22% is now runnable.
