# The physics route on PLBD ITC data: results

Companion to `PHASE0B_FINDINGS.md`, which covers the BindingDB route and ends
at finding §17. This document covers what was built and measured afterwards.

**One-sentence summary.** The physics layer works, the key physical constant it
contains was measured two independent ways that agree, and the layer earns its
place *only* where the training data lacks the condition being predicted — it
costs accuracy in-distribution and is matched by a plain model given the same
inputs as features whenever condition coverage is adequate.

---

## 1. Why this route exists

The BindingDB route died for a specific reason (findings §4, §12): only `ln Ki`
was observed, so at a single temperature `(dH0, dS0)` had an exact flat
direction, and after the thermodynamic chain was reparameterised the only
surviving constraint — `ReLU(dG)` — was vacuous. There was no non-trivial
physics left to impose.

ITC removes that obstruction, because a calorimeter measures `dH`
**directly, as a label, at every row**. So:

* `dH0` is supervised rather than inferred, and the flat direction is gone;
* one latent state `(dH0, dS0, dCp)` must explain two independent observables
  at the row's own conditions;
* the intrinsic-to-observed map is fixed by *measured* pKa and ionisation
  enthalpies, so it cannot absorb model error.

## 2. Data

`data/processed/plbd_itc.parquet`, from PLBD (`src/plbd_data.py`). 1,217 ITC
records; 1,198 usable after requiring at least one label plus temperature and
pH.

| | |
|---|---|
| rows / pairs / compounds / proteins | 1,198 / 651 / 192 / 20 |
| labels: pKd, dH, both | 1,193 / 1,183 / 1,178 |
| temperature | 7–43 °C, but 986 rows at 37 °C and 172 at 25 °C |
| pH | 5.5–11.5, but 1,020 rows at pH 7.0 |
| buffers | 13, ionisation enthalpies −47 to −2.9 kJ/mol |
| pairs with ≥2 temperatures / ≥2 pH | 51 / 29 |
| pair–T groups measured in ≥2 buffers | **105 (399 rows)** |

**Noise floor** (`results/itc_noise_floor.json`). 197 condition-identical cells
hold replicate measurements:

| | median sd | mean sd | label sd |
|---|---|---|---|
| pKd | **0.162** | 0.242 | 0.898 |
| dH | **1.71 kJ/mol** | 2.30 | 15.86 |

ITC labels are roughly four times cleaner than BindingDB's (0.65 log units,
findings §13). Nothing below should be read without this floor in mind: the
best pKd RMSE achieved is 0.61, which is still 3.8× the replicate noise, so the
bottleneck is the encoder and not the labels.

**Two caveats that materially affect interpretation.**

1. **The dataset is not all carbonic anhydrase.** 140 of 1,198 rows (11.7%) are
   Hsp90 chaperones, which have no catalytic zinc. `pKa_Zn` is absent for 100%
   of them and the sulfonamide/Zn-water physics is physically inapplicable.
   They bind 1.2 log units tighter on average. The universal thermodynamic
   chain still applies to them; only the linkage terms are masked off. This was
   found by inspecting the 13 °C rows where the physics underperformed — four
   of the nine are Radicicol binding Hsp90.
2. **The linkage is dead on most holdout rows.** It needs tabulated pKa and
   ionisation enthalpies, and coverage collapses exactly where it is being
   tested:

   | split | test rows | exchange term live |
   |---|---|---|
   | random_pair | 240 | 178 (74%) |
   | cold_compound | 244 | 187 (77%) |
   | T_holdout | 231 | 118 (51%) |
   | buffer_holdout | 131 | 61 (47%) |
   | pH_holdout | 178 | **34 (19%)** |

   All 40 buffer-14 rows have no compound pKa at all. On rows where a term is
   masked, a physics model and a no-physics control are *identical by
   construction*, so pooled metrics dilute any real effect toward zero. The
   oracle experiment below therefore reports live and dead rows separately.

## 3. The physics was measured, not asserted

Sign conventions for protonation-linked enthalpy are easy to get backwards and
a flipped sign crashes nothing — the failure mode behind three silent bugs on
the BindingDB side (§8, §9, §15). So the linkage coefficients were estimated
from data before any layer was written.

### 3.1 A correction to the earlier result

Findings §17 reported coefficients of −1.0250 and +0.9330, fitted against
PLBD's own intrinsic enthalpies, and read them as confirming unit
stoichiometry. **That fit is partly circular**: PLBD derives those intrinsic
values *assuming* unit proton stoichiometry, so recovering ±1 partly recovers
their modelling assumption rather than an independent fact.

### 3.2 The key-independent estimator

Take two rows for the same pair at the same temperature and the same pH,
differing only in buffer. Then `dH_int` and the compound ionisation term cancel
*exactly*, leaving only the buffer term — no model, no answer key, no fitted
intrinsic value. 556 such comparisons over 59 pairs:

| | variance explained | RMSE (kJ/mol) |
|---|---|---|
| no correction | 0 | 12.83 |
| unit stoichiometry, 0 parameters | 0.050 | 12.50 |
| **one fitted coefficient** | **0.659** | **7.49** |

Slope **0.510**, pair-clustered bootstrap 95% CI **[0.381, 0.635]**.
Correlation between predicted and observed buffer effect is +0.85, so the
*structure* is right and only the *magnitude* was wrong. Unity is excluded.

This is the finding that set the design: **hard-code the verified structure —
the proton-exchange pairing `f(pH) · (dHa_buf − dHa_cmpd)` with its ± signs and
the measured pKa fractions — and learn the coefficients.** Had unit
stoichiometry been hard-coded as §17 proposed, rung C below shows what would
have happened.

### 3.3 Convergent validation

The network learns the same constant by a completely different route:

| estimator | n_H | basis |
|---|---|---|
| cross-buffer algebra | **0.510**, CI [0.381, 0.635] | closed-form cancellation, 556 comparisons |
| learned by the network | **0.431 ± 0.040** | gradient descent, 1,198 rows, 6 splits, 2 rungs |

The learned value lies inside the independent confidence interval and is stable
across every split (0.372–0.456). Two estimators sharing no machinery agree,
and both exclude 1.0.

The other three coefficients did not fare as well:

* `n_Zn` = **0.064 ± 0.132** — indistinguishable from zero across splits. The
  Zn-site enthalpy term earns nothing and should be dropped.
* `m_c` = 0.205 ± 0.056, `m_z` = 0.212 ± 0.086 — consistently positive, far
  below unity, but see §3.4.

### 3.4 The affinity linkage could not be validated

The same cancellation trick applied to pH and `ln Kd` yields only 33 usable
comparisons over 15 pairs: the pH-spanning pairs are largely the ones missing
the tabulated pKa values the prediction needs. Unit exponents make the fit
*worse* (variance explained −0.18) and fitted exponents have CIs straddling
zero (compound [−0.28, 0.73], Zn [−1.41, 1.89]). So `m_c` and `m_z` are learned
with **no physical claim attached**, and the ladder reports whether they pay.

## 4. Architecture

`src/physics_itc.py` holds the closed form and has **zero learnable
parameters**, enforced by test. The stoichiometries are genuinely unknown and
genuinely learned, so they are owned by the model and passed in as arguments —
four scalars for the entire dataset.

```
dH_obs    = dH0 + dCp(T−T0)  +  n_H·f_prot(pH,pKa_c)·(dHa_buf − dHa_cmpd)
                             +  n_Zn·(1−f_prot(pH,pKa_Zn))·dHa_Zn
ln Kd_obs = [dH(T) − T·dS(T)]/(RT)  −  m_c·ln f_deprot  −  m_z·ln f_prot
```

The network predicts only two pair-level quantities — intrinsic pKd and
intrinsic dH at 25 °C — and `dS0` is *not* a head: it is pinned by Gibbs from
those two. That is what couples the two targets. Conditions never enter the
encoder in the physics rungs, verified by a test that perturbs T and pH and
asserts the intrinsic predictions are bit-identical. Without that invariant the
condition holdouts would measure memorisation rather than physics.

Numerical note: the protonation fractions are written through `sigmoid` and
`logsigmoid` rather than literal powers of ten. The naive form gives
`log1p(−1)` → `−inf` on real rows in this dataset (pH 5.5 against a pKa 11
compound); a throwaway diagnostic script written with the naive form did hit
exactly that divide-by-zero.

## 5. Ablation ladder

Five rungs × five splits × 3 seeds, each rung independently tuned over the same
six-configuration grid **by validation loss only**. Validation folds are drawn
from training conditions, so nothing in selection sees the held-out condition.
Tuning per rung matters: the strong baseline B is the rung most likely to win,
so under-tuning it would be the easiest way to manufacture a physics result.

* **A** direct: `encoder(pair, T, pH)` → both targets.
* **B** direct + linkage features: as A, plus every pKa/dHa *and the physics
  products themselves*. Strictly more input than any physics rung. **This is
  the baseline that matters.**
* **C** physics with every stoichiometry pinned at 1.
* **D** physics with the four stoichiometries learned.
* **E** D plus a `dCp` head (Kirchhoff).

pKd RMSE, mean over 3 seeds (lower is better; **bold** = best in split):

| split | test n | A | B | C | D | E |
|---|---|---|---|---|---|---|
| random_pair | 239 | 0.677 | **0.654** | 0.717 | 0.744 | 0.734 |
| cold_compound | 244 | 0.677 | 0.710 | 0.848 | 0.652 | **0.622** |
| buffer_holdout | 131 | 0.748 | 0.705 | 1.388 | 0.683 | **0.663** |
| T_holdout | 231 | 0.691 | 0.730 | 0.643 | 0.618 | **0.606** |
| T_holdout_2temp | 59 | **0.434** | 0.511 | 0.455 | 0.471 | 0.483 |
| pH_holdout | 178 | 1.127 | 1.151 | **1.064** | 1.097 | 1.093 |

dH RMSE (kJ/mol):

| split | A | B | C | D | E |
|---|---|---|---|---|---|
| random_pair | 16.71 | **14.53** | 19.04 | 15.54 | 15.77 |
| cold_compound | 14.91 | 14.72 | 16.77 | **13.85** | 14.38 |
| buffer_holdout | 18.49 | 17.09 | 17.53 | 16.96 | **16.13** |
| T_holdout | 13.63 | 13.51 | 15.23 | 13.38 | **11.84** |
| T_holdout_2temp | 10.88 | **7.23** | 12.53 | 11.77 | 9.59 |
| pH_holdout | 15.51 | 14.38 | 17.27 | 14.46 | **14.21** |

pKd skill against the constant each rung could have learned from its own
training rows (1 − RMSE/RMSE_const), best rung per split: random_pair 0.361,
cold_compound 0.435, buffer_holdout 0.702, T_holdout 0.734, T_holdout_2temp
0.862, pH_holdout 0.399. These are higher than the figures this document
carried before December 2026, because the baseline they are measured against
is now built from training rows only (section 9).

### What this says

**Hard-coding unit stoichiometry is harmful, most sharply where the buffer
changes.** Rung C collapses on buffer_holdout — 1.388 against 0.683 for the
same architecture with the coefficient learned, 103% worse — and is also the
worst rung on cold_compound. The structure was right and pinning the magnitude
at its theoretically tidy value destroyed it; the cross-buffer measurement
predicted this before the model was written. Two caveats against overclaiming:
C is no longer the worst rung *overall* (B is worst on three splits, D on
random_pair), and it is nominally best on the confounded pH holdout, which sits
within seed noise of D and E and should not be read as a result.

**Physics wins on temperature extrapolation.** Rung E is best on both targets
at T_holdout — 0.606 pKd and 11.84 kJ/mol against 0.691 and 13.63 for A, dH
R² 0.368 vs 0.161. That `dCp` helps *here specifically* is exactly right:
`dCp` **is** the temperature dependence of enthalpy. With two training
temperatures the ordering reverses: A takes affinity at 0.434 and B takes
enthalpy at 7.23. Section 6 quantifies that reversal.

**Physics costs accuracy in-distribution.** On random_pair the physics rungs are
worse than both baselines (0.744/0.734 vs 0.654/0.677). A constraint that
helps extrapolation restricts interpolation. This should be stated plainly
rather than buried.

**The strong baseline is strong, though less dominant than this document
previously reported.** B still wins random_pair outright (0.654). On
cold_compound and buffer_holdout it no longer leads — E is ahead by 0.088 and
0.042 — but on buffer_holdout B's seed spread is ±0.072 against E's ±0.024, so
three seeds cannot separate them and neither should be called the winner there.
The honest reading is unchanged in kind: physics-as-structure beats
physics-as-features mainly where the training data cannot reveal the
relationship at all. What changed is that the in-distribution margin favouring
features on two splits did not survive honest normalisation.

**pH extrapolation fails for every rung** on RMSE (1.06–1.15, all worse than
the 0.801 train-label sd for that split). But the physics rungs retain rank
correlation where the baselines lose it entirely — Spearman 0.308/0.256/0.246
for C/D/E against **0.015** for A and 0.086 for B. The physics preserves
ordering under a shift that destroys the baselines' ordering.

This split is also **confounded** and cannot cleanly test pH: the off-pH-7 rows
are dominated by pH 7.5 on just 9 compounds that bind ~0.65 log units tighter,
so it mixes a pH change with a compound-composition change. Within-pair, the
real effect is d pKd/d pH ≈ −0.46 (404 comparisons).

## 6. The temperature result, and how far it actually goes

`experiments/temperature_extrapolation.py`. Train at 37 °C only, predict
elsewhere. The mechanism is unambiguous:

| | A | B | C | D | E | implied by measured dH |
|---|---|---|---|---|---|---|
| pKd moved per +10 K | **0.000** | **0.002** | 0.225 | 0.260 | 0.251 | **0.227** |

The direct models are *exactly flat* in temperature. Trained where temperature
has zero variance, weight decay correctly zeroes a useless feature. The physics
models move by 0.23–0.26 against a thermodynamically implied 0.227 — the right
response, from the right mechanism, without ever seeing temperature in the
encoder. And the benefit grows with extrapolation distance (row-weighted):

| | n | A | B | D | E |
|---|---|---|---|---|---|
| ≥17 K from training | 34 | 0.885 | 0.860 | 0.705 | **0.673** |
| ≤12 K from training | 197 | 0.652 | 0.705 | 0.602 | **0.594** |

### The check that tempers it

Beating a model that was handed a feature with zero variance is a weak claim.
So the harder split: train at **25 and 37 °C**, where the baseline has seen
temperature move and can fit a trend. Six seeds, paired by seed:

| training temperatures | comparison | mean Δ pKd RMSE | paired t | p | verdict |
|---|---|---|---|---|---|
| 37 only | D − A | **−0.059 ± 0.033** | −4.43 | 0.007 | physics clearly better |
| 37 only | E − A | **−0.071 ± 0.031** | −5.70 | 0.002 | physics clearly better |
| 37 only | E − B | **−0.141 ± 0.030** | −11.53 | 0.0001 | physics clearly better |
| 25 and 37 | D − A | +0.011 ± 0.042 | +0.65 | 0.54 | **no detectable difference** |
| 25 and 37 | E − A | +0.012 ± 0.080 | +0.37 | 0.73 | **no detectable difference** |
| 25 and 37 | E − B | +0.018 ± 0.059 | +0.72 | 0.50 | **no detectable difference** |

Two notes on reading this table. The single-temperature effect size is
essentially what this document reported before the label-statistics fix
(−0.059 against −0.061), but the seed spread is wider, so the t statistic is
−4.43 rather than the −8.54 previously quoted — still comfortably significant,
and the conclusion is unaffected. And these six-seed means differ slightly from
the three-seed ladder in section 5 (A on `T_holdout_2temp` is 0.467 here
against 0.434 there); the six-seed estimate is the one to trust for this
comparison, and the spread is why. It is now produced by
`results/itc_ladder_T6seed.json` rather than computed ad hoc.

**So the physics layer's temperature advantage is real and strongly
significant when training contains a single temperature, and vanishes entirely
once it contains two.** That is the honest headline. It is still a useful
finding — single-condition coverage is the normal situation in public binding
data, which is precisely what killed the BindingDB route — but it is not
"physics beats machine learning".

One secondary benefit is robust: on `T_holdout` over six seeds, rung D's spread
is ±0.010 and E's ±0.011, against A's ±0.031 and B's ±0.033. The constraint
makes the model about three times more stable, which matters on 821 training
rows.

## 7. Oracle: is the physics wrong, or is the encoder weak?

`experiments/oracle_physics.py`. Give every pair its own free intrinsic
parameters — no featurisation, no generalisation — fit on training rows, predict
the held-out condition. This removes encoder error entirely, and adds the
control the ladder lacks: a per-pair *constant* model with no thermodynamic
chain at all. dH RMSE on rows where the linkage is live:

| | T_holdout (106) | pH_holdout (25) | buffer_holdout (29) |
|---|---|---|---|
| per-pair constant, no physics | 7.91 | 20.26 | **4.27** |
| thermo chain only | 7.91 | 20.25 | 4.23 |
| + linkage pinned at 1 | 10.76 | 18.97 | 5.65 |
| + linkage at the measured 0.51 | **6.93** | **11.21** | 4.57 |
| + linkage learned | 7.26 | 11.51 | 4.64 |

The measured 0.51 beats unity on all three splits, by 36% on T_holdout and 41%
on pH_holdout — reproducing the cross-buffer result through a third, independent
route. The linkage reduces enthalpy error by 12% (T) and 45% (pH), and is a
wash on buffer_holdout where only 29 rows remain and error is already near 2×
the replicate floor.

For **affinity**, the oracle says the linkage contributes essentially nothing
(pKd 0.571 → 0.566–0.572 on T_holdout; 1.075 → 1.077–1.088 on pH_holdout). The
thermodynamic chain does help temperature extrapolation even with a perfect
encoder (0.625 → 0.571). **The value of this physics is in enthalpy, not
affinity** — which is the opposite of what the original plan expected, since
affinity was the target of interest throughout.

## 8. Honest scorecard

| claim | status |
|---|---|
| Proton-exchange structure is real and large | **Confirmed.** 66% of cross-buffer variance; +0.85 correlation; dropping the buffer term gives R² −6.90 |
| The stoichiometry is not unity | **Confirmed three ways.** 0.510 [0.381, 0.635] algebraically; 0.431 ± 0.040 learned; unity worse in every oracle and ladder comparison |
| Hard-code structure, learn coefficients | **Confirmed.** Rung C (pinned at 1) is the worst rung; rung D the same architecture with it learned |
| ITC labels make the chain identifiable | **Confirmed.** `dS0` is pinned by Gibbs, no flat direction, and the learned temperature response matches the measured one |
| Physics improves affinity prediction | **Not supported.** Worse in-distribution; no oracle benefit; matched by feature-based baseline wherever conditions are covered |
| Physics improves enthalpy prediction | **Supported, conditionally.** Best rung on T and pH holdouts; needs live pKa/dHa, which 19–51% of holdout rows lack |
| Temperature extrapolation | **Supported only under single-temperature training.** Vanishes with two |
| pH extrapolation | **Not tested.** Split confounded with compound composition; linkage unvalidatable |
| Zn-site enthalpy term | **Rejected.** Coefficient 0.064 ± 0.132 |

## 9. Limitations

* 1,198 rows, 192 compounds, 14 UniProt entries. Everything here is small-data.
* Morgan fingerprints and amino-acid composition, not ESM-2/ChemBERTa. Absolute
  accuracy would improve; the structural conclusions should not change.
* `pKa`/`dHa` are tabulated at 25 and 37 °C and matched to the nearest
  temperature, while ITC spans 7–43 °C. Residual `*_T_gap` error is folded in.
* Per-rung tuning means capacity is not held fixed across rungs (16k–80k
  parameters). Equal tuning effort was preferred over equal capacity; the
  earlier claim of equal capacity in the module docstring was wrong.
* The buffer holdout has only 29 live-linkage rows once pairs must be seen in
  training, so its null result is weakly determined.
* 11.7% Hsp90 rows are carried with linkage masked rather than excluded.
* **Fixed, December 2026: the label mean/sd in the loss were computed over the
  whole dataset.** `itc_data.load` built one `stats` dict before `make_splits`,
  and it fed three places at once — the `/sd^2` normalisation in `loss_fn`, the
  affine output scale that makes a zero-initialised head predict the mean, and
  the constant baseline that `skill_vs_train_mean` is scored against, a metric
  whose name was therefore false. Statistics are now per split and come from
  that split's training rows only (`ITCData.stats_for`). The dataset-wide
  attribute was removed rather than left unused, so a consumer that forgets to
  name a split raises instead of silently reaching for a global. Four
  regression tests guard it, including one that folds the held-out rows back in
  and asserts the statistics change.

  **What it was worth, measured.** The constant baseline got worse on every
  split and most on the condition holdouts (`T_holdout` 1.100 → 1.176,
  `pH_holdout` 1.309 → 1.373), because the held-out extreme-pH and
  off-reference-temperature rows carry the extreme pKd values and were
  inflating the global spread; per-split train sd runs 0.801–0.939 against the
  global 0.898. Reported skill rose accordingly (`T_holdout` 0.688 → 0.734,
  `pH_holdout` 0.315 → 0.399) — the leak had been biasing our own results
  **downward**. Every table here was regenerated. Two things moved: B no longer
  leads cold_compound or buffer_holdout (section 5), and the network's learned
  stoichiometry shifted 0.408 → 0.431, marginally closer to the cross-buffer
  0.510. The physics findings, the temperature mechanism and the oracle ceiling
  did not move.

## 10. What would move this forward

1. **Drop the Zn enthalpy term** (coefficient indistinguishable from zero) and
   refit. Fewer parameters, same physics.
2. **Fill the pKa/dHa gaps.** The linkage is dead on 49–81% of holdout rows.
   Predicting compound pKa from structure would raise live coverage above 90%
   and is the single highest-leverage change available.
3. **A clean pH split.** Stratify so compound composition is matched across the
   pH boundary, or restrict to the 30 compounds measured on both sides.
4. **Restrict to carbonic anhydrase** and re-run, so the linkage applies to
   every row.
5. **Report enthalpy as the headline target.** That is where the physics pays,
   and ITC measures it directly.

---

## 11. How this compares to published work

Literature searched 2026-12-01. Three comparisons are possible and one is not.

### 11.1 The closest comparators: QSAR on carbonic anhydrase

Two papers by the same group, both in *Pharmaceuticals* 2026:

* **CA I only** -- Elsayad & Elsayad, 19(5):778, doi 10.3390/ph19050778,
  PMID 42198451. 6,958 unique CA I inhibitors (ChEMBL 33, target CHEMBL261 =
  hCA I, UniProt P00915), 4,224 alvaDesc 2D descriptors, bagging ensemble.
* **Four isoforms, including CA II** -- Elsayad & Elsayad, 19(8):1322,
  doi 10.3390/ph19081322, published 21 Aug 2026. CA I 7,204 / **CA II 7,698** /
  CA IX 5,631 / CA XII 4,416 inhibitors (ChEMBL 34), 4,185 alvaDesc
  descriptors reduced to the top 100 per isoform by RF ranking, H2O AutoML
  stacked ensemble over RF/GLM/GB/ANN.

The second is the better comparator: **CA II is the isoform that dominates our
PLBD ITC set.**

| | n compounds | n rows | split | RMSE | reported R2 |
|---|---|---|---|---|---|
| Elsayad 19(8), CA II test | **7,698** | 7,698 | held-out 20% | 0.774 | 0.719 |
| Elsayad 19(8), CA I test | 7,204 | 7,204 | held-out 20% | 0.709 | 0.727 |
| Elsayad 19(8), CA IX / XII test | 5,631 / 4,416 | same | held-out 20% | 0.666 / 0.654 | 0.652 / 0.607 |
| Elsayad 19(5), CA I test | 6,958 | 6,958 | random 80/20 | 0.61 | 0.646 |
| **this work, `random_pair` (B)** | **192** | 1,198 | grouped by pair | **0.654** | 0.353 |
| **this work, `cold_compound` (E)** | **192** | 1,198 | unseen compound | **0.622** | 0.393 |

**The n columns are not the same quantity, and this is the single biggest
asymmetry in the comparison.** Their n is unique compounds, one Ki label each.
Ours is 1,198 ITC *measurements* over only **192 compounds**, 14 proteins and
651 compound-protein pairs (median 1 row per pair, max 42). So the chemical
sample is **40x smaller than theirs**, not 6x. Every row of ours additionally
carries pH, temperature, buffer and a measured enthalpy, which is what the
physics needs and what no ChEMBL row has.

**On raw RMSE we are lower than the CA II model (0.622 vs 0.774). That is not a
win.** Their labels span a much wider range: their reported R2 and RMSE imply a
test-label sd near 1.46 for CA II and 1.36 for CA I, against our 0.80 by the
same bridge. Dividing through, their normalised error is about 0.53 and ours
about 0.78. **They
generalise better per unit of label spread; we have a smaller number because we
are predicting inside a narrower window.**

Three caveats that stop any of this being a clean benchmark:

1. **Their R2 definition is ambiguous and the two papers are mutually
   inconsistent.** Table 3 R2 and MSE are self-consistent with a
   variance-explained reading, but Table 4 labels its column "linear-fit R2"
   and the values are exactly Pearson r^2 (CA II: 0.889^2 = 0.790). For the
   same isoform (CA I) the two papers report external R2 of **0.358** and
   **0.802**. Both cannot be the same quantity on the same kind of set, so
   every normalised figure above carries that uncertainty.
2. **Their "external" sets are model-selected, not random holdouts.** The
   19(8) concordance set is drawn from 4,000 compounds *their model
   prioritised*, of which 847 had a PubChem Ki record. External RMSE (CA II
   0.628) comes out *better* than internal test RMSE (0.774), which is the
   signature of an easier subset rather than a harder one.
3. **PubChem Ki records for CA inhibitors largely derive from the same primary
   literature ChEMBL indexes.** I could not test for train/test overlap, but
   "external PubChem validation" is not obviously independent of a ChEMBL
   training set, and neither paper reports an overlap check.

A second honest reading of our own numbers: our error barely changes from
`random_pair` to `cold_compound` (RMSE 0.654 -> 0.622). That is **not**
robustness, it is low chemical diversity -- our compounds are nearly all
benzenesulfonamides on CA isozymes, so holding one out is a weak perturbation.
Neither published paper used a scaffold or cluster split either (19(5) is an
80/20 random split with a fixed seed and names Murcko-scaffold splitting as
future work; 19(8) describes only a "held-out 20% internal test subset"), so no
number in this comparison tests chemical generalisation properly.

What 19(8) does have and we do not: an applicability-domain score (0.45 x
fingerprint + 0.35 x descriptor distance + 0.20 x leverage, with per-isoform
leverage warnings h* = 0.049 for CA II) used as a confidence label, with test
error rising monotonically from high- to low-domain compounds. That is the
right way to report where a model should not be trusted, and this project has
no equivalent.

Older CA QSAR work reports much lower RMSE on much smaller sets -- Deeb 2012
(*Chem Biol Drug Des*) gives log Ki(hCA II) prediction RMSE 0.379, and an ANN
on aromatic sulfonamide Kd gives 0.320 -- but on tens of compounds with
descriptor selection on the full set, so they do not bound what is achievable.

### 11.2 General protein-ligand benchmarks are a different problem

Published CASF-2016 / PDBbind core-set results, for scale rather than
comparison:

| model | Pearson R | RMSE (pK) |
|---|---|---|
| graphDelta | 0.87 | 1.05 |
| DeepAtom | 0.83 | 1.23 |
| Kdeep | 0.82 | 1.27 |

Our best Pearson R is 0.660 (`random_pair`), 0.778 (`T_holdout`), 0.828
(`buffer_holdout`). Absolute RMSE looks better than theirs and the correlation
looks worse, and **both differences are artifacts of dynamic range**: the core
set spans roughly ten orders of magnitude in Kd across many unrelated targets,
so a model can score R = 0.87 while being wrong by 1.05 log units. Ours is one
protein family in a ~0.8-sd window, where correlation is intrinsically harder
and absolute error intrinsically smaller. I could not find a primary source
stating the core set's label sd, so no RMSE/sd row is given here.

Also relevant: a 2026 benchmark of drug-target affinity models under
distribution shift reports mean validation RMSE ~0.95 under scaffold-OOD rising
to ~1.30 under protein-OOD. Every number in this project is single-family, so
it sits inside the easiest regime of that study.

### 11.3 Enthalpy: no comparator found

I found no published model that predicts ITC binding enthalpy and reports an
error in kJ/mol. The nearest hits were a cellulase binding *free energy* CNN
(1.53 kJ/mol), 3D-RISM-AI free energy (1.91 kcal/mol), and formation enthalpy
in alloys -- none of them this quantity.

So `T_holdout` dH RMSE **11.75 kJ/mol** (rung E; R2 0.377, Pearson 0.660,
RMSE/sd 0.789) has nothing to be measured against. That is a gap in the
literature, not a strength of this model: 11.75 kJ/mol against a 1.71 kJ/mol
replicate noise floor is 6.9x the floor, which is poor in absolute terms.

### 11.4 Temperature dependence: also no comparator

No published ML model predicts protein-ligand affinity as a *function of
temperature*. The closest architecture is GIVNet-SolT (*Chem Eng Sci* 2026),
which embeds van 't Hoff in the network and emits its parameters so solubility
can be reconstructed at any temperature -- the same trick as rung E, applied to
solubility rather than binding.

Two experimental results support the design. A 2026 GPCR thermal-shift study
extrapolates Kd to 25 C with van 't Hoff and reports that the fit **fails over
a wide temperature range** because dH is itself temperature-dependent. A 2026
bioRxiv preprint attributes van 't Hoff curvature to dCp. That is exactly the
term rung E adds, and it is why E beats D on `T_holdout` enthalpy (11.75 vs
13.51 kJ/mol) while being indistinguishable elsewhere.

### 11.5 Against PLBD itself

The PLBD paper (Lingė et al., *Database* 2023, baad040) reports **no predictive
model and no ML benchmark** -- it is a data resource. So there is no prior
number on this dataset to beat, and the ladder in section 5 appears to be the
first reported one. That makes it a baseline, not a win.

One caveat worth recording: the PLBD paper describes computing intrinsic
parameters in an SQL view with formulas held in an XML description file and
cited to earlier publications, and **does not state in the paper whether the
protonation coefficient is fixed at 1 or estimated**. Section 3.1's circularity
concern therefore rests on the derivation in the cited sources rather than on
anything the database paper says directly. The cross-buffer estimate (0.510,
section 3.2) does not depend on resolving this, because it never touches their
intrinsic values.

### 11.6 Summary

| claim | verdict |
|---|---|
| Beats published CA affinity models | **No.** Lower raw RMSE, but on a ~0.8-sd window against their ~1.4-sd window; normalised they generalise better (~0.53 vs ~0.78). |
| Beats published general affinity models | **Not comparable.** Different dynamic range and target breadth. |
| First ML benchmark on PLBD | **Apparently yes** -- no prior model found. |
| First condition-aware (T, pH, buffer) affinity model of this kind | **Apparently yes** for protein-ligand; the architecture exists in solubility. |
| Enthalpy prediction is good | **No.** 6.9x the replicate noise floor, and unbenchmarkable. |

The defensible contribution is not accuracy. It is that the proton-exchange
stoichiometry was *measured* at 0.51 rather than assumed at 1, that two
independent estimators agree on it, and that a model carrying it extrapolates
in temperature from a single training temperature where a feature-based model
is provably flat.

---

## Reproducing

```
python -I src/itc_data.py                              # data and splits
python -I src/train_itc.py                             # the ladder (~35 min)
python -I experiments/temperature_extrapolation.py     # mechanism
python -I experiments/oracle_physics.py                # ceiling
python -I src/train_itc.py --splits T_holdout T_holdout_2temp     --seeds 0 1 2 3 4 5 --out results/itc_ladder_T6seed.json   # section 6
python -I -m pytest tests/ -q                          # 125 tests
```

Artifacts: `results/itc_ladder.json`, `results/temperature_extrapolation.json`,
`results/oracle_physics.json`, `results/buffer_slope.json`,
`results/pairlevel_linkage.json`, `results/ph_linkage_slope.json`,
`results/itc_noise_floor.json`.
