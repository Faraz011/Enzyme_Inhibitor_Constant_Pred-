# Merging PLBD's thermal-shift table into the ITC physics route

**December 2026.** We trained on 1,217 of PLBD's rows. The database holds a
second affinity table, `experiment_tsa`, with 9,262 more. This records what
merging it does, what it cannot do, and the four things that had to be fixed
first so that the comparison means anything.

## 1. What the two tables are

| | `experiment_itc` | `experiment_tsa` |
|---|---|---|
| rows | 1,217 | 9,262 (9,000 fetched, 97%) |
| compounds | 199 | 729 (**536 new**) |
| protein batches | 31 | 103 |
| buffers | 13 | 7 |
| temperatures | 7, 12, 13, 19, 20, 25, 31, 37, 43 °C | **25, 37 °C only** |
| pH values | 16, spanning 5.5–11.5 | 8, spanning 5.4–8.0 |
| enthalpy | 1,186 rows | **none — no column at all** |
| n factor | `N factor`, 1,005 rows | absent |

TSA is chemistry-rich and condition-poor. It nearly quadruples the compound
count but adds no new temperature and no pH outside ITC's existing range
(5.4 and 7.1 are new values, both interior). It is also extremely concentrated:
8,380 of 9,000 rows sit at 37 °C and 8,041 at pH 7.0 — the reference condition.

The merged table is **10,217 rows over 735 compounds**, written to
`data/processed/plbd_merged.parquet`. `plbd_itc.parquet` is left in place, and
`src/plbd_data.py` now refuses to overwrite an existing `--out` without
`--force`, because every published result was built on that file.

## 2. The technique offset is measured, not assumed

PLBD records 608 exact (compound, protein batch, T, pH) cells under **both**
techniques. On those cells:

```
TSA - ITC   mean +0.301   sd 0.591   median +0.210
            pearson 0.837   spearman 0.842
```

Two things follow, and they pull in opposite directions.

**TSA reads systematically tighter by ~0.30 log units.** That is an instrument
artefact. Left alone, a shared encoder would absorb it as chemistry, so the
model carries a learned technique offset (`AUX_OFFSET_INIT = 0.301`), added to
the *observed* affinity after the physics. It must not reach the intrinsic
quantities — `pkd_int`, `dH0`, `dS0`, `dCp` are what van't Hoff, Kirchhoff and
the linkage relations are built on, and a measurement bias inside them would
corrupt the thermodynamics rather than describe the instrument. There is a test
for exactly this (`test_aux_offset_never_reaches_the_intrinsic_quantities`).

**The residual scatter is 0.591 pKd.** That is the ceiling this data can buy.
Against an ITC replicate noise floor of 0.162, TSA's own precision is
sd ≈ 0.567 once ITC's share is removed in quadrature — about 3.5× noisier. Our
current live pKd error is ~0.62, so TSA labels disagree with ITC by nearly as
much as the model is currently wrong by. **TSA cannot push affinity RMSE much
below ~0.59 if it dominates the affinity signal.** Its value is chemical
breadth and ranking (Spearman 0.842), not label precision. The loss therefore
down-weights those rows by their variance ratio, `AUX_W_DEFAULT = 0.082`.

## 3. Four things that had to be fixed first

Merging naively would have silently invalidated the existing results.

**The splits would all have moved.** `T_holdout` holds out every temperature
except 37 °C, and its claim is that a direct model cannot learn a temperature
trend *even in principle* because training temperature has zero variance.
TSA measures at 25 °C too, so admitting those rows would have quietly turned
that split into `T_holdout_2temp` and taken the headline physics result with
it. `pH_holdout` trains at pH 7.0 only, and TSA also runs at 7.5.
`cold_compound` and `random_pair` hold out whole groups, and TSA shares 193 of
its compounds with ITC, so its rows would have revealed the very groups being
tested. And because `_group_holdout` shuffles `groups.unique()`, adding TSA
pairs would have reshuffled which compounds were held out at all.

The fix makes each split a **rule evaluated on every row**: `test` takes only
the ITC rows the rule selects, `train` takes the rows it rejects from both
techniques, and group selections are drawn from the ITC rows alone. An
auxiliary row the rule selects is used by neither side. Verified: on an
ITC-only frame the new logic reproduces the old masks **bit-identically across
6 seeds × 6 splits × 3 parts (108 masks)**.

**The label statistics would have moved.** They are the loss denominators, the
zero-init head offsets and the constant baseline that `skill_vs_train_mean` is
scored against. TSA's pKd spread is 1.66 against ITC's 0.90, so folding it in
would have shifted every denominator. Statistics are now computed from ITC
train rows only, and are identical to the ITC-only dataset on all six splits.

**`n_factor` resolved to the wrong column.** `col(raw, "nfactor")` matches by
squashed substring, and `"Dilution factor"` squashes to `"dilutio|nfactor"`.
TSA rows would have taken the titration dilution factor as their binding
stoichiometry. It is empty in TSA, so this produced NaN by luck rather than by
design. Guarded explicitly; ITC's real `N factor` column still resolves.

**The build crashed on its own diagnostics.** PLBD's enthalpy header is
`Δ H b,obs [kJ/mol]`; printing it to a cp1252 Windows console raises
`UnicodeEncodeError`.

## 3b. The offset must be fixed, not learned

The first implementation made the offset a free parameter initialised at the
measured +0.301. It does not stay there — it decays to about zero:

```
epoch    0   aux_offset +0.298
epoch  150   aux_offset +0.132
epoch  300   aux_offset +0.050
epoch  600   aux_offset -0.007
```

That is an identifiability failure, not a training artefact. The offset's
gradient comes from auxiliary rows alone — ITC rows contribute none, since
`m_aux` is zero there. And for the **536 of 729 TSA compounds that ITC never
measured**, the offset is perfectly confounded with that compound's own
intrinsic affinity: the encoder can fit the TSA label either as
`pkd_int + 0.301` or as `pkd_int' + 0`, and nothing distinguishes them. Only
the 193 shared compounds carry any information about the offset, and they are
outvoted. A free offset therefore collapses and the technique bias goes back
into the encoder — exactly what the term was added to prevent.

The direct measurement is much better determined than the fit: 608 paired
cells with sd 0.591 give a standard error of **0.024**. So the offset is now
a fixed buffer at the measured value, which the optimiser cannot touch
(`learn_aux_offset=True` restores the old behaviour for comparison). This is
the same logic as rung C pinning the stoichiometries rather than fitting them
where the data cannot support it.

## 4. What the merge costs

Compound protonation coverage is diluted, because the protonation tables
describe 269 compounds and the merged set has 735:

| | ITC only | merged |
|---|---|---|
| pKa-live **fraction** of rows | 69.4% | 45.4% |
| pKa-live **count** of rows | 844 | **4,636** (5.5×) |

Both numbers matter. The fraction gets worse; the absolute number of rows the
proton linkage can act on grows 5.5×. The Zn site fares much better — it is a
per-protein quantity, so coverage is 9,636 of 10,217 rows (94%), and the Zn
linkage goes from ~1,064 live rows to 8,556. Buffer ionisation reaches 96%.

Training rows per split, after the rules above:

| split | ITC train | merged train | factor | test (unchanged) |
|---|---|---|---|---|
| random_pair | 814 | 9,513 | 11.7× | 240 |
| cold_compound | 810 | 9,223 | 11.4× | 244 |
| buffer_holdout | 905 | 7,793 | 8.6× | 131 |
| T_holdout | 821 | 9,168 | 11.2× | 231 |
| T_holdout_2temp | 968 | 9,934 | 10.3× | 59 |
| pH_holdout | 865 | 8,872 | 10.3× | 178 |

### What the weight does to the balance

`w_aux` comes from the measured noise ratio alone — it was not tuned. It
happens to land the two techniques at roughly equal influence on the affinity
term, which is a reassuring place for an untuned constant to land:

| split | ITC labels | aux labels | aux effective | aux share | share at w=1 |
|---|---|---|---|---|---|
| random_pair | 812 | 8,699 | 710 | 46.7% | 91.5% |
| cold_compound | 807 | 8,413 | 687 | 46.0% | 91.2% |
| buffer_holdout | 900 | 6,888 | 562 | 38.5% | 88.4% |
| T_holdout | 816 | 8,347 | 681 | 45.5% | 91.1% |
| T_holdout_2temp | 963 | 8,966 | 732 | 43.2% | 90.3% |
| pH_holdout | 860 | 8,007 | 654 | 43.2% | 90.3% |

Unweighted, TSA would carry ~91% of the affinity signal on every split, and
the ITC labels the physics is calibrated against would be a rounding error.
`w_aux` has **not** been swept — it is a principled default, not a validated
optimum, and the same caveat that applies to `w_dh` and `dCp_weight` applies
here.

## 5. Verification

- The ITC half of `plbd_merged.parquet` is identical to `plbd_itc.parquet`
  row-for-row on all 31 shared columns (only `itc_id`→`exp_id` and the new
  `technique` column differ). The re-fetched `experiment_itc` reproduces the
  original 1,217 rows exactly.
- Test-set identity is **asserted at run time** by
  `experiments/tsa_merge_ab.py`, which refuses to report if any test set moved.
- Label statistics match the ITC-only dataset on every split.
- ΔH labels on auxiliary rows: 0.
- 146 tests pass.

## 6. How the comparison is set up, and its one weakness

`experiments/tsa_merge_ab.py` trains both arms through the same `train_one`,
on the same splits, at the same seeds, and asserts the test sets are identical
before reporting. The ITC arm is re-run rather than quoted, so the two numbers
differ only in the training data.

Both arms use the **default** hyperparameters (hidden 64, depth 2, dropout 0.2,
wd 1e-4, lr 3e-3). The published ladder instead tuned per (split, rung) over a
six-point grid, so these ITC numbers are not the ladder's numbers. More
importantly, the merged arm has 11x the training rows, and the right capacity
and regularisation for 9,000 rows is almost certainly not the right one for
810. **A loss for the merged arm at fixed defaults would therefore be
ambiguous** -- it could be the data or it could be the tuning -- and the honest
follow-up in that case is a grid search on the merged arm, not a conclusion.
A win at fixed defaults, by contrast, is clean: the merged arm would be
winning while under-tuned.

## 7. Does it actually help?

Two splits, two rungs, three seeds, identical test sets (asserted).

### Run 1: with the offset left free to be learned

`results/tsa_merge_ab_learned_offset.json`

| split | rung | ITC-only | merged | delta |
|---|---|---|---|---|
| T_holdout | A_direct | 0.691 ±0.020 | **0.622** ±0.010 | **−0.070** |
| T_holdout | D_physics_learned | 0.642 ±0.005 | **0.614** ±0.013 | **−0.028** |
| cold_compound | A_direct | 0.687 ±0.018 | 0.883 ±0.038 | +0.195 |
| cold_compound | D_physics_learned | 0.656 ±0.059 | 0.937 ±0.048 | +0.281 |

Merging helps where the test compounds were seen in training and hurts badly
where they were held out. The ranking metric says why:

| split | rung | Spearman | R² |
|---|---|---|---|
| T_holdout | A_direct | 0.708 → **0.758** | 0.446 → 0.552 |
| T_holdout | D_physics_learned | 0.763 → **0.765** | 0.523 → 0.563 |
| cold_compound | A_direct | 0.587 → **0.609** | 0.258 → −0.226 |
| cold_compound | D_physics_learned | 0.594 → **0.649** | 0.319 → −0.381 |

**Spearman improved on all four cells** while RMSE and R² collapsed on the
held-out compounds. Run 2 shows what that combination actually is, and it is
not what it looked like.

### Run 2: with the offset fixed at the measured +0.301

`results/tsa_merge_ab.json`. Because `RMSE^2 = bias^2 + residual_variance`,
recording the bias separates a calibration shift from genuinely worse
predictions. It is the residual variance that moved:

| split | rung | arm | RMSE | bias | resid sd | Spearman |
|---|---|---|---|---|---|---|
| cold_compound | A_direct | ITC-only | 0.687 | −0.180 | 0.663 | 0.587 |
| | | merged, learned offset | 0.883 | — | — | 0.609 |
| | | merged, pinned offset | 0.947 | −0.303 | 0.898 | **0.635** |
| cold_compound | D_physics_learned | ITC-only | 0.656 | −0.134 | 0.642 | 0.594 |
| | | merged, learned offset | 0.937 | — | — | 0.649 |
| | | merged, pinned offset | 0.875 | −0.146 | 0.863 | **0.690** |
| T_holdout | A_direct | ITC-only | 0.691 | −0.287 | 0.629 | 0.708 |
| | | merged, learned offset | 0.622 | — | — | 0.758 |
| | | merged, pinned offset | 0.666 | −0.320 | 0.585 | 0.739 |
| T_holdout | D_physics_learned | ITC-only | 0.642 | −0.002 | 0.642 | 0.763 |
| | | merged, learned offset | 0.614 | — | — | 0.765 |
| | | merged, pinned offset | 0.616 | −0.018 | **0.616** | **0.771** |

**The prediction was wrong, and section 7's first reading of run 1 with it.**
The damage on `cold_compound` is not a calibration shift. Bias barely moves on
the physics rung (−0.134 → −0.146); the residual sd goes 0.642 → 0.863, a 34%
increase, and that is the whole of it. The negative bias is a pre-existing
property of a group holdout — held-out compounds are pulled toward the
training mean — and it is present in the ITC-only arm too. Pinning the offset
did not rescue RMSE: 0.937 → 0.875 on the physics rung but 0.883 → 0.947 on
the direct one, and with a seed spread of ±0.09 on the merged arm those two
runs are not distinguishable at three seeds.

What the pinned offset *did* do is improve ranking further, 0.649 → 0.690.

So the honest decomposition is the reverse of what run 1 suggested:

- **Effect 1, calibration: negligible.** Worth keeping the pinned offset for
  the ranking gain and because the measurement is sound, but it is not what
  was breaking `cold_compound`.
- **Effect 2, noisier supervision: the whole story.** Residual variance rises
  34% on held-out compounds and *falls* on `T_holdout`. The difference is
  whether the test compound appears in training at all. On `T_holdout` the
  encoder has ITC labels for every test compound and TSA only sharpens the
  pair-level estimate, so variance drops. On `cold_compound` the
  structure-to-affinity map is all the model has, and that map is now fit
  mostly to labels with sd 0.567 instead of 0.162. Section 2 named this
  ceiling; it is what we hit.

### What this means

| claim | verdict |
|---|---|
| TSA improves ranking | **Yes**, every split and rung, 12/12 cells. +0.096 at best |
| TSA improves accuracy on seen compounds | **Yes**, `T_holdout` −0.026, resid sd 0.642 → 0.616 |
| TSA improves accuracy on unseen compounds | **No**, `cold_compound` +0.22, resid sd +34% |
| the technique offset explains the loss | **No** — bias is flat; variance is everything |
| merging is worth it as configured | **Not for `cold_compound` accuracy** |

The next question is therefore `w_aux`, not the offset. If noisy supervision
is the mechanism, down-weighting auxiliary rows further should trade ranking
back for accuracy, and there should be a value that keeps the `T_holdout` gain
without the `cold_compound` loss. `w_aux = 0.082` was derived from the noise
ratio and never swept. That sweep is the experiment this run argues for.

One caveat throughout: three seeds, and the merged arm's `cold_compound`
spread is ±0.09. The signs above are consistent across both runs and both
rungs, but the magnitudes are not resolved to better than about 0.06.
