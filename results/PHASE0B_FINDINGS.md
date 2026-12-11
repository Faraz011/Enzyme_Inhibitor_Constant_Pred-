# Phase 0b findings — synthetic recovery and identifiability

Run 2026-11-30, CPU only, before any BindingDB data was obtained.
Reproduce with the three commands in the README "Running things" section.

**Headline: the architecture works, but two of the plans' assumptions need
revising before Phase 1.**

1. The thermodynamic decomposition is correctly implemented and exactly
   identifiable in the noiseless limit.
2. ΔCp is **not** identifiable at the real 0.44-log noise floor, with any
   temperature coverage. Branch A should be retired; go to Branch B.
3. The plans' "recovers ΔH₀/ΔS₀ within 20%" pass criterion is **diagnostically
   unsound** and silently passes the single-temperature case it was written to
   fail. Use Pearson r.
4. The pH layer helps **only** if the assay pH range brackets the pKa values.
   In a realistic pH 6.5–8.0 window it nearly doubles ΔG error. It must be
   gated on the audit's measured pH spread, not enabled by default.
5. Model C (physics layer) beats Model B (T, pH as input features) on every
   split, not just the extrapolation ones.

---

## 1. Correctness control — σ = 0

`run_identifiability_sweep.py`, grid A. Per-pair fit, 5 free parameters.

| σ | n_T | ΔG err (log) | ΔH₀ rel err | ΔH₀ r | ΔCp r |
|---|---|---|---|---|---|
| 0.0 | 1 | **0.0000** | 0.2344 | **0.0090** | n/a (constant) |
| 0.0 | 2 | 0.0579 | 0.0109 | **0.9994** | 0.0168 |
| 0.0 | 4 | 0.0000 | 0.0001 | **1.0000** | **1.0000** |
| 0.0 | 8 | 0.0000 | 0.0004 | 1.0000 | 1.0000 |

Two things are established here.

**The implementation is correct.** With ≥4 temperatures and no noise, all five
parameters recover exactly (r = 1.0000). The forward model, the constrained
heads and the optimiser are all sound, so every failure below is
information-theoretic rather than a bug.

**The identifiability trap is real and exactly as predicted.** At n_T = 1,
σ = 0, ΔG recovers *perfectly* (0.0000) while ΔH₀ carries **zero** information
(r = 0.009). This is the flat direction `physics-loss-design.md` §5 describes:
at a single temperature only the combination ΔG = ΔH₀ − T·ΔS₀ is determined,
and any (ΔH₀ + T·c, ΔS₀ + c) gives identical likelihood. It reproduces to
four decimal places.

**n_T = 2 cannot identify ΔCp even with perfect data** (r = 0.017 at σ = 0).
Three thermodynamic parameters need at least three distinct temperatures. This
is a hard structural limit, independent of noise.

---

## 2. The 20% criterion is unsound — use Pearson r

Look down the n_T = 1 column of grid A:

| σ | n_T | ΔH₀ rel err | ΔH₀ r |
|---|---|---|---|
| 0.0 | 1 | 0.2344 | 0.0090 |
| 0.1 | 1 | 0.2359 | 0.0155 |
| 0.2 | 1 | 0.2359 | 0.0117 |
| 0.44 | 1 | 0.2395 | 0.0036 |

The relative error is **flat at ~0.235 regardless of noise**, because with no
temperature signal the fit simply never moves ΔH₀ away from its initialisation
(−40 kJ/mol, the population mean). The "error" is just the spread of the true
ΔH₀ distribution. It looks like a near-pass while the parameter is pure noise.

Worse, it *beats* the honest multi-temperature case: at σ = 0.44, n_T = 1
scores 0.2395 while n_T = 2 scores 0.3048 — the configuration carrying real
information scores worse on the plans' own metric.

This is why the first run of `run_synthetic_recovery.py` reported the
single-T arm apparently outperforming the multi-T arm on ΔH₀. The metric, not
the physics, was at fault.

> **Action:** replace the Phase 0b / Phase 4 pass criterion
> "recovers ΔH₀/ΔS₀ within 20%" with "ΔH₀ Pearson r > 0.8 against ground
> truth, and ΔH₀ r < 0.1 in the single-T control". Relative error against a
> quantity whose population mean is a good guess is not a recovery test.
> The same applies to ΔS₀, which is derived and crosses zero, making its
> relative error meaningless — report absolute error or r.

---

## 3. ΔCp is unidentifiable at the real noise floor — retire Branch A

Grid A at σ = 0.44, and grid C comparing a 3-parameter to a 2-parameter fit:

| n_T | ΔCp r (σ=0.44) |
|---|---|
| 2 | 0.0015 |
| 4 | 0.2407 |
| 8 | 0.2302 |

ΔCp recovery does not improve past 8 temperatures and never exceeds r ≈ 0.24.
And fitting it is free but useless — grid C, σ = 0.44:

| case | ΔG err (log) | ΔH₀ rel err | ΔH₀ r | fit RMSE vs truth |
|---|---|---|---|---|
| n_T=2, 3-param | 0.2221 | 0.3048 | 0.6639 | 0.3043 |
| n_T=2, 2-param | 0.2261 | 0.3090 | 0.6640 | 0.3043 |
| n_T=4, 3-param | 0.1631 | 0.2949 | 0.6549 | 0.2356 |
| n_T=4, 2-param | 0.1591 | 0.2946 | 0.6554 | **0.2292** |
| n_T=8, 3-param | 0.1114 | 0.2350 | 0.7391 | 0.1677 |
| n_T=8, 2-param | 0.1126 | 0.2354 | 0.7411 | **0.1647** |

The two models are indistinguishable on every metric, and the 2-parameter fit
is marginally *better* on held-out truth at n_T ≥ 4 — it spends no capacity on
an unidentifiable direction.

> **Action: this changes the decision gate.** `stage2` §3 sends >15% multi-T
> coverage to Branch A (full ΔH₀, ΔS₀, ΔCp). That branch should be retired
> regardless of what the audit measures: at a 0.44-log noise floor ΔCp is not
> recoverable, so Branch A buys an extra head and the ΔCp ≤ 0 activation for
> no return. Default to **Branch B (ΔH₀, ΔS₀, ΔCp ≡ 0, linear van 't Hoff)**
> whenever multi-T coverage clears 5%.
>
> Keep ΔCp in `physics.py` — it costs nothing, the maths is already tested, and
> it becomes identifiable in the replicate-rich regime below.

---

## 4. Replicates, not temperature coverage, buy down the noise floor

Grid B, σ = 0.44, n_T = 4, varying independent repeats of the condition grid:

| replicates | records/pair | ΔG err (log) | ΔH₀ rel err | ΔH₀ r | ΔCp r |
|---|---|---|---|---|---|
| 1 | 16 | 0.1631 | 0.2949 | 0.6549 | 0.2407 |
| 3 | 48 | 0.0964 | 0.1739 | **0.8407** | 0.3579 |
| 10 | 160 | 0.0554 | 0.0956 | **0.9412** | **0.6190** |

Three independent replicates per condition is the point at which per-pair ΔH₀
recovery becomes trustworthy (r = 0.84), and at ten even ΔCp becomes partially
identifiable (r = 0.62). Noise averages down as 1/√n, and that is the only
lever that works at fixed temperature coverage.

> **Action: the audit must measure replicate depth, not just condition
> diversity.** `stage2` §3 counts `pairs_ge2_distinct_T` and
> `pairs_ge2_distinct_pH`. Add the distribution of records per
> *(pair, T, pH)* cell — repeat measurements of the same pair at the same
> condition from different papers. BindingDB has these by design (that is the
> stated reason for choosing it), and they are what `L_multi` actually
> exploits. `src/audit.py` has been extended to report this.

---

## 5. The pH layer is a liability unless the assay pH brackets the pKa values

`run_ph_identifiability.py`. n_T = 4, n_pH = 3, σ = 0.44, 2000 pairs. True
pKa₁ ∈ [4.0, 6.5], pKa₂ ∈ [7.5, 10.0]. "pH layer OFF" means f(pH) = 1 for
every record — misspecified against pH-dependent data, but two fewer heads.

| assay pH window | pH layer | ΔG err (log) | ΔG r | ΔH₀ r | pKa₁ mae | pKa₂ mae |
|---|---|---|---|---|---|---|
| 6.5–8.0 | ON | 0.2252 | 0.8823 | 0.6369 | 1.7602 | 1.3898 |
| 6.5–8.0 | **OFF** | **0.1223** | **0.9944** | 0.6368 | n/a | n/a |
| 5.5–9.0 | ON | 0.1721 | 0.9812 | 0.6368 | 0.6700 | 0.4363 |
| 5.5–9.0 | OFF | 0.1762 | 0.9898 | 0.6368 | n/a | n/a |
| 4.0–10.0 | **ON** | **0.1812** | 0.9854 | 0.6369 | **0.2715** | **0.2718** |
| 4.0–10.0 | OFF | 0.2633 | 0.9806 | 0.6368 | n/a | n/a |

Effect of *enabling* the layer on ΔG recovery: **+84% error** in the narrow
window, −2% (a wash) in the plan's window, **−31% error** in the wide window.
The crossover is exactly where the observed pH range begins to bracket the two
pKa values.

In the narrow window the fitted pKa errors (1.76, 1.39) are *worse than the
initialisation* — the heads move away from truth, absorbing label noise and the
ΔG offset, because a two-parameter bell curve is unconstrained by three points
clustered near its flat maximum. The pH correction and the ΔG baseline are
confounded, so the damage lands on ΔG.

Note ΔH₀ r is 0.6368–0.6369 in all six rows: the pH layer has no effect on
temperature-direction identifiability. The two sub-problems are cleanly
separable, which is convenient — they can be gated independently.

**This explains why the headline `run_synthetic_recovery.py` run fails its ΔG
criterion** (0.455 log units in the multi-T arm) while the controlled sweep
reaches 0.163 at the same noise and temperature coverage. The plan's spec
samples only 2–3 pH values from [5.5, 9.0], which leaves the pKa heads
under-determined. The physics is fine; the condition design is not.

> **Action:** gate the pH layer on the audit. If BindingDB's Ki pH
> distribution (p1–p99 from `audit.py`) spans less than roughly 3 units, ship
> v1 without the Dixon–Webb layer and keep pH as a masked feature only. Revisit
> only for the subset of pairs with genuinely wide pH coverage — which is also
> the only subset where the pH-extrapolation claim in `stage2` §7 is testable.
> On present evidence the pH-extrapolation claim is the weaker of the two
> headline claims and temperature extrapolation should lead the paper.

---

## 6. The shared encoder rescues ΔH₀ — and C beats B everywhere

`run_encoder_recovery.py`. 3000 pairs, 8 temperatures × 3 pH each, σ = 0.44,
3 seeds. Train on 80% of pairs with T ∈ [288, 303.5] K only; test on the four
cells. RMSE against **noiseless** truth, so the 0.44 noise floor is not a
lower bound here.

| split | B (T, pH as features) | C (physics layer) | change |
|---|---|---|---|
| in-distribution | 0.1855 ± 0.0019 | **0.1773 ± 0.0009** | −4.4% |
| T-extrapolation | 0.2713 ± 0.0115 | **0.2050 ± 0.0057** | **−24.4%** |
| cold-pair | 0.8273 ± 0.0270 | **0.6234 ± 0.0365** | **−24.6%** |
| cold-pair + T-extrap | 0.8516 ± 0.0233 | **0.6257 ± 0.0339** | **−26.5%** |

Parameter recovery by the shared encoder:

| quantity | value |
|---|---|
| ΔG r | 0.9691 ± 0.0030 |
| ΔG median err | 0.1398 ± 0.0016 log units |
| ΔH₀ r | 0.6611 ± 0.0146 |
| ΔH₀ median rel err | 0.1466 ± 0.0101 |
| ΔS₀ r | 0.7759 ± 0.0266 |
| pKa₁ / pKa₂ r | 0.8614 / 0.8532 |
| **ΔCp r** | **0.1073 ± 0.1882** |

Two conclusions.

**Parameter sharing substitutes for per-pair replicates.** The encoder reaches
ΔH₀ rel err 0.147 from 4 usable temperatures per pair, where the per-pair fit
needed 3 replicates (48 records/pair) to reach 0.174. One mapping constrained
by 3000 pairs is worth roughly three replicates per pair. This is the strongest
argument for the architecture and it is not made in any of the four plans.

**ΔCp stays unrecoverable even with sharing** (r = 0.11 ± 0.19, sd larger than
the mean). Independent confirmation of §3.

### Caveat — this is an upper bound

The embedding is informative by construction: true parameters are a smooth
deterministic function of `z`. Real ESM-2 + ChemBERTa embeddings may not
determine the thermodynamic parameters at all, and `CatPred`'s ablation is a
warning here — substrate-only features already give R² 0.525 on Ki, meaning
the enzyme representation contributes almost nothing. So treat these numbers
as "what the architecture can do if the representation is adequate", not as a
forecast of BindingDB performance.

### On the "no random-split win" framing

`stage2` §1 says plainly: *"Not claimed: a higher random-split R²."* On this
synthetic task C wins in-distribution too, by 4.4%. That is expected — the
forward model is correctly specified, so the physics layer is a pure
restriction toward the truth with no misspecification cost. On real data the
cost is real (effective pKa values absorbing several ionisable groups,
non-equilibrium assays, a ΔCp that genuinely varies with T), and that is what
usually loses the random split. **Keep the modest framing in the paper.** The
synthetic win is evidence the layer is not inherently a handicap, not evidence
it will win on BindingDB.

---

## 7. What this means for Phase 1

| Plan item | Revision |
|---|---|
| Decision gate Branch A (>15% → 3-param) | retire; default to Branch B above 5% coverage |
| Pass criterion "ΔH₀/ΔS₀ within 20%" | replace with Pearson r > 0.8, plus r < 0.1 on the single-T control |
| ΔS₀ relative error | not a usable statistic (crosses zero); use absolute error or r |
| Audit metrics | add replicate depth per (pair, T, pH) cell, and the pH p1–p99 spread |
| pH / Dixon–Webb layer | gate on measured pH spread; off by default if the span is < ~3 units |
| pH-extrapolation claim (§7) | demote; testable only on the wide-pH subset. Lead with temperature extrapolation |
| `L_multi` weight | raise its priority — it is the term that exploits replicates, and replicates are the only lever that works |
| Ablation ladder B vs C | keep as the central comparison; it is measurable and C wins here |
| Architecture | unchanged, and now validated end to end |
| Cheng–Prusoff bridge (§3 of the loss design) | **not buildable** — BindingDB has no Km or [S] column (§9) |
| Thermodynamic layer | **not buildable** — 283 multi-T pairs, 38 sequences (§10) |
| Dedup rule (§4) | add "same publication" to the key, or replicates are destroyed (§8) |
| Audit snippets (§3) | fix the `Temp (C)` unit-suffix parse or they report 0% coverage (§9) |

---

## 8. Phase 1 addendum — the deduplication rule as written destroys `L_multi`

Found while implementing `src/preprocess.py` against real data, and serious
enough to record here.

`stage2` §4 specifies: *"Same pair + same T + same pH + same source → median-aggregate."*
Applied literally, that rule is self-defeating. Missing conditions are imputed
first (25 °C, pH 7.4 — also §4), so for any pair whose conditions were never
recorded, T and pH are **identical by construction**, and the key collapses
every independent measurement of that pair into a single median.

Measured on the real PDSP Ki subset (27,715 rows, 0% condition coverage):

| | rule as written | publication added to the key |
|---|---|---|
| rows out | 16,515 | **24,060** |
| rows in replicate pairs | **0** | **11,274** |
| rows merged away | 11,179 | 3,634 |
| retention | 59.6% | 86.8% |

The rule as written leaves **exactly one record per pair** — which is precisely
the state `experiment-plan.md` §1 condemns in CatPred-DB:

> *"CatPred deduplicated to one value per pair, which destroyed whatever
> replicate structure BRENDA had."*

And §4 of this document showed replicate depth is the strongest lever
available: three replicates lift per-pair ΔH₀ recovery from r = 0.65 to
r = 0.84. Losing replicates loses the term the architecture leans on hardest.

**Fix implemented.** The dedup key now includes the publication identifier
(`Article DOI`, falling back to `PMID`). Two papers reporting the same pair are
independent replicates; two rows from the same paper at the same condition are
duplicates. Rows with no usable publication id get a unique sentinel, so the
default is to *preserve* rather than merge on absent metadata — 8,414 rows in
the PDSP subset fall into that category.

`tests/test_preprocess.py::test_replicates_from_different_papers_survive_dedup`
pins this, alongside `test_true_duplicates_from_one_paper_are_merged`.

### The matching bug on the other side: imputed conditions counted as real

Same family, found on the full export. The `L_multi` mask was computed as
`(n_distinct_T >= 2) | (n_distinct_pH >= 2)` over the condition columns — but
*after* imputation. Missing temperatures are filled with 25 °C, so a pair with
one record measured at 30 °C and one with no temperature at all presents two
distinct values and is counted as multi-condition.

On the full export that reported **4,594 multi-condition pairs** (21,126 rows).
After the fix: **514 pairs** (6,117 rows) — so **89% of the mask was imputation
artefact**. `L_multi` would have been asked to make one thermodynamic parameter
set reproduce a *fabricated* 25 °C default alongside a real 30 °C measurement,
penalising the model for failing to fit a number nobody measured.

Fixed by counting distinct values over observed rows only (`T_K.where(T_observed)`).
Pinned by `test_multi_mask_ignores_imputed_conditions`, plus positive controls
for two measured temperatures and two measured pH values.

The corrected figure cross-checks exactly against the audit, which counts
observed conditions by a different code path: 283 pairs with ≥2 measured
temperatures + 320 with ≥2 measured pH = 603, less 89 pairs that have both,
gives the 514 the pipeline reports. Two independent computations agreeing is
the reason to believe this one.

> **Note the pattern.** All three bugs in this section — the dedup key, this
> mask, and the `Temp (C)` unit suffix in §9 — are condition-and-replicate
> bookkeeping errors, and every one of them silently *changes the headline
> number* rather than crashing. Two inflated a signal, one erased it. Any
> reimplementation should assert on these three properties before trusting an
> audit figure.

> **Action for the plan:** amend the §4 rules table to
> "same pair + same T + same pH + same source + **same publication** →
> median-aggregate". This matters most for exactly the pairs the plan cares
> about, since condition metadata is sparsest where replicates are most needed.

---

## 9. Schema facts from the real export (640 columns)

Measured on `BindingDB_All_202611_tsv.zip`, md5-verified.

**The Cheng–Prusoff bridge is not buildable from BindingDB.** Searching all
640 headers:

| pattern | columns found |
|---|---|
| `km`, `michaelis` | **0** |
| `substrate` | **0** |
| `kcat` | **0** |
| `assay` (as an id) | **0** |
| `koff` | 1 — `koff (s-1)` |
| `kon` | 1 — `kon (M-1-s-1)` |
| conditions | `pH`, `Temp (C)` |

`physics-loss-design.md` §3 needs `[S]` and `Km` to compute
`IC50 = ([S] + Km) / (Km/Kic + [S]/Kiu)`, and neither exists. This is
`stage2` Risk 2 realised, and its fallback stands: *"Drop the Cheng–Prusoff
bridge from v1. It was the data-scarcity attack, not the core claim."*

Worth being explicit about the knock-on, because it is larger than Risk 2
suggests: the research brief §8 recommends candidate project #2 — *"Cheng–Prusoff /
harmonic-mean-constrained joint Ki + IC50 model"* — and lists its data as
*"CatPred-DB Ki + ChEMBL IC50 with [S], Km metadata, ✅ public, downloadable
now."* That metadata is **not** in BindingDB. If the bridge is wanted, it has
to come from ChEMBL assay descriptions, where `[S]` and `Km` live in free text
and would need parsing — a separate project. Meanwhile `stage2`'s claim stands
on its own: it rests on the thermodynamic and pH layers, not the bridge.
The `ic50()` function and its three limit tests stay in `physics.py`; they cost
nothing and are already verified.

**Incidental: `koff` and `kon` are present.** The research brief §8 rates
candidate project #1 (kon/koff/residence time) *"Highest — zero prior work"*
but blocks it on *"Raw sensorgram traces — needs instrument access — check
dept."* BindingDB carries both rate constants directly. That is not the same
as raw sensorgrams — no time courses, so a PINN on the Langmuir ODE is still
out — but it is enough for *static* residence-time prediction
(`residence time = 1/koff`). Coverage is in `data/audit_report.json`
(`has_koff`, `has_kon`); if it is a few thousand rows, project #1 may be
viable from public data without any SPR access. Worth a look once the
headline project is moving.

### ⚠ Parsing trap: `Temp (C)` carries a unit suffix

BindingDB writes temperatures as **`"25.00 C"`**, not `"25.00"`. The audit
snippet in `stage2` §3 and `experiment-plan` §3 both do:

```python
pd.to_numeric(ki["Temp (C)"].astype(str).str.lstrip("<>"), errors="coerce")
```

which strips *leading* censoring operators but leaves the trailing `" C"`, so
`pd.to_numeric` returns `NaN` for **every** temperature. The first run of this
audit consequently reported:

```
has_T                      0.0000
pairs_ge2_distinct_T       0
BRANCH C: thermodynamic layer NOT identifiable
```

All of which was false. The raw column is populated in 33,161 of 622,822 Ki
rows — **5.32%** — consistent with the ~4% the plan cites for EF-UniKP. Taken
at face value the bug would have retired the thermodynamic layer, and with it
the paper's headline claim, on a string-formatting error.

`numeric()` now extracts the first number in the field with a regex rather than
casting the whole string, which handles `">100"`, `"<0.5"`, `"25.00 C"`,
`"1,000"` and `"1.5e-3"` alike. Pinned by
`tests/test_audit.py::test_numeric_strips_unit_suffixes`.

> **Action for the plan:** correct the audit snippets in `stage2` §3 and
> `experiment-plan` §3. Anyone running them as written will conclude that
> BindingDB has no temperature data at all. Observed values are discrete and
> plausible — 25, 37, 4, 30, 22 °C — so the units are consistent; only the
> suffix needs handling. Note also that a range like `"20-25"` would yield its
> lower bound, so check for ranges before trusting the spread.

**Other schema facts.** 50 repeated target-chain blocks (`... Sequence 1..50`);
chain 2 non-empty in 0.08% of Ki rows, so "single-chain only for v1" costs
almost nothing. `Date of publication` is populated, so the temporal split is
viable. `Curation/DataSource` is present, so source-stratified analysis is
possible; there is no per-assay identifier.

---

## 10. Phase 0 result — the decision gate says Branch C

Audited `BindingDB_All_202611_tsv.zip` (md5-verified), 3,228,554 source rows.
Full numbers in `data/audit_report.json` and `results/condition_coverage.json`.

| metric | value |
|---|---|
| usable Ki rows | **622,787** |
| unique (sequence, SMILES) pairs | 492,253 |
| unique sequences / ligands | 3,813 / 254,677 |
| censored (`>`, `<`, `~`) | **12.98%** |
| rows with temperature | 33,161 (**5.32%**) |
| rows with pH | 37,167 (**5.97%**) |
| rows with both | 3.81% |
| **pairs with ≥2 distinct T** | **283 (0.06%)** |
| pairs with ≥3 distinct T | 12 |
| pairs with ≥2 distinct pH | 320 |
| pairs with ≥2 records | 71,774 (14.6%) |
| pairs from ≥2 publications | 22,628 (4.6%) |

The row count vindicates the plan: 622,787 Ki measurements against CatPred-DB's
11,929, a 52× increase, and 71,774 pairs with replicates against CatPred-DB's
**zero**. Those parts of `stage2` §2 are correct.

### The thermodynamic layer is not buildable

**283 multi-temperature pairs, 945 records, 38 unique sequences.**

That is the whole trainable set for a van 't Hoff decomposition. Thirty-eight
enzymes cannot train an encoder that generalizes to unseen ones — and
generalization *is* the contribution (the research brief §1 draws exactly this
line between "estimate" and "predict"). Only 0.96% of temperature-bearing
pairs have a second temperature, so this is not a coverage problem that a
bigger download fixes; measurements at two temperatures on the same pair are
simply not what medicinal-chemistry papers report.

This is `stage2` Risk 1 realised, and its fallback is the right move:
*"Drop thermodynamic layer; pH layer + consistency only. Claim narrows but
survives."*

### Consequences for the claims

| claim (`stage2` §1, §7) | status |
|---|---|
| Temperature extrapolation | **dead** — 283 pairs / 38 sequences |
| pH extrapolation | **very weak** — 320 pairs with ≥2 pH |
| Scaffold / cold-target generalization | alive — 254,677 ligands, 3,813 sequences |
| Data efficiency | alive |
| Physical consistency (sign/range bounds) | alive, but bounds on ΔG only |
| Heteroscedastic uncertainty | **strongest surviving option** |

The pH layer is still worth enabling *across* pairs: 37,167 rows carry pH with
a p1–p99 span of 3.80 units, and §6 showed a shared encoder substitutes for
per-pair depth. But §5 showed a ~3.8-unit window is the regime where the layer
is a wash rather than a win, so expectations should be low.

### Data-quality notes

- Temperature `max = 293.15` is a Kelvin value in a Celsius column, and `min = 0.00`
  is implausible. `preprocess.py` resets out-of-range conditions and clears
  their observed-flag rather than trusting them.
- Only 30 distinct temperature values exist; 25 °C accounts for 12,881 rows and
  37 °C for 5,826. The distribution is near-degenerate, which independently
  rules out temperature extrapolation.
- 12.98% of Ki values are censored — a large enough share that discarding them
  silently would bias the label distribution toward tighter binders.
- `multichain_frac` is 4.77% on the full export (vs 0.08% in PDSP), so the
  single-chain v1 filter costs ~5% here.
- 7.57% of sequences exceed ESM-2's 1,022-token context.

> **Recommended pivot.** The architecture is validated (§6) and the data is
> excellent in volume; it is specifically *condition* metadata that is absent.
> The defensible contribution on this data is the **replicate / uncertainty**
> axis rather than the thermodynamic one: 22,628 pairs measured in ≥2
> independent publications is a large, genuinely novel supervision signal that
> CatPred-DB cannot offer at all, and CatPred's own ablation says uncertainty
> is where the gains are (R² 0.639 → 0.78 on its lowest-uncertainty quartile).
### Checked before abandoning thermodynamics: no endpoint rescues it

ITC and SPR experiments essentially always record temperature, and they report
**Kd** rather than Ki — so the thermodynamic layer might have been buildable on
a different endpoint. It is not. Scanning all four
(`results/endpoint_coverage.json`):

| endpoint | rows | pairs | % with T | % with pH | pairs ≥2 distinct T | **sequences in them** |
|---|---|---|---|---|---|---|
| Ki | 622,787 | 492,253 | 5.32% | 5.97% | 283 | **38** |
| Kd | 132,114 | 92,936 | **1.84%** | 3.05% | **18** | **14** |
| IC50 | 2,223,280 | 1,745,307 | 6.72% | 7.35% | 1,352 | **105** |
| EC50 | 270,791 | 213,072 | 5.44% | 2.77% | 307 | 11 |

**Kd is the worst of the four**, not the best — the ITC/SPR intuition is simply
not borne out by what BindingDB records. IC50 is the richest at 1,352 multi-T
pairs, but across only 105 sequences, and IC50 is the wrong target on physical
grounds: the research brief §2 is explicit that it is *"an assay readout, not a
constant"* and *"a property of the experiment"*, so a van 't Hoff
decomposition of IC50 would be fitting assay conditions, not thermodynamics.

Pooling every endpoint gives ~1,960 multi-T pairs over a partly overlapping
few-hundred sequences. Still far short of what an encoder needs to generalize
to unseen enzymes.

> **This is a negative result worth reporting in its own right.** BindingDB is
> *the* large public source that records assay conditions — its own paper makes
> that claim, and `stage2` §2 selected it for exactly that reason. Measuring
> 0.06–0.08% multi-temperature pair coverage across all four endpoints, on
> 3.2 million rows, establishes that generalizable thermodynamic decomposition
> of binding constants is not currently possible from public data at all. Both
> plans already argue that honest non-identifiability reporting is a
> contribution (`physics-loss-design` §5, `stage2` §4b); this is the data-level
> version of that argument, and it is a genuine finding rather than a failure.
> It also explains, from the data side, why nobody has published the PINN-for-Ki
> paper the research brief identifies as an open gap.

---

## 11. The uncertainty pivot, audited — and it holds

Branch C retired the thermodynamic claim (§10), so the project pivots to the
replicate/uncertainty axis. That axis gets the same scrutiny before anything is
staked on it. `experiments/measure_label_noise.py`, run on the 563,731-row
cleaned table.

### Half the "replicates" are not replicates

| | pairs |
|---|---|
| pairs in ≥2 publications | 21,209 |
| agreeing to ≤0.01 log units | 11,536 (54.4%) |
| agreeing **exactly** (≤1e-9) | 9,768 (**46.1%**) |
| **genuine replicate pairs** | **9,673 (45.6%)** |

Pair 278 reports pKi 8.522879 under both `10.1016/s0960-894x(02)00438-9` and
`10.1021/jm030030n` — identical to seven decimal places. That is one
measurement reached via two references (a review citing an original, or one
curation of one assay), not two measurements. **Publication count overstates
independence by roughly 2×**, so the honest replicate set is 9,673 pairs, not
the 22,628 quoted in §10's recommendation.

### The noise matches the literature almost exactly

Among genuine replicates:

| statistic | measured | literature |
|---|---|---|
| fraction differing > 0.3 log units | **65.4%** | 65% |
| fraction differing > 1.0 log units | **29.2%** | 27% |
| pooled within-pair σ | 0.760 (upper bound) | 0.44 |
| pooled σ, all multi-pub pairs | 0.513 (lower bound) | 0.44 |
| split-half R², genuine only | 0.656 | ~0.13 |

The two σ estimates bracket the published 0.44 as they should: conditioning on
disagreement selects the noisy tail, while including propagated duplicates
dilutes it. Reproducing the 65%/27% curation-noise figures to within a point
is a strong check that the measurement itself is sound.

Split-half R² of 0.656 is far above the quoted 0.13. The difference is what is
being correlated: 0.13 comes from matched pairs of *individual* assay records,
whereas this correlates medians of publication-level halves, which averages
noise down. Both are right about different quantities — worth stating
precisely in the paper rather than claiming to have beaten a known figure.

### The decisive result: the noise is predictable from what the model sees

Variance in per-pair disagreement attributable to each feature. **ω² is the
bias-corrected statistic** — plain η² averages about `(k-1)/(n-1)` even for a
random grouping, which for a 289-group ligand split is 0.118 before any real
effect exists.

**(a) Available at inference — a σ-head can learn these**

| feature | ω² | η² | chance | groups |
|---|---|---|---|---|
| target sequence | **0.242** | 0.271 | 0.038 | 338 |
| ligand | **0.221** | 0.313 | 0.118 | 289 |
| affinity bin | 0.019 | 0.020 | 0.001 | 6 |

**(b) Metadata only — NOT available for a novel pair**

| feature | ω² | η² | chance |
|---|---|---|---|
| number of publications | 0.0005 | 0.0009 | 0.0004 |
| curation source | −0.0000 | 0.0002 | 0.0002 |
| censored flag | 0.009 | 0.009 | 0.0001 |

**About a quarter of label-noise variance is attributable to target identity
and a further fifth to ligand identity** — both visible to an ESM-2 +
ChemBERTa encoder. That is precisely the signal a heteroscedastic σ-head needs,
and it is what makes the pivot viable where the thermodynamic layer was not.

Affinity is *not* predictive (ω² 0.019), so tight binders are not measured more
reproducibly — worth stating, since it is a natural assumption.

### A correction to an earlier version of this analysis

The first run of this script reported publication count as a strong predictor
(5.39× spread) and curation source as moderate (2.29×). Both were artefacts:

- it compared **max − min**, which grows with sample size by construction, so
  pairs with more publications mechanically showed wider spread;
- it included the propagated duplicates, which are concentrated among
  two-publication pairs and drag their apparent noise down.

Using within-pair SD on genuine replicates only, the by-n_pub means are
0.492, 0.454, 0.507, 0.524, 0.484 — flat — and ω² falls to 0.0005. The
metadata effects are nil. This is good news twice over: the real signal sits in
features the encoder can see, and there is no metadata confound to leak.

### Censoring: 57,232 informative negatives that dropping would throw away

Resolving the censoring operator (not just a boolean flag) shows the two
directions are different kinds of statement:

| direction | rows | median Ki | median pKi | what it is |
|---|---|---|---|---|
| `>` — pKi upper bound | 57,232 | **10,000 nM** | 5.00 | "inactive at 10 µM" |
| uncensored | 488,639 | 70 nM | 7.16 | a measurement |
| `<` — pKi lower bound | 17,860 | 100 nM | 7.00 | "better than ~100 nM" |

The upper-bound group sits almost exactly at 10 µM — the standard screening
ceiling. These are **informative negatives**: a compound tested and found
inactive. Dropping them, which is the usual shortcut, removes 10% of the data
*and* every confirmed non-binder, biasing the label distribution toward actives
and teaching the model that weak binding does not exist. Treating them as exact
measurements is worse, since it trains the model to reproduce an assay limit.

Note the direction flips on unit conversion: `>` in Ki (nM) means the true Ki
is *larger*, i.e. weaker, so the reported **pKi is an upper bound**. A boolean
`censored` flag cannot express this, which is why `audit.py` now captures the
operator and `preprocess.py` emits `censor_dir`. `tobit_nll` in `losses.py`
implements the likelihood, and
`tests/test_uncertainty.py::test_tobit_upper_bound_rewards_predicting_below_the_bound`
is the test that would catch a flipped sign — which would otherwise train the
model to push predictions to the wrong side of the limit without crashing.

> **Action:** build the σ-head on (sequence, ligand) only, and do not feed
> publication count, curation source or censoring flags as inputs — they carry
> no signal and would not be available for a novel pair anyway. Use the 9,673
> genuine replicate pairs for calibration targets, and exclude propagated
> duplicates from both training weights and evaluation, or the model will be
> rewarded for predicting near-zero σ on pairs that merely look consistent.

---

## 12. Under Branch C the physics loss is empty — and that changes the framing

`physics-loss-design.md` §4 specifies four inequality penalties:

```
ReLU(dG(T_obs))                 # a real inhibitor binds: dG < 0
ReLU(pKa1 - pKa2 + 0.5)         # ordering
w_cp * ReLU(dCp)                # heat capacity sign
ReLU(pKi - 14) + ReLU(1 - pKi)  # assayable range
```

Branch C removes the thermodynamic decomposition, so take them in turn.

- **`ReLU(dCp)`** — gone with the ΔCp head (§3, §10).
- **`ReLU(dG)`** — **vacuous.** Without the decomposition, ΔG is not an
  independent quantity: ΔG = −2.303·R·T·pKi, so ΔG < 0 ⟺ pKi > 0. The
  assayable-range term already demands pKi ≥ 1, which is strictly stronger.
  Checked numerically across pKi ∈ [0.5, 14]: ReLU(ΔG) = 0 everywhere. The
  term can never fire.
- **`ReLU(pKa1 - pKa2 + 0.5)`** — applies only when the pH layer is on, and is
  better enforced *by construction* (predict pKa₁ and a positive gap) than by
  a penalty, per the project's own PCINN principle that hard constraints beat
  soft ones.
- **assayable range** — likewise better handled by an output activation than a
  loss term.

**Nothing non-trivial is left in the physics loss.** The surviving closed-form
physics is the Dixon–Webb pH layer, which §5 showed is a wash at BindingDB's
3.8-unit pH spread, plus unit conversions.

### The consequence for the paper's framing

The research brief §1 states the gap as *"No published work uses a
physics-informed neural network to predict Ki for enzyme–inhibitor pairs,"* and
the Nature Comp Sci positioning sentence was *"prior work integrates physics as
descriptors or architectural priors; we impose it as a differentiable
constraint."*

On Branch C there is no meaningful differentiable constraint left to impose.
Claiming a PINN would be a stretch that a referee would catch, and the project
should not be framed as one. The claim table now reads:

| claim | status |
|---|---|
| temperature extrapolation | dead (§10) — 283 pairs, 38 sequences |
| pH extrapolation | very weak — 320 pairs with ≥2 measured pH |
| physical consistency | **vacuous** — the only non-trivial bounds are gone |
| Cheng–Prusoff bridge | not buildable (§9) — no Km or [S] column |
| **calibrated uncertainty** | **validated (§11)** — ω² 0.24 target, 0.22 ligand |
| **censoring-aware training** | **validated** — 57,232 informative negatives |
| scaffold / cold-target generalization | alive, standard |
| data efficiency | alive, standard |

> **Recommended reframing.** Two honest papers are available here, and neither
> is a PINN paper.
>
> 1. **A data paper / negative result.** "Generalizable thermodynamic
>    decomposition of binding constants is infeasible from public data":
>    0.06–0.08% multi-temperature pair coverage across 3.2M BindingDB rows and
>    all four endpoints, 46% of apparent replicates being citation propagation,
>    no Km/[S] anywhere, plus the synthetic identifiability analysis showing
>    what coverage *would* be required (§1–§4: ΔH₀ recoverable at r=0.999
>    noiseless, r≈0.009 single-T, 3 replicates as the threshold). This explains
>    from the data side why the gap the brief identifies is still open. It is
>    genuinely useful to the field and nobody has published it.
> 2. **A calibrated-prediction paper.** A censoring-aware, heteroscedastic Ki
>    predictor whose σ is calibrated against cross-publication disagreement,
>    with the 9,673 genuine replicate pairs as the calibration target. CatPred
>    *filters* by uncertainty (R² 0.639 → 0.78 on its best quartile); predicting
>    calibrated σ directly, and handling the 13% censored rows correctly, is
>    the contribution. Useful for triage, which is what a medicinal chemist
>    actually wants.
>
> The two share all the infrastructure built here and could be one paper with
> the audit as motivation. What they should not do is keep the PINN framing.

---

## 13. First ladder results — the σ-head works, and one training trap

`src/train.py` on the random split, 200,000 rows (159,178 train / 20,347 val /
20,475 test), CPU featurization (Morgan 1024 + amino-acid composition), 10
epochs. 13.24% of training rows censored, 6.50% with measured pH.

| model | RMSE | R² | <1 log | NLL | cov@90 | ECE | sharpness | ρ(σ,\|err\|) | monotone |
|---|---|---|---|---|---|---|---|---|---|
| A baseline | **1.0112** | **0.5751** | 72.3% | 1.4302 | 90.1% | 0.0355 | 1.000 | — | — |
| B + conditions | 1.0136 | 0.5731 | 72.4% | 1.4326 | 90.2% | 0.0356 | 1.000 | — | — |
| C + heteroscedastic σ | 1.1125 | 0.4857 | 66.5% | 1.4772 | 86.3% | 0.0370 | 0.957 | **0.326** | **yes** |
| D + Tobit | 1.6243 | −0.0962 | 42.8% | 2.9431 | 100.0% | 0.3788 | **7.389** | — | — |
| E + pH layer | 1.1955 | 0.4062 | 63.4% | 1.5410 | 90.9% | **0.0056** | 1.196 | 0.252 | **yes** |

### The σ-head does what it is supposed to

Model C, RMSE within predicted-σ quartiles, most confident first:

| quartile | n | mean σ | RMSE | R² |
|---|---|---|---|---|
| q1 | 5,119 | 0.603 | **0.743** | **0.721** |
| q2 | 5,118 | 0.839 | 0.989 | 0.529 |
| q3 | 5,119 | 1.024 | 1.140 | 0.425 |
| q4 | 5,119 | 1.362 | 1.456 | 0.319 |

R² goes **0.486 overall → 0.721 in the most-confident quartile**, monotonically.
CatPred reports 0.639 → 0.78 by *filtering* on its own uncertainty estimate;
this is the same effect obtained by *predicting* calibrated σ, which is the
usable form — you can triage a novel pair, not just a measured one.

Model E is near-perfectly calibrated: **ECE 0.0056**, with coverage 50.5% /
90.9% / 95.3% against nominal 50 / 90 / 95.

### Two honest costs

**Heteroscedastic training trades accuracy for calibration.** C's RMSE (1.113)
is worse than A's (1.011) — the NLL down-weights hard examples, so the mean
fit degrades. Report both; the trade is worth it for triage but it is a trade,
not a free win.

**Naive conditioning adds nothing.** A and B are indistinguishable (1.0112 vs
1.0136). Expected, and worth stating: 94% of condition values are imputed, so
there is almost nothing for a condition feature to carry. The B-vs-C comparison
that was to be the paper's centrepiece is moot on this data for the same reason
the thermodynamic layer is.

### The trap: joint mean/variance training on a censored likelihood collapses

Model D drove σ to **7.389 = exp(2)**, exactly the `log_var` clamp ceiling,
giving 100% coverage, ECE 0.379 and R² −0.10. It is not a data problem.

The censored term `-log Φ(z)` **saturates** at log 2 ≈ 0.69 as σ grows, whereas
a Gaussian density keeps paying `log σ`. With 13% of rows being "inactive at
10 µM" (pKi ≈ 5) against a population mean of 7.16, a freshly initialised model
sees z = (5 − 6.9)/σ, costing −log Φ(−1.9) ≈ 3.55 at σ = 1 but only 0.92 at
σ = 7.4. Inflating the variance is far cheaper than learning that inactives
are weak, so the variance head becomes an escape hatch from fitting the mean.
Model C did *not* collapse, because with censoring handled naively every row
pays `log σ` and the variance stays honest.

**Fix — the two-stage ramp the plan already prescribes** (`physics-loss-design`
§4: *"physics terms on an untrained network just fight the data term"*; the
same logic applies to a variance head). Stage 1 trains the mean under a
**censored MSE** with the variance head frozen: an uncensored row pays its
squared error, and a censored row pays only when the prediction falls on the
wrong side of its bound, which is the information the bound carries. Stage 2
unfreezes σ and switches to the full likelihood. Implemented as
`train.py::warmup_loss` with `--warmup` (default 4 epochs), and pinned by four
tests including one asserting no gradient reaches `log_var` during stage 1.

> This is a known failure mode of joint heteroscedastic estimation, but the
> censored variant is sharper than the usual one because of the saturation, and
> it is worth a paragraph in the paper: anyone combining a Tobit likelihood
> with a learned variance will hit it, and 100% interval coverage looks like
> success on a calibration plot.

---

## 14. The two-stage ramp fixes the collapse — and exposes the next limit

Same setup as §13, with `--warmup 4`.

| model | RMSE | R² | NLL | cov@90 | ECE | sharpness | ρ(σ,\|err\|) | monotone |
|---|---|---|---|---|---|---|---|---|
| C (naive censoring) | **1.0268** | **0.5619** | 1.4808 | 82.7% | 0.0460 | 0.808 | 0.207 | yes |
| D (Tobit) | 1.0826 | 0.5130 | 1.5130 | 85.4% | **0.0271** | 0.919 | 0.159 | yes |
| E (+ pH layer) | 1.0775 | 0.5176 | 1.5279 | 83.4% | 0.0406 | 0.863 | 0.167 | yes |

**The collapse is gone.** Model D, before → after the ramp:

| | before | after |
|---|---|---|
| sharpness (mean σ) | 7.389 = exp(2) | **0.919** |
| R² | −0.0962 | **0.5130** |
| ECE | 0.3788 | **0.0271** |
| coverage @90 | 100.0% | 85.4% |
| RMSE | 1.6243 | **1.0826** |

The ramp also improved C on its own terms (R² 0.486 → 0.562; most-confident
quartile R² 0.721 → **0.749**), so it is not merely a rescue for the censored
variant — learning the mean before the variance is simply better.

### Two limits this exposes

**Stage 2 overfits within two epochs.** With the trunk unfrozen, train NLL
falls 1.31 → 0.88 while validation NLL rises 1.50 → 1.80. Early stopping keeps
the epoch-5 model, so the reported numbers are sound, but the σ head gets only
about two useful epochs — and ρ(σ,|err|) duly fell from 0.326 (§13) to 0.207.
A better-fitted mean leaves smaller, more homogeneous residuals, so there is
less for σ to explain, and the trunk spends stage 2 memorising rather than
letting σ learn.

Fix: in stage 2 train **only** the variance head (~513 parameters), with the
mean and trunk frozen. It cannot overfit 159k rows, and the mean is already
trained by then. `--stage2-sigma-only` is now the default; `--stage2-joint`
reproduces the overfitting behaviour for comparison.

**Coverage now under-shoots, because the errors are heavy-tailed.** All three
models cover 83–85% at a nominal 90% while their mean σ (0.81–0.92) sits
*above* the empirical noise floor of 0.44–0.51. So σ is not too small overall;
the error distribution simply has heavier tails than a Gaussian, and one scale
parameter cannot fit both the centre and the tails.

That is expected for pooled assay data — §11 measured 29.2% of genuine
replicate pairs disagreeing by more than a full log unit — and it is worth
noting that §13's apparently excellent ECE of 0.0056 came from a *larger* σ
(1.196) that over-covered the centre to compensate for the tails. Better ECE
there was partly luck, not better uncertainty.

> **Next step, principled rather than tuned:** replace the Gaussian with a
> **Student-t** likelihood (learned or fixed ν ≈ 3–5). It covers the tails
> without inflating the central interval, and the censored branch becomes the
> t-CDF instead of Φ. This is the right response to a measured heavy tail;
> widening σ until coverage hits 90% would be fitting the metric.

---

## 15. The σ-only stage 2 was the wrong fix — recorded because the numbers say so

§14 diagnosed stage-2 overfitting and prescribed training **only** the variance
head with the mean frozen. That removed the overfitting and made everything
worse:

| config | σ at q1 → q4 | span | ρ(σ,\|err\|) | ECE | cov@90 | monotone |
|---|---|---|---|---|---|---|
| no warm-up (§13) | 0.603 → 1.362 | **2.26×** | **0.326** | 0.0370 | 86.3% | yes |
| joint stage 2 (§14) | 0.607 → 1.014 | 1.67× | 0.207 | 0.0460 | 82.7% | yes |
| σ-only, linear head | 0.727 → 0.847 | **1.17×** | **0.034** | 0.0636 | 80.3% | **no** |

The relationship is monotone in the wrong direction: the more σ was free to
vary, the better it ranked errors, and freezing the trunk starved it.

**Why.** With the mean path frozen, `log_var` was a *single linear layer* on a
representation optimised to predict the mean. Nothing in that representation
need encode "how noisy is this pair", so a linear readout of it cannot express
input-dependent variance. σ collapsed to near-constant (span 1.17×), and a
near-constant σ cannot rank errors however well calibrated it is on average —
which is precisely the failure mode `calibration.py` reports
`spearman_sigma_error` to catch. RMSE stopped being monotone in σ, so the
triage claim fails outright under this configuration.

Note also that all three models in this run reported identical RMSE (1.0588)
for C and D: with the mean frozen after stage 1 and only σ trainable, the mean
*cannot* differ between censoring treatments. Identical accuracy across models
that should differ is itself the tell that the configuration had crippled the
comparison.

**Fix: give the variance its own trunk.** A small dedicated branch
(2 layers, hidden/4, ~80k parameters versus the mean trunk's ~1.1M) off the
shared enzyme–ligand representation, with `head_logvar` on top. Stage 2 then
trains that branch with the mean frozen: σ gets real capacity, the mean is
still protected from the variance escape hatch of §13, and the branch is small
enough not to memorise 159k rows. `model.variance_parameters()` defines the
set, and five tests pin it — including that the sets are disjoint from the mean
path, that freezing the mean leaves `head_mean.grad` None, and that σ actually
varies across inputs.

### The dedicated trunk helped but did not rescue the idea — all four configs

Giving σ its own branch recovered some of the lost variation (span 1.17× →
1.55×, ρ 0.034 → 0.158, monotone again for C and E), confirming the diagnosis
was right about *why* the linear head failed. It still loses to simply training
everything in stage 2:

| config | σ span | ρ(σ,\|err\|) | RMSE | R² | q1 R² | monotone |
|---|---|---|---|---|---|---|
| no warm-up (§13) | **2.26×** | **0.326** | 1.113 | 0.486 | 0.721 | yes |
| **joint stage 2 (§14)** | 1.67× | 0.207 | **1.027** | **0.562** | **0.749** | yes |
| σ-only, linear head | 1.17× | 0.034 | 1.059 | 0.534 | 0.608 | no |
| σ-only, own trunk | 1.55× | 0.158 | 1.070 | 0.524 | 0.646 | yes (C, E) |

**Joint stage 2 wins**: best RMSE, best R², best most-confident-quartile R²,
and a σ that still ranks errors monotonically. It is now the default; both
σ-only variants are kept only as `--stage2-sigma-only` for comparison.

The mean-freezing idea was wrong at the root, not in its implementation.
Repeated tell: C and D report **identical** RMSE (1.0701) whenever the mean is
frozen, because the censoring treatment then cannot reach the mean at all — so
the configuration silently voids the very comparison the ladder exists to make.

> **The general lesson, worth a line in the paper.** Heteroscedastic
> regression has two distinct failure modes pulling in opposite directions:
> too much shared capacity and the variance head becomes an escape hatch from
> fitting the mean (§13); too little and σ degenerates to a constant (§15).
> Neither shows up in RMSE, and only one of them shows up in ECE —
> σ-only scored ECE 0.064 while being useless, and §13's collapsed model
> scored a *better* ECE than any corrected one. Report sharpness, the σ span
> and ρ(σ,\|err\|), or a broken uncertainty model will pass review.

---

## 16. Back to the physics route: PLBD is the data, and ΔH stops being inferred

The physics route died on BindingDB because ΔH had to be **inferred** from Ki
at several temperatures, and only 283 pairs over 38 sequences qualified (§10).
That framing was the problem. **ITC measures ΔH directly in a single
experiment** — SCORPIO's own documentation makes the point that ITC "does not
rely on the van 't Hoff equation to determine the ΔH". With calorimetric data
ΔH is a *label*, so the model does supervised regression on it and the
identifiability trap of §1–§4 never arises. Nothing about the physics was
wrong; the data source was.

### The survey

| source | live? | records | distinct proteins | ΔH? | conditions? |
|---|---|---|---|---|---|
| BindingDB | yes | 622,787 Ki | 3,813 | **none** (0 of 640 columns) | 5% |
| SCORPIO 2.0 | **no — HTTP 503** | ~405 ITC / 254 complexes | diverse | ΔG, ΔH, ΔS, ΔCp | yes |
| PDBcal | **no — DNS fails** | >400 complexes | diverse | ΔG, ΔH, ΔS, ΔCp | yes |
| SABIO-RK | yes | kinetics | diverse | no | pH, T, buffer |
| **PLBD** | **yes** | **1,217 ITC + 9,122 FTSA** | 31 batches, 2 families | **ΔH, 97%** | **100% T, 99.75% pH** |

Both legacy ITC databases are gone — SCORPIO returns 503 and `pdbcal.org` does
not resolve — and the ~422 direct ITC measurements the enthalpy–entropy
literature draws on are no longer retrievable from them. **PLBD is the only
live source of calorimetric binding enthalpies at scale**, and it was revised
on 2026-11-30, so it is actively curated.

### PLBD ITC audit (all 1,217 rows, `src/audit_plbd.py`)

| metric | value |
|---|---|
| ITC experiments | 1,217 |
| with calorimetric ΔH | **1,186 (97.45%)** |
| ΔH range / median | −102.67 to +10.00 / **−29.09 kJ/mol** |
| with temperature | **100%** |
| T range / distinct values | **7 – 43 °C** / 9 |
| with pH | **99.75%** |
| pH range / distinct values | **5.5 – 11.5** / 16 |
| unique compounds | 199 |
| unique protein batches | 31 |
| unique buffers | **13** |
| unique (compound, protein) pairs | 693 |
| pairs with ≥2 records | 239 |
| pairs with ≥2 distinct T | **51 (7.36%)** |
| pairs with ≥3 distinct T | 13 |
| pairs with ≥2 distinct pH | 29 (4.18%) |
| max records for one pair | 36 |

Database-wide (`key_tables_stats`): 818 compounds, 1,217 ITC, 9,122 FTSA,
85 SFA, 82 SPR, 226 crystal structures.

### Why this fits the plans' physics unusually well

**The pH layer is now in the regime where it helps.** §5 measured the
Dixon–Webb layer raising ΔG error 84% in a narrow pH window and *lowering* it
31% in a wide one. BindingDB's span was 3.8 units — the wash regime. PLBD
spans **5.5 to 11.5**, and the two relevant pKa values sit inside it:
sulfonamide pKa ≈ 10 and the Zn-bound water pKa ≈ 7. `physics-loss-design` §2
already quotes this exact system — *"binding is maximal between two pKa
values: one is the phenol group of the inhibitor, and the other uniformly has
a value of 6, the pKa of a Zn²⁺-bound water molecule on the enzyme"* — it is a
carbonic anhydrase. The plan's own worked example **is** PLBD's subject matter.

**The protonation physics has ground truth.** PLBD stores, as separate tables,
compound protonation pKa and ΔHa, **protein** protonation pKa and ΔHa, and
buffer protonation thermodynamics — and both *observed* and *intrinsic*
parameters, where intrinsic means binding-linked protonation has been
subtracted. So every intermediate quantity a physics layer would predict is
independently measured. That is far more than the original plan assumed
available: it can be supervised at the intermediate level, not just end to end.

**13 buffers is a feature, not noise.** Observed enthalpy varies linearly with
buffer protonation enthalpy, which is precisely how the protonation
contribution is separated. Phosphate (830), TRIS (250), HEPES, PIPES and MES
have different protonation enthalpies, so the decomposition is identifiable
from the data rather than assumed.

### The honest cost

199 compounds, 31 protein batches, 693 pairs, two protein families (human
carbonic anhydrases and Hsp90). **Generalization across enzymes is out** — that
claim cannot be made on 31 proteins any more than on BindingDB's 38. What is in
scope: ligand generalization within a family, temperature extrapolation, pH
extrapolation, and recovery of the protonation decomposition.

That is the ROBUST template, which the research brief §5 rates as the best
published "physics + Ki" result — 364 HIV-1 protease pairs, RMSE < 1 kcal/mol,
single family, requires MD per system. PLBD offers ~693 pairs with measured
ΔH, full conditions, 226 crystal structures, **and needs no MD**. A PINN here
is a defensible step past ROBUST rather than a retreat.

> **Recommendation.** Rebuild the physics route on PLBD ITC, scoped to a
> protein family, with ΔH supervised directly. Keep the FTSA table (9,122
> experiments) as the large-scale pH testbed. Keep BindingDB as an external
> cold-target test set for the affinity head only, since it has no
> thermodynamics. Drop the "generalizes across enzymes" claim and lead with
> temperature and pH extrapolation plus recovery of intrinsic parameters —
> all three of which are testable here and none of which were on BindingDB.

### Note on access

PLBD serves HTML only (`.csv` and `.json` 404) from a RestfulDB server, paged
by `?rows=&offset=`. **Be gentle**: `rows=12000` returned HTTP 500 with "Lost
connection to MySQL server during query", and `rows=3000` was silently
truncated to 454 rows — which would have under-reported the audit by 63% had
the row count not been cross-checked against `key_tables_stats`.
`src/audit_plbd.py` pages at 250 rows with a 1-second pause and verifies the
total.

---

## 17. PLBD assembled, and the protonation physics verified against its answer key

`src/plbd_data.py` joins PLBD's ITC observations to everything the physics
needs, and to PLBD's own intrinsic enthalpies as an answer key.

| | |
|---|---|
| ITC rows | 1,217 |
| with observed ΔH | 1,186 |
| with SMILES | **1,217 (100%)** |
| with protein sequence | **1,217 (100%)** |
| with compound pKa / ΔHa | 844 / 815 |
| with protein pKa_Zn / ΔHa_Zn | 1,064 / 1,064 |
| with buffer ΔHa | 1,164 |
| **complete for the physics** | **793** |
| with PLBD's intrinsic-ΔH answer key | **606** |
| unique compounds / proteins / isozymes | 199 / 20 / 8 |

A join bug worth recording: several PLBD tables carry both a label column and
a reference column matching the same substring — `Protein label` holding
`P-0001` and `Protein` holding `Carbonic anhydrase 1 (id = 1)`. Taking the
first match joined on a column with no ids and returned **zero** protonation
values while reporting success. `ref_col()` now picks the column that actually
contains `(id = N)`. Same family as §8/§9/§15: a silent join failure that
changes a headline number without raising anything.

### The linkage direction is confirmed from data, not asserted

Rather than hard-code sign conventions, the coefficients were fitted against
the answer key: `dH_obs - dH_int` regressed on the protonation terms, 593 rows.

| term | fitted coefficient |
|---|---|
| `n_cmpd_prot · ΔHa_cmpd` | **−1.0250** |
| `n_cmpd_prot · ΔHa_buf` | **+0.9330** |
| `n_Zn_deprot · ΔHa_Zn` | +0.6193 |
| `n_cmpd_deprot · ΔHa_cmpd` | −0.0233 |
| `n_Zn_prot · ΔHa_Zn` | +0.1129 |
| intercept | −1.70 |

R² 0.8527, RMSE 4.91 kJ/mol.

The first two are equal in magnitude and opposite in sign, both within 7% of
unity. That is **proton exchange**: a protonated sulfonamide must deprotonate
to bind, and the released proton is taken up by the buffer, so the two collapse
to `n_cmpd_prot · (ΔHa_buf − ΔHa_cmpd)`. It is why the literature reports
observed enthalpies varying linearly with buffer protonation enthalpy, and why
the compound term **alone** fails catastrophically — R² **−6.90**, RMSE 36
kJ/mol, mean residual +31. Omitting the buffer is not a small error.

### But unit stoichiometry does not reproduce the answer key

| model | free params | R² | RMSE (kJ/mol) |
|---|---|---|---|
| compound deprotonation only, coefficient 1 | 0 | **−6.90** | 35.99 |
| proton exchange, unit stoichiometry | **0** | **0.4114** | 9.82 |
| proton exchange + fitted Zn term | 2 | 0.5415 | 8.67 |
| all terms, unconstrained | 7 | **0.8527** | 4.91 |

The parameter-free physical identity explains only 41% of the observed–intrinsic
gap, and the fitted Zn coefficient is 0.36, not 1. Three candidate reasons, not
yet separated:

1. PLBD's intrinsic ΔH is **one value per (compound, isozyme)** derived from a
   global fit across buffers and pH, while this comparison is row-level against
   individual observations — so observation scatter is folded into the residual.
   A pair-level comparison would separate them and has not been run.
2. Protonation values are tabulated at 25 and 37 °C while ITC spans 7–43 °C, so
   nearest-temperature matching injects error (all 593 rows here are within
   6 °C, but that is not zero).
3. The Zn-site stoichiometry may genuinely differ from unity for this series.

> **Design consequence, and it follows PCINN rather than fighting it.** The
> layer should hard-code the *verified* part — the proton-exchange structure
> `n_cmpd_prot · (ΔHa_buf − ΔHa_cmpd)` with its ±1 signs, and the pH-dependent
> fractions from measured pKa values — and **learn the stoichiometry
> coefficients** for the Zn site and any residual offset. That is exactly
> `physics-loss-design` §0's governing quote: *"hard-coding the known part and
> learning only the unknown closure is often more robust and interpretable
> than imposing all equations as soft constraints."* Unlike the BindingDB
> build (§12, where no non-trivial constraint survived), here there is real
> closed-form physics with 593 rows of independent validation behind it.

---

## 18. §17 corrected, and the physics route built and measured

Two things in §17 were resolved, one of them against §17's own conclusion. Full
results in [`ITC_PHYSICS_RESULTS.md`](ITC_PHYSICS_RESULTS.md).

**§17's candidate 1 is ruled out.** The pair-level comparison it called for has
now been run (`results/pairlevel_linkage.json`). The row-level residual is
**70.8% between-pairs and only 29.2% within-pairs**, so observation scatter is
not the explanation. Pair-level R² (0.658) barely differs from row-level
(0.631).

**§17's ±1 coefficients were partly circular, and the stoichiometry is not
unity.** Those coefficients were fitted against PLBD's intrinsic enthalpies,
which PLBD derives *assuming* unit proton stoichiometry — so recovering ±1
partly recovered their modelling assumption. A key-independent estimator
(same pair, same T, same pH, different buffer, so `dH_int` and the compound
term cancel exactly) gives **0.510, pair-clustered 95% CI [0.381, 0.635]** over
556 comparisons. Unit stoichiometry explains 5% of the cross-buffer variance; a
single fitted coefficient explains 66%. The network, trained independently,
learns **0.408 ± 0.033** — inside that interval.

So §17's design consequence was right in *form* and wrong in *content*:
hard-code the structure, yes — but the "±1 signs" it proposed pinning would have
been the damaging part. The ladder shows it directly: rung C, which pins every
stoichiometry at 1, is the worst rung on three of five splits and is 85% worse
than the identical architecture with the coefficient learned on the buffer
holdout (1.272 vs 0.689 pKd RMSE).

**What the route delivers.** The thermodynamic chain is identifiable here as
§17 predicted, and the learned temperature response (0.263 pKd per 10 K)
matches the value implied by the measured enthalpies (0.227). But the benefit
is narrower than this document anticipated:

* physics helps **enthalpy**, not affinity — the oracle shows no affinity gain
  even with a perfect encoder;
* it **costs** accuracy in-distribution (random_pair: 0.703 vs 0.654);
* its temperature advantage is strongly significant under single-temperature
  training (paired t = −8.54) and **vanishes** given two training temperatures
  (t = −0.64);
* the Zn-site enthalpy term is rejected outright (0.064 ± 0.132).

Two data facts found along the way that §16's audit missed: **11.7% of the rows
are Hsp90, not carbonic anhydrase** (no catalytic zinc, so the linkage is
physically inapplicable), and the linkage is **dead on 49–81% of holdout rows**
for want of tabulated pKa and ionisation enthalpies.

---

Nothing here blocks Phase 1.
