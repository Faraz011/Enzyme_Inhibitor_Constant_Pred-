# Stage 2 — Physics-Informed Ki Prediction on BindingDB

Working plan. Supersedes dataset assumptions in earlier notes; loss design in `physics-loss-design.md` still applies.

---

## 1. The claim

> A model that predicts **condition-independent thermodynamic parameters** and computes Ki through closed-form physical relations generalizes to unseen temperatures, pH values, scaffolds and targets better than a model that takes temperature and pH as input features.

Three things follow from this and nothing else does. Keep the paper to these:

1. **Extrapolation.** Conditioning interpolates; physics extrapolates.
2. **Data efficiency.** Constraints substitute for labels.
3. **Consistency.** Predictions obey thermodynamic sign and ordering relations by construction.

**Not claimed:** a higher random-split R². Say this explicitly in the paper. Physics-informed models characteristically lose on random splits and win out of distribution — the comparable solubility PINN gained 14% on random split but 35% on scaffold split.

### Novelty statement

No published work uses a physics-informed neural network to predict Ki for enzyme–inhibitor pairs. Verified across PINN / kinetics-informed / mechanism-informed / thermodynamics-informed / neural-ODE terminology. Nearest prior work: PINNs solving forward inhibition ODEs (arXiv:2403.11591), a PINN with trainable inhibition constants in soil science (Front. Environ. Sci. 2024), classical per-system estimation (50-BOA, *Nat. Commun.* 2025), and MD-feature regression on one target family (ROBUST).

---

## 2. Why BindingDB and not CatPred-DB

Audited directly. CatPred-DB Ki (`ki-random_trainvaltest_dlkcat.json`, 11,929 records):

```
fields = ECNumber, Organism, Smiles, Sequence, Value, Unit
unique (sequence, SMILES) pairs = 11,929
pairs with >= 2 records = 0
```

No temperature, no pH, no replicates. Every physics layer is unbuildable there.

BindingDB records assay conditions — its own paper notes other databases *"rarely include experimental details, like pH and temperature."* The TSV spec lists `pH` (Real, >0) and `Temp (C)` (Real). A July 2026 curation of the full export reports 3,228,554 rows with **626,880 reporting Ki** and 2,204,608 reporting IC50.

**Download:** `BindingDB_All_202611_tsv.zip` (567 MB) — https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp
**Prototype on:** `BindingDB_PDSPKi_202611_tsv.zip` (5.33 MB) first — same schema, fast iteration.

---

## 3. Phase 0 — Audit (week 1, ~1 day)

**Nothing downstream is decidable until this runs.**

```python
import pandas as pd, numpy as np

# NOTE: verify exact header spelling against the file; BindingDB headers
# contain irregular whitespace (e.g. "BindingDB Target Chain  Sequence").
df = pd.read_csv("BindingDB_All.tsv", sep="\t", low_memory=False,
                 on_bad_lines="skip")
print([c for c in df.columns if "Seq" in c or "pH" in c or "Temp" in c])

SEQ = [c for c in df.columns if "Target Chain" in c and "Sequence" in c][0]
LIG = "Ligand SMILES"

def numeric(s):                       # handles censored ">100", "<0.5"
    return pd.to_numeric(s.astype(str).str.strip().str.lstrip("<>~"),
                         errors="coerce")

ki = df[df["Ki (nM)"].notna()].copy()
ki["censored"] = ki["Ki (nM)"].astype(str).str.strip().str[0].isin(["<", ">"])
ki["Ki_nM"]    = numeric(ki["Ki (nM)"])
ki["T_C"]      = numeric(ki["Temp (C)"])
ki["pH"]       = numeric(ki["pH"])
ki = ki[(ki.Ki_nM > 0) & ki.Ki_nM.notna()]

g = ki.groupby([LIG, SEQ])
report = {
 "ki_rows":              len(ki),
 "censored_frac":        ki.censored.mean(),
 "has_T":                ki.T_C.notna().mean(),
 "has_pH":               ki.pH.notna().mean(),
 "has_both":             (ki.T_C.notna() & ki.pH.notna()).mean(),
 "unique_pairs":         g.ngroups,
 "pairs_ge2_records":    int((g.size() >= 2).sum()),
 "pairs_ge2_distinct_T": int((g["T_C"].nunique() >= 2).sum()),
 "pairs_ge2_distinct_pH":int((g["pH"].nunique() >= 2).sum()),
 "unique_sequences":     ki[SEQ].nunique(),
 "unique_ligands":       ki[LIG].nunique(),
}
for k, v in report.items(): print(f"{k:24s} {v}")

print(ki.T_C.describe())
print(ki.pH.describe())
```

Also run the same for IC50 rows, additionally checking whether substrate concentration and Km are recoverable (they usually are **not** — expect this and see §9 Risk 2).

### Decision gate

| `pairs_ge2_distinct_T` / `unique_pairs` | Build |
|---|---|
| **> 15%** | Full 3-parameter: ΔH₀, ΔS₀, ΔCp |
| **5 – 15%** | 2-parameter: ΔH₀, ΔS₀ (ΔCp ≡ 0, linear van 't Hoff) |
| **< 5%** | Thermodynamic layer not identifiable. Fall back: predict ΔG with T as an input feature; keep the pH layer only. Project still viable but the headline claim narrows to pH extrapolation + consistency. |

Record the chosen branch in the repo README. Do not revisit it later without re-running the audit.

---

## 4. Phase 1 — Data pipeline (week 1–2)

### Cleaning rules — fix these once, write them down

| Issue | Rule |
|---|---|
| Censored values (`>100`, `<0.5`) | Keep as a separate flag; train with a censored likelihood **or** drop. Decide once. Do not silently strip the operator. |
| Units | BindingDB Ki in nM → `pKi = 9 − log10(Ki_nM)` |
| Implausible values | Drop pKi outside [1, 14] |
| Missing T | Impute 25 °C **and set a mask flag**. Never impute silently. |
| Missing pH | Impute 7.4 **and set a mask flag**; masked rows skip the pH loss term |
| Duplicate rows | Same pair + same T + same pH + same source → median-aggregate |
| Multi-chain targets | Keep single-chain only for v1 |
| Sequence length | ESM-2 context is 1,022 tokens; truncate or window longer ones, record how many |
| Non-standard residues | Map to `X` |
| SMILES | Canonicalize with RDKit; drop unparseable; strip salts |

Keep an **unmodified copy** of the raw rows alongside the cleaned set. Every reviewer will ask about filtering.

### Splits — all four, reported separately

| Split | Construction | What it tests |
|---|---|---|
| Random | row-level | comparability with prior work only |
| **Cold-target** | hold out whole sequences (≥30% identity clustering via MMseqs2) | unseen enzymes |
| **Scaffold** | Murcko scaffold, cold-drug | unseen chemotypes |
| **Temperature holdout** | train T ∈ [20, 30] °C, test T > 35 °C and T < 15 °C | **the central claim** |
| **pH holdout** | train pH ∈ [6.5, 7.5], test outside | secondary claim |

Hard rule: **all records for a given (sequence, SMILES) pair must live in the same fold.** BindingDB has multiple records per pair by design; splitting them leaks the replicate structure that `L_multi` depends on.

### Deliverable
`data/` with `train/val/test` parquet per split + `audit_report.json` + a one-page data card.

---

## 5. Phase 2 — Architecture (week 2–3)

### Principle

**Conditions never enter the network.** The encoder sees enzyme and ligand only, and emits condition-independent thermodynamic parameters. T, pH, [S], Km enter exclusively through parameter-free closed-form layers.

```
enzyme seq ──► ESM-2 650M (frozen, cached) ──┐
                                             ├─► cross-attn ──► MLP ──► 6 heads
ligand SMILES ─► ChemBERTa (frozen, cached) ─┘                          │
                                                                        │
                                      ΔH₀, ΔS₀, ΔCp, pKa₁, pKa₂, ln σ²  │
                                                                        ▼
         T, pH ────────────────────────────────►  PHYSICS LAYER (0 params)
                                                   van 't Hoff + Kirchhoff → Ki(T)
                                                   Dixon–Webb              → Ki_app(T,pH)
                                                                        │
                                                                        ▼
                                                                 pKi_pred, σ
```

### Specifications

| Block | Spec |
|---|---|
| Enzyme encoder | ESM-2 650M, **frozen**, mean-pooled over residues → 1280-d. Precompute once, cache to disk. |
| Ligand encoder | ChemBERTa-77M-MLM, **frozen** → 384-d. Cache. |
| Projection | each → 512-d, LayerNorm |
| Fusion | cross-attention, 4 heads, 2 layers (reuse EnzyCLIP's implementation) |
| Trunk | MLP 1024 → 512 → 256, GELU, dropout 0.1 |
| Heads | 6 linear, with constrained activations (below) |
| Params trained | ~5–10M (encoders frozen) |

### Head constraints

```python
dH0  = head_h(z)                                    # kJ/mol,   linear
dS0  = head_s(z)                                    # J/mol/K,  linear
dCp  = -F.softplus(head_c(z))                       # kJ/mol/K, forced <= 0
pKa1 = 2.0 + 10.0 * torch.sigmoid(head_a1(z))       # [2, 12]
pKa2 = 2.0 + 10.0 * torch.sigmoid(head_a2(z))       # [2, 12]
logv = head_v(z).clamp(-6, 6)                       # heteroscedastic
```

Forcing ΔCp ≤ 0 by activation rather than penalty is deliberate — negative activation/binding heat capacity is the physically expected sign, and hard constraints beat soft ones (PCINN).

### Physics layer

```python
R, T0 = 8.314e-3, 298.15          # kJ/mol/K, K

def ln_Ki(dH0, dS0, dCp, T):
    dH = dH0 + dCp * (T - T0)
    dS = dS0 * 1e-3 + dCp * torch.log(T / T0)
    return (dH - T * dS) / (R * T)            # = dG/(RT)

def ln_Ki_app(dH0, dS0, dCp, pKa1, pKa2, T, pH, pH_mask):
    base = ln_Ki(dH0, dS0, dCp, T)
    corr = torch.log1p(10**(pKa1 - pH) + 10**(pH - pKa2))
    return base + corr * pH_mask

def pKi_from_lnKi(lnKi):                       # Ki in molar
    return -lnKi / math.log(10)
```

### Unit tests — write before training

1. ΔCp = 0 reduces to linear van 't Hoff
2. pH correction minimized at pH = (pKa₁+pKa₂)/2
3. 1 log₁₀ Ki unit ↔ 5.71 kJ/mol at 298 K
4. Gradients reach all six heads on a synthetic multi-T batch
5. Monotonicity: ∂lnKi/∂(1/T) has the sign of ΔH
6. `pH_mask = 0` exactly removes the pH term

---

## 6. Phase 3 — Loss & training (week 3)

```
L = L_Ki + λ₁·L_bounds + λ₂·L_multi + λ₃·L_prior
```

**L_Ki — heteroscedastic, non-negotiable.** ChEMBL/BindingDB Ki reproducibility is ~0.44 log units; independent remeasurements of the same pair correlate at R² ≈ 0.13. Homoscedastic MSE forces the model to fit noise.

```python
def hetero_nll(pred, obs, logv):
    return 0.5 * ((pred - obs)**2 * torch.exp(-logv) + logv)
```

**L_bounds** — inequalities only:
```
ReLU(ΔG(T_obs))                 # real inhibitor binds: ΔG < 0
ReLU(pKa₁ − pKa₂ + 0.5)         # ordering
ReLU(pKi − 14) + ReLU(1 − pKi)  # assayable range
```

**L_multi** — one parameter set must reproduce every condition for a pair. *This is the only term that makes ΔH₀ and ΔS₀ separately identifiable.* It is free supervision already in BindingDB.

**L_prior** — weak Gaussian on ΔCp centred on literature scale. Prevents degenerate drift in low-coverage regions.

### Weighting
Do **not** hand-tune λ. Use ReLoBRaLo or NTK weighting — a stiff-system benchmark found both *"substantially outperformed the vanilla PINN baseline,"* with loss imbalance being *"the primary training bottleneck rather than architecture choice."* NTK adds ~1.06× overhead with kernel recomputation every 100 steps.

Fixed-weight fallback to start: λ₁=0.3, λ₂=0.5, λ₃=0.1.

### Schedule
Two-stage ramp, copied from the solubility PINN:
- Stage A: 50 epochs, data loss only
- Stage B: physics weights ramped linearly over 50 epochs
- Stage C: 100 epochs at full weight

AdamW, lr 3e-4, cosine annealing, batch 256, early stop on val NLL. 3 seeds per configuration.

Physics terms applied to an untrained network just fight the data term — hence the ramp.

---

## 7. Phase 4 — Experiments (week 4–5)

### Ablation ladder

| # | Model | Isolates |
|---|---|---|
| A | ESM-2 + ChemBERTa → pKi, MSE | baseline, no physics, no conditions |
| B | A + T, pH concatenated as features | **naive conditioning — the real competitor** |
| C | A + thermodynamic layer + L_bounds | the contribution |
| D | C + L_multi | multi-condition consistency |
| E | D + heteroscedastic σ | noise handling |
| F | E + adaptive loss weighting | optimization |

**B vs C is the paper.** If C does not beat B on the extrapolation splits, the physics is adding nothing beyond conditioning — report that honestly; a negative result with a clean identifiability analysis is still publishable.

Also run CatPred or EnzyCLIP retrained on the *same* BindingDB split as an external baseline. Never compare your BindingDB numbers against CatPred's published CatPred-DB numbers.

### Metrics

Primary: **RMSE in pKi** (interpretable: 1 unit = 1.36 kcal/mol). Secondary: R², Spearman, % within 1 log unit, coverage of 90% predictive interval, consistency-violation rate.

### Result table shape

| Model | Random | Cold-target | Scaffold | **T-holdout** | **pH-holdout** |
|---|---|---|---|---|---|
| A | | | | | |
| B | | | | | |
| C–F | | | | | |

Expect A/B to win random and C–F to win the last two columns. That pattern *is* the result.

### Phase 4b — identifiability reporting

Profile-likelihood or Fisher information on recovered parameters. Report which are identifiable and which are not. Network flexibility can itself destroy identifiability of mechanistic parameters (npj Syst. Biol. 2024) — reporting this is a contribution, not a weakness.

### Phase 4c — interpretability spot-check

For 5–10 well-characterized enzymes, compare recovered pKa₁/pKa₂ against known active-site residue pKa values from the literature. Even partial agreement is a strong qualitative figure. A documented precedent: for one metalloenzyme, Ki-vs-pH analysis identified the inhibitor's phenol pKa and a Zn²⁺-bound water with pKa ≈ 6.

---

## 8. Phase 0b — Synthetic validation (do in parallel with Phase 0)

Cheap insurance, needs no real data, de-risks everything.

Simulate 5,000 pairs from known (ΔH₀, ΔS₀, ΔCp, pKa₁, pKa₂). Generate Ki at 2–4 temperatures and 2–3 pH values. Add Gaussian noise at σ = 0.44 log units.

Pass criteria:
- Recovers ΔG within 0.3 log units
- Recovers ΔH₀/ΔS₀ within 20% **when multi-T data is present**
- **Fails to recover ΔH₀/ΔS₀ from single-T data** ← this negative result validates the identifiability analysis and belongs in the paper as a figure

If it cannot recover from clean synthetic data, it will not recover from BindingDB.

---

## 9. Risks and fallbacks

| # | Risk | Detection | Fallback |
|---|---|---|---|
| 1 | Multi-T coverage < 5% | Phase 0 audit | Drop thermodynamic layer; pH layer + consistency only. Claim narrows but survives. |
| 2 | IC50 rows lack [S] and Km | Phase 0 audit | Drop the Cheng–Prusoff bridge from v1. It was the data-scarcity attack, not the core claim. |
| 3 | C fails to beat B on extrapolation | Phase 4 | Report as negative result + identifiability analysis. Still a paper. |
| 4 | Temperature range too narrow to extrapolate | Audit `T_C.describe()` | Lean on pH extrapolation and scaffold generalization instead |
| 5 | ΔH₀/ΔS₀ collapse to a degenerate ratio | Monitor head correlation during training | Strengthen L_prior; drop to 2 parameters |
| 6 | Frozen encoders plateau | Val curves | Unfreeze top 4 ESM-2 layers; last resort, costs GPU |
| 7 | 567 MB TSV won't fit in memory | — | `chunksize=500_000`, filter to Ki rows, write parquet |

---

## 10. Compute

| Step | Cost |
|---|---|
| ESM-2 650M embeddings, unique sequences | hours, **one time**, cache to disk |
| ChemBERTa embeddings | minutes |
| One training run (head + fusion only) | minutes–1 hour, single mid-range GPU |
| Full ladder × 5 splits × 3 seeds | overnight |

Freezing both encoders is what makes this feasible. Colab/Kaggle T4 suffices. Do not fine-tune ESM-2 unless frozen plateaus.

---

## 11. Timeline

| Week | Deliverable |
|---|---|
| 1 | BindingDB downloaded; audit report; **decision gate**; synthetic generator |
| 2 | Cleaning pipeline; five splits; data card; synthetic recovery passing |
| 3 | Architecture + physics layer + unit tests; baselines A, B training |
| 4 | Models C–F; ablation table across all splits |
| 5 | Identifiability analysis; interpretability spot-check; figures |
| 6 | Draft |

Adjust freely, but keep the decision gate in week 1 — everything branches on it.

---

## 12. Repo layout

```
pinn-ki/
  data/
    raw/            # BindingDB TSV, untouched
    processed/      # parquet per split
    audit_report.json
    DATA_CARD.md
  src/
    audit.py
    preprocess.py
    splits.py
    encoders.py     # ESM-2 / ChemBERTa caching
    physics.py      # parameter-free layers  <- most important file
    model.py
    losses.py
    train.py
    evaluate.py
  tests/
    test_physics.py # the six unit tests
    test_synthetic.py
  configs/
  notebooks/
  README.md         # records the decision-gate branch
```

`physics.py` must have zero learnable parameters. If a parameter creeps in there, the central claim is compromised.

---

## 13. Paper outline

1. **Intro** — Ki prediction plateaus at R² ≈ 0.64; the ceiling is label noise, not capacity; models reportedly cannot even distinguish substrates from inhibitors
2. **Related work** — physics-informed ML enters enzyme modelling as *features* or *architecture*; never as *constraint*. That's the gap.
3. **Method** — identity chain; conditions outside the network; loss
4. **Identifiability** — analysis + synthetic recovery, including the deliberate single-T failure
5. **Experiments** — ablation ladder across five splits
6. **Results** — extrapolation wins, random-split parity, consistency rates
7. **Limitations** — honest: condition metadata sparsity; Km excluded because it is not a thermodynamic constant; no structural information
8. **Conclusion**

### Venue options
Workshop (ML4Molecules, NeurIPS AI4Science) for speed · *J. Cheminform.* / *Briefings in Bioinformatics* for a full paper · arXiv preprint early regardless, to date the contribution.

---

## 14. Immediate next actions

1. Download `BindingDB_PDSPKi_202611_tsv.zip` (5 MB) — prototype the audit script on it today
2. Download `BindingDB_All_202611_tsv.zip` (567 MB)
3. Run §3, post the audit numbers
4. Start §8 synthetic generator in parallel — it is independent of the download
5. Create the repo skeleton in §12

To have the audit run here instead: upload the TSV, or allow `bindingdb.org` on claude.ai under **Settings → Capabilities** (Team/Enterprise: admin, under Organization settings → Capabilities). This workspace reaches GitHub and package registries but that host is currently refused by the egress proxy.
