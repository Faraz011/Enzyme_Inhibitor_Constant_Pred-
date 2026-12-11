# Experiment Plan — PINN for Ki

Written after auditing the actual CatPred-DB Ki data. Supersedes the dataset assumptions in `physics-loss-design.md`.

---

## 1. Audit result: CatPred-DB cannot support the physics loss

Measured directly from `ki-random_trainvaltest_dlkcat.json` in the CatPred repo (11,929 records).

### Fields present

```
ECNumber, Organism, Smiles, Sequence, Value, Unit
```

That is the complete schema. **No temperature. No pH. No [S]. No Km. No assay ID. No reference.**

### Replicate structure

| Metric | Value |
|---|---|
| Total records | 11,929 |
| Unique (sequence, SMILES) pairs | **11,929** |
| Pairs with ≥2 records | **0** |
| Max records for any one pair | **1** |

Every pair appears exactly once. CatPred deduplicated to one value per pair, which destroyed whatever replicate structure BRENDA had.

### Consequences — all three physics layers are dead on this dataset

| Layer | Requires | Available? |
|---|---|---|
| Thermodynamic (ΔH₀, ΔS₀, ΔCp) | ≥2 temperatures per pair | ❌ no temperature at all |
| pH (pKa₁, pKa₂) | pH per record | ❌ no pH field |
| Cheng–Prusoff bridge | [S], Km, IC50 | ❌ none present |
| L_multi consistency | replicate measurements | ❌ zero replicates |

Residual physics available: `ΔG = RT ln Ki` at an assumed 298 K. That is a **linear rescaling of pKi** — it constrains nothing and is not a contribution.

**Verdict: with CatPred-DB alone there is no physics to impose.** This is a data problem, not a modelling problem, and it is the same bottleneck the field reviews describe.

### Corroboration from the literature

UniKP's extended-feature variant (EF-UniKP) had only 636 records with pH and 572 with temperature, out of ~16,838 — roughly 4% condition coverage. Condition metadata is systematically sparse across BRENDA-derived kinetic datasets.

### Other dataset properties (useful regardless)

| Property | Value |
|---|---|
| pKi range | −1.00 to 13.00 |
| pKi median / sd | 4.74 / 1.98 |
| pKi IQR | 3.40 – 6.13 |
| Unique sequences | 2,829 |
| Unique ligands | 7,146 |
| Unique EC numbers | 1,306 |
| Unique organisms | 652 |
| Records per sequence (median / max) | 2 / 106 |
| Records per ligand (median / max) | 1 / 74 |
| Sequences with ≥10 records | 250 |
| Ligands with ≥5 records | 310 |
| Sequence length (median / max) | 403 / 2,515 aa |
| Sequences > 1,022 aa (ESM-2 context) | 388 |

Note the long tail: a handful of sequences carry 100+ records. Random splits will leak heavily. Use cold-target and scaffold splits.

Also note pKi sd = 1.98 against a label noise of ~0.44 — signal-to-noise is roughly 4.5:1 in variance terms, which is workable but explains why R² plateaus near 0.64.

---

## 2. The fix: BindingDB

BindingDB is the only large public source that records assay conditions. Its own paper makes the point explicitly: other databases <cite>rarely include experimental details, like pH and temperature</cite>.

### Schema includes what you need

Per the official TSV format spec: `pH` (Real, >0) and `Temp (C)` (Real), alongside `Ki (nM)`, `IC50 (nM)`, `Kd (nM)`, `EC50 (nM)`, `Ligand SMILES`, `BindingDB Target Chain Sequence`, `Curation/DataSource`, and article/patent references.

### Scale

From a July 2026 curation of the full export: 3,228,554 source rows, of which **626,880 report Ki**, 2,204,608 report IC50, 130,072 Kd, and 269,888 EC50.

That is **52× more Ki data than CatPred-DB**, with conditions, and with multiple independent measurements per pair from different papers — which is exactly what `L_multi` needs.

### Download

`BindingDB_All_202611_tsv.zip` — 566.75 MB — from https://www.bindingdb.org/rwd/bind/chemsearch/marvin/Download.jsp

Smaller alternative for prototyping: `BindingDB_PDSPKi_202611_tsv.zip` (5.33 MB), Ki-only from PDSP.

---

## 3. Phase 0 — the second audit (do this first)

The same five numbers, now against BindingDB. Nothing downstream is decidable without them.

```python
import pandas as pd
cols = ["BindingDB Reactant_set_id","Ligand SMILES",
        "BindingDB Target Chain  Sequence",   # note: two spaces in the real header
        "Ki (nM)","IC50 (nM)","Kd (nM)","pH","Temp (C)",
        "Curation/DataSource","Article DOI"]
df = pd.read_csv("BindingDB_All.tsv", sep="\t", usecols=lambda c: c in cols,
                 low_memory=False, on_bad_lines="skip")

ki = df[df["Ki (nM)"].notna()].copy()
ki["Ki (nM)"] = pd.to_numeric(ki["Ki (nM)"].astype(str).str.lstrip("<>"), errors="coerce")
ki = ki.dropna(subset=["Ki (nM)"])

print("Ki rows:", len(ki))
print("with Temp:", ki["Temp (C)"].notna().mean())
print("with pH:",   ki["pH"].notna().mean())

key = ["Ligand SMILES","BindingDB Target Chain  Sequence"]
g = ki.groupby(key)
print("unique pairs:", g.ngroups)
print("pairs with >=2 records:", (g.size() >= 2).sum())
print("pairs with >=2 distinct Temp:", (g["Temp (C)"].nunique() >= 2).sum())
print("pairs with >=2 distinct pH:",   (g["pH"].nunique() >= 2).sum())
```

### Decision rule (unchanged)

| Pairs with ≥2 distinct T | Build |
|---|---|
| > 15% | Full 3-parameter thermodynamic model (ΔH₀, ΔS₀, ΔCp) |
| 5–15% | 2-parameter, ΔCp = 0 |
| < 5% | Drop thermodynamics; keep pH layer + Cheng–Prusoff bridge; T as plain input feature |

Even in the worst case, **pairs with ≥2 records at all** still give you `L_multi` in a weaker form (replicate agreement), and the IC50 corpus still gives you the Cheng–Prusoff bridge. Neither exists in CatPred-DB.

---

## 4. Architecture

### The organizing principle

**Conditions never enter the network.** The encoder sees only enzyme and ligand, and outputs condition-independent thermodynamic parameters. Temperature, pH, [S] and Km enter *only* through closed-form equations downstream.

This is what buys extrapolation: a model that takes T as an input feature can only interpolate between temperatures it saw. A model that predicts ΔH and ΔS and then *computes* Ki(T) extrapolates by construction.

It is also the cleanest figure in the paper.

```
 enzyme sequence ──► ESM-2 (frozen) ──┐
                                      ├─► cross-attention fusion ──► MLP ──► 6 heads
 ligand SMILES ────► ChemBERTa ───────┘                                      │
                                                                             │
                                          ΔH₀, ΔS₀, ΔCp, pKa₁, pKa₂, ln σ²  │
                                                                             ▼
    T, pH, [S], Km ──────────────────────────────►  PHYSICS LAYER (no params)
                                                     ├─ van 't Hoff + Kirchhoff → Ki(T)
                                                     ├─ Dixon–Webb            → Ki_app(T,pH)
                                                     └─ Cheng–Prusoff         → IC50
                                                                             │
                                                                             ▼
                                                              predicted Ki / IC50 + σ
```

### Component choices

| Block | Choice | Rationale |
|---|---|---|
| Enzyme encoder | ESM-2 650M, **frozen**, mean-pooled | EnzyCLIP already uses it; freezing makes this trainable on one GPU. Precompute embeddings once. |
| Long sequences | truncate or window >1,022 aa | 388 sequences affected in CatPred-DB; check BindingDB separately |
| Ligand encoder | ChemBERTa (EnzyCLIP) or a GIN/AttentiveFP | Start with what you have |
| Fusion | cross-attention, 2–4 heads | EnzyCLIP already implements this — reuse it |
| Heads | 6 linear outputs, constrained activations | See `physics-loss-design.md` §1 |
| Physics layer | pure functions, zero parameters | Differentiable, no training cost |

### Why this reuses EnzyCLIP rather than replacing it

The encoder stack is unchanged. You are swapping the output head (one scalar → six thermodynamic parameters) and appending a parameter-free physics layer. That makes the paper a clean, defensible extension of your group's existing work, and the ablation against EnzyCLIP is apples-to-apples.

---

## 5. Experiment protocol

### Phase 0 — synthetic recovery (before any real data)

Simulate N=5,000 pairs with known (ΔH₀, ΔS₀, ΔCp, pKa₁, pKa₂). Generate Ki at 2–4 temperatures and 2–3 pH values per pair. Add Gaussian noise at σ = 0.44 log units (the real reproducibility figure).

Pass criteria:
- Recovers ΔG within 0.3 log units
- Recovers ΔH₀/ΔS₀ within 20% **when multi-T data is present**
- **Fails to recover ΔH₀/ΔS₀ when given single-T data** ← this negative result confirms your identifiability analysis is correct, and belongs in the paper

If it cannot recover parameters from clean synthetic data, it will not recover them from BindingDB. Do not skip this.

### Phase 1 — baselines on BindingDB Ki

Reproduce a CatPred-equivalent baseline on the *same* BindingDB split so comparisons are fair. Do not compare your BindingDB numbers to CatPred's published CatPred-DB numbers — different data, meaningless comparison.

### Phase 2 — ablation ladder

| # | Model | Isolates |
|---|---|---|
| A | ESM-2 + ChemBERTa → pKi | baseline, no physics, no conditions |
| B | A + T, pH concatenated as input features | naive conditioning |
| C | A + thermodynamic layer (6 heads + physics) | **the contribution** |
| D | C + Cheng–Prusoff bridge trained jointly on IC50 | data-scarcity attack |
| E | D + heteroscedastic σ | noise handling |

B vs C is the central claim. If C does not beat B, the physics is adding nothing beyond conditioning and you should say so.

### Phase 3 — the claims

| Claim | Test | Why it should work |
|---|---|---|
| Temperature extrapolation | Train on T ∈ [20,30]°C, test on T > 35°C | B interpolates; C extrapolates by construction |
| pH extrapolation | Train on pH 6.5–7.5, test outside | same |
| Scaffold generalization | Murcko scaffold split | physics helps most OOD — the solubility PINN gained 14% on random split but 35% on scaffold split |
| Cold-target | Hold out whole sequences | CatPred's OOD R² drops 0.639 → 0.409; that gap is the target |
| Data efficiency | Train on 10/25/50% of Ki labels | solubility PINN retained 89% vs 71% at 10% data |
| Physical consistency | % predictions violating ΔG<0, pKa ordering, range | solubility PINN cut major violations 32.6% → 3.7% |
| Interpretability | Do recovered pKa values match known catalytic residues? | qualitative, but strong for a paper |

### Phase 4 — identifiability reporting

Profile-likelihood or Fisher-information on the recovered parameters. Report which are identifiable and which are not. Per the hybrid-NODE work, network flexibility can itself destroy identifiability of mechanistic parameters — reporting this honestly is a contribution.

---

## 6. Splits — get these right or the whole thing is worthless

Given 250 sequences carry ≥10 records each and the max is 106 records for one sequence, a random split leaks badly.

Report all four:
1. **Random** — comparability with prior work only
2. **Cold-target** — unseen sequences
3. **Scaffold / cold-drug** — unseen chemotypes
4. **Temporal** — if BindingDB publication years are available

And deduplicate by (sequence, SMILES) *across* splits before training. BindingDB has multiple records per pair by design — those must stay within one fold, or the replicate structure leaks.

---

## 7. Compute

| Step | Cost |
|---|---|
| ESM-2 650M embeddings, ~10–50k unique sequences | few hours on one GPU, **one time**, cache to disk |
| ChemBERTa embeddings | minutes |
| Training head + fusion only | minutes to an hour per run on a single mid-range GPU |
| Full ablation ladder × 4 splits × 3 seeds | overnight |

Freezing both encoders is what makes this feasible on a student budget. Do not fine-tune ESM-2 unless the frozen version plateaus.

---

## 8. Immediate actions

1. **Download BindingDB** — `BindingDB_All_202611_tsv.zip` (567 MB) from the link in §2. Or start with the 5 MB PDSP Ki subset to prototype the audit script.
2. **Run the Phase 0 audit script** in §3. Five numbers.
3. Send me those numbers, or the TSV — then the loss gets finalized and Part 2 (features) follows directly from what the conditions coverage allows.
4. In parallel: build the synthetic recovery experiment. It needs no real data and it de-risks everything.

### If you want me to run the audit myself

This workspace can reach GitHub and package registries but not bindingdb.org — the egress proxy refused it. You can allow that domain on claude.ai under **Settings → Capabilities** (on Team/Enterprise it's the admin, under Organization settings → Capabilities), after which I can download and audit it directly. Otherwise, upload the TSV here.

---

## 9. What changed from the earlier design

| Earlier assumption | Reality |
|---|---|
| CatPred-DB has T and pH | It has neither |
| Some pairs have replicates | Zero pairs have replicates |
| Thermodynamic layer is probably viable | Impossible on CatPred-DB; depends on BindingDB audit |
| Cheng–Prusoff bridge needs [S], Km from CatPred | Must come from BindingDB/ChEMBL |

The loss design itself is unchanged and still correct. Only the data source moves.
