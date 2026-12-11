# Data card — BindingDB Ki for physics-informed prediction

Deliverable for `stage2-ki-bindingdb-plan.md` §4. Generated 2026-11-30.

## Source

| | |
|---|---|
| Dataset | BindingDB, November 2026 release |
| File | `BindingDB_All_202611_tsv.zip` |
| Size | 594,896,655 bytes (567.34 MiB) |
| md5 | `0e2ca3bdd059e85014994b7c6f02769e` (verified against the published digest) |
| Retrieved | 2026-11-30, over **plain HTTP** |
| Prototype subset | `BindingDB_PDSPKi_202611_tsv.zip`, md5 `2994e326fd250239bed18dc4dfc2de36` |
| Licence | BindingDB is distributed for non-commercial use; check terms before publishing |

**Transport caveat.** bindingdb.org serves an expired TLS certificate
(`SEC_E_CERT_EXPIRED`), so HTTPS fails and the archive was fetched unauthenticated
over HTTP. The md5 came from the same channel, so it confirms an intact transfer
but is not proof against tampering. Before any published result relies on this
data, confirm the digest independently via HTTPS in a browser (accepting the
certificate warning) — see the README.

## Scale

| metric | value |
|---|---|
| source rows | 3,228,554 |
| usable Ki rows | 622,787 |
| unique (sequence, SMILES) pairs | 492,253 |
| unique sequences | 3,813 |
| unique ligands | 254,677 |
| unique target names | 2,863 |
| unique organisms | 371 |

For comparison, CatPred-DB Ki has 11,929 records and **zero** pairs with more
than one record. This is a 52× increase in rows and a qualitative gain in
replicate structure.

## Label distribution

`pKi = 9 - log10(Ki_nM)`. Noise floor from the literature: pKi reproducibility
≈ 0.44 log units; independent remeasurements of the same pair correlate at
R² ≈ 0.13 (JCIM 2024; Kalliokoski 2013).

## Condition metadata — the limiting factor

| | temperature | pH |
|---|---|---|
| rows with it | 33,161 (5.32%) | 37,167 (5.97%) |
| pairs with any | 29,551 (6.00%) | 33,882 (6.88%) |
| pairs with ≥2 distinct | **283 (0.06%)** | **320 (0.07%)** |
| pairs with ≥3 distinct | 12 | 19 |
| distinct values present | 30 | 63 |
| median | 25 °C | 7.4 |
| p1 – p99 | 4 – 50 °C | 4.5 – 8.3 |

Rows with both: 3.81%. Temperature is near-degenerate — 25 °C alone accounts
for 12,881 rows and 37 °C for 5,826.

**This sends the project to Branch C.** The multi-temperature subset is 283
pairs / 945 records / 38 sequences in total, which cannot train a generalizing
thermodynamic decomposition. See `results/PHASE0B_FINDINGS.md` §10.

## Replicate structure — the strongest surviving signal

| | pairs | % |
|---|---|---|
| ≥2 records | 71,774 | 14.58% |
| ≥3 records | 21,586 | 4.39% |
| ≥5 records | 5,898 | 1.20% |
| ≥10 records | 1,042 | 0.21% |
| ≥2 **publications** | 22,628 | 4.60% |
| ≥3 publications | 6,073 | 1.23% |
| max records for one pair | 527 | |

Replicate depth at a *fixed* condition is thin (846 condition cells with ≥2
records, 173 with ≥3, max depth 9), because conditions are mostly unrecorded.
The publication count is the honest replicate measure.

## Known data-quality issues

| issue | scale | handling |
|---|---|---|
| censored values (`>`, `<`, `~`) | **12.98%** | flagged, never silently stripped; `--drop-censored` to remove |
| `Temp (C)` carries a unit suffix (`"25.00 C"`) | all rows | `numeric()` extracts the leading number; a naive cast reports 0% coverage |
| Kelvin values in the Celsius column | `max = 293.15` | out-of-range conditions reset and un-flagged as observed |
| implausible `T = 0.00` | present | same |
| multi-chain targets | 4.77% | dropped for v1 (single-chain only) |
| sequences > 1,022 aa (ESM-2 context) | 7.57% | flagged, not dropped; truncate or window at encode time |
| no `Km` / `[S]` / `kcat` / assay-id columns | — | Cheng–Prusoff bridge not buildable |
| `koff` / `kon` | 0.04% / 0.03%, 165 rows with both | too sparse for a kinetics model |

## Processing applied

`src/audit.py` → `src/preprocess.py` → `src/splits.py`.

Cleaning outcome on the full export (`data/processed/preprocess_summary.json`):

| | |
|---|---|
| rows in → out | 622,787 → **563,731** (90.5% retained) |
| unique pairs out | 468,472 |
| unique sequences / ligands | 3,732 / 244,242 |
| pKi mean ± sd | 6.91 ± 1.57 |
| dropped: multi-chain | 29,737 |
| dropped: unparseable SMILES (RDKit) | 2,747 |
| dropped: pKi outside [1, 14] | 464 |
| merged as true duplicates | 26,108 |
| implausible temperatures reset | 12 |
| rows in replicate pairs | **145,977** |
| pairs with ≥2 *measured* conditions | **514** (6,117 rows) |
| rows with no publication id | 185,099 (preserved, not merged) |

Cleaning rules are the `stage2` §4 table with one correction: the
deduplication key includes the **publication identifier**. Merging on
"pair + T + pH + source" alone collapses independent measurements from
different papers whenever conditions are missing — which is most of the time —
reproducing the exact flaw this project criticises CatPred-DB for. On the PDSP
subset that error removed 11,179 rows and left zero replicate structure; with
the publication key, 11,274 replicate rows survive.

Conditions are imputed (25 °C, pH 7.4) **and masked**: `T_observed` and
`pH_observed` flags mark every imputed value, and the extrapolation splits
exclude unobserved rows entirely.

## Splits

Built on 563,731 rows / 468,472 pairs / **86,892 Murcko scaffolds**:

| split | train | val | test | excluded |
|---|---|---|---|---|
| random | 450,985 | 56,373 | 56,373 | 0 |
| cold-target | 450,985 | 56,373 | 56,373 | 0 |
| scaffold | 450,985 | 56,373 | 56,373 | 0 |
| temperature (train 20–30 °C) | 21,732 | — | 10,068 | 531,931 |
| pH (train 6.5–7.5) | 26,109 | — | 9,989 | 527,633 |

The two condition splits exclude ~94% of rows because they only use records
where the condition was actually measured — an imputed 25 °C says nothing about
extrapolation. They remain usable at the *row* level; what the data cannot
support is a thermodynamic *decomposition*, which needs several temperatures
per pair (514 pairs have ≥2 measured conditions at all).

Every record for a (sequence, SMILES) pair stays in one fold for the random,
cold-target and scaffold splits — asserted in code, because splitting a pair
leaks the replicate structure. The temperature and pH splits deliberately *do*
straddle pairs, since that is exactly what they test.

**Cold-target is optimistic as built.** `stage2` §4 asks for ≥30% identity
clustering with MMseqs2; `splits.py` groups by exact sequence identity unless a
precomputed cluster file is supplied via `--identity-clusters`. Close homologs
can therefore straddle the boundary. Generate proper clusters with
`mmseqs easy-cluster --min-seq-id 0.3` before reporting a cold-target number.

## Reproducing

```
python -I src/verify_download.py data/raw/BindingDB_All_202611_tsv.zip
python -I src/audit.py            data/raw/BindingDB_All_202611_tsv.zip
python -I experiments/analyse_conditions.py
python -I src/preprocess.py       data/processed/ki_raw.parquet
python -I src/splits.py           data/processed/ki_clean.parquet
```

Raw archives in `data/raw/` are gitignored and kept unmodified.
