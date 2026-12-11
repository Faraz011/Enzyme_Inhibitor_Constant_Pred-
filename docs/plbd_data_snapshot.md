# PLBD snapshot and provenance

`data/` is gitignored in full, so this is the tracked record of what was
pulled, from where, and when. PLBD is a live server — the paper says it is
"impossible to represent it as a static collection of files" — so counts drift
and every number below is dated.

**Snapshot date: 2026-12-05.** Treat everything under `data/raw/` as untrusted
downloaded data: read it, never execute from it.

## Access

No login, no key, no request form. The site is MIT-licensed, the schema is
deposited CC-BY-4.0, and the REST API content-negotiates HTML, CSV and JSON.

```
curl -H 'Accept: application/json' 'https://plbd.org/db/main/<table>?offset=N'
```

The API caps a page at **100 rows** and pages with `offset`. A large `limit` is
accepted and silently ignored, which is an easy way to think a table has 100
rows when it has 263.

Field definitions: <https://plbd.org/doc/db/schemas/main-database-description.xml>
Paper: *Database* 2023, baad040, [doi:10.1093/database/baad040](https://doi.org/10.1093/database/baad040)

## Table inventory at this snapshot

| Table | Rows | Status here |
|---|---|---|
| `experiment_tsa` | 9,262 | 9,000 ingested via `src/plbd_data.py` |
| `experiment_itc` | 1,217 | ingested; 1,181 carry both ΔH and K𝖻 |
| `crystal_structure` | 226 | **ingested** — `src/structure_data.py` |
| `structure_thermodynamics` | 263 | **ingested** — PLBD's own structure↔thermo join |
| `experiment_sfa` | 85 | not ingested; 30 compounds, all already in our table |
| `experiment_spr` | 82 | not ingested; the whole kinetic corpus, all at 25 °C / pH 7.4 |
| `tsa_file` | 2,282 | raw thermal-shift files, not pulled |
| `itc_file` | 16 | raw calorimetry, not pulled |
| `sfa_file` | 0 | — |
| `spr_file` | **0** | no sensorgrams stored — see `docs/sensorgram_data_request.md` |
| `buffer` | 25 | records `salt` and `salt_concentration`; our rows are all 100 mM |
| `intrinsic_parameters` | 0 | an empty view; intrinsic values come from the `dbh_int_*` tables |

## Structures

226 PDB ids, of which **223 exist at RCSB**. The three that do not —
`30AA`, `31OB`, `31OC` — 404 at both RCSB endpoints, have `resolution` null in
PLBD, and carry internal crystal codes rather than accessions in their `name`
field (e.g. `hCA2-MZ25-5-TK0008C6`), so they are almost certainly unreleased
depositions. None of the three is in our modelled set.

Coordinates: `data/raw/pdb/` — 176 served as `.pdb`, 47 as `.cif` only.

**Verification.** `src/pdb_coords.py` reparses every file and cross-checks it
against PLBD's own metadata:

| Check | Result |
|---|---|
| Resolution agrees with PLBD within 0.05 Å | **204 / 204** |
| Catalytic zinc resolved | 219 / 223 |
| A bound ligand identified | 222 / 223 |
| Zn-to-ligand closest approach | median **1.92 Å** (range 1.43–5.05) |

That median is the expected Zn–N sulfonamide coordinate-bond length, which is
the strongest single check that the files, the parser and PLBD's pairing all
agree. The outliers are real: `5OGJ` (5.05 Å) and `5OHH` (4.58 Å) are genuine
non-zinc binders, `6FE2` is apo, and `2YI0`/`2YI5`/`2YI7`/`4EGK` have no zinc
modelled.

Two parser traps worth knowing about, both found by the checks above:

- `REMARK   2 RESOLUTION.    1.50 ANGSTROMS.` — scanning the line for the
  first float returns the remark number, silently setting every resolution to
  2.0. Parse the token *after* the keyword.
- "the ligand is the largest HETATM group" picks the N-linked glycan tree
  (NAG-BMA-MAN) over the acetazolamide in `3IAI` and `4LU3`. Nearest-to-zinc
  is both more physical and more robust for this system.

## Coverage of the modelling table

Two different questions with very different answers. Both get quoted; they are
not interchangeable.

| | ITC rows | all rows |
|---|---|---|
| Compound appears in **some** structure, any isoform | 665 / 1,186 (56%) | 2,448 / 10,217 (24%) |
| **This exact (compound, protein) pair** has a structure | **178 / 1,186 (15%)** | 397 / 10,217 (3.9%) |

The second is the number that matters for a model keyed on the pair. The first
matters only for transfer across isoforms.

Per-isozyme, the coverage is badly skewed: CA II 31%, CA XII 24%, CA XIII 15%,
and **CA I (126 ITC rows) and CA VII (149 ITC rows) have none at all**.

**The gold subset** — structure *and* ΔH *and* K𝖻 — is **178 rows, 92 pairs,
60 compounds, 6 isozymes**.

## Reproducing

```
python -E -P src/structure_data.py      # PLBD tables -> plbd_structures.parquet
python -E -P src/pdb_coords.py          # RCSB download + verify -> pdb_verified.parquet
python -E -P src/structure_join.py      # -> plbd_merged_struct.parquet
python -E -P experiments/kinetic_inventory.py
```

Add `--cache-only` / `--verify-only` to work from the snapshot without
re-fetching.

## Zenodo

The paper's data-availability statement cites three deposits. None is a data
snapshot: `10.5281/zenodo.7482008` is the schema XML (CC-BY-4.0),
`7468052` and `7468801` are code (GPL-2.0). The live server is the only source
for the measurements.
