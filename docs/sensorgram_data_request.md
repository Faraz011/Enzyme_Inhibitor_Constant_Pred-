# Data request: raw SPR sensorgrams for the PLBD kinetic set

**Status: draft, not sent.** Three things need filling in before it goes out —
see [Before you send](#before-you-send).

**Why we are asking.** `experiments/kinetic_inventory.py` established that the
public kinetic corpus for CA–sulfonamide binding is ~400 fitted endpoint rate
constants at essentially one condition, with no temperature variation anywhere
and no time courses at all. Fitted rate constants are endpoints, like the
affinities we already have. The time courses are the thing that would support a
residual formulation on the association mechanism.

**This is not a licensing problem.** PLBD is fully open: no login, a REST API
serving CSV and JSON, an MIT-licensed site, a CC-BY-4.0 schema, and bulk export
that we used freely. It also publishes raw instrument files routinely —
`tsa_file` carries 2,282 of them. The sensorgrams are missing because they were
never uploaded, not because they are withheld: `spr_file` is provisioned and
empty. The attached raw files are all 2017–2021 work and the SPR set is 2016,
so the likely explanation is that the file pipeline postdates the measurements.
That makes this a request to a working pipeline, not a request for an exception.

---

## Before you send

1. **Recipient.** PMC strips author emails from this paper, and plbd.org has no
   contact page, so the address is not in anything we fetched. Take the
   corresponding-author footnote from the publisher's page for
   [doi:10.1093/database/baad040](https://doi.org/10.1093/database/baad040).
   The group is the Department of Biothermodynamics and Drug Design, Institute
   of Biotechnology, Life Sciences Center, Vilnius University, Saulėtekio 7,
   Vilnius LT-10257, Lithuania.
2. **Consider two recipients.** The SPR work and the database are different
   people. Daumantas Matulis heads the group and the kinetic measurements;
   Saulius Gražulis and Darius Lingė built the database and the RestfulDB
   engine, and the `spr_file` point is theirs. A single mail copying both is
   probably right.
3. **Your name, affiliation and signature.** Placeholders are marked `[...]`.
4. **One judgement call.** The letter offers to contribute the curated
   sensorgrams back to PLBD. Only keep that if you mean it — it is a real
   commitment and the offer is the main thing you bring to the exchange.

---

## The letter

> **Subject:** Request for raw SPR sensorgrams underlying PLBD `experiment_spr`
>
> Dear Professor Matulis and Dr Gražulis,
>
> I am [name], [position] at [institution]. I am building a predictive model of
> carbonic anhydrase–sulfonamide binding that imposes the thermodynamic
> relations as a hard constraint rather than learning them, and PLBD is the
> dataset it rests on. Your 1,217-row `experiment_itc` table — 1,181 rows of
> which reach my working set with ΔH and K𝖻 both present — is, as far as I can
> tell, the only public source where enthalpy and affinity are measured
> together at a known pH and temperature with the linked-protonation
> parameters tabulated alongside. Your `best_compound_protonation_pka` and
> `_dah` tables are doing a great deal of work in this project, and the
> intrinsic parameters serve as an independent check on what the model
> recovers. Thank you for building and maintaining it.
>
> I am writing about the kinetic side. I would like to ask whether the **raw
> sensorgrams** underlying the 82 experiments in `experiment_spr` could be
> shared — the response-versus-time traces themselves, not the fitted rate
> constants.
>
> The reason the fitted constants are not sufficient is specific. A k𝖺 obtained
> by fitting a 1:1 model is an endpoint, and it carries the same information as
> an affinity: one number per condition. What I need to test is whether
> sulfonamide association is better described by a multi-step mechanism
> — the hydrophobically bound intermediate that the Krishnamurthy review
> argues for, or conformational selection at the zinc — and that question lives
> in the shape of the approach and dissociation phases, not in the fitted
> parameters. With the traces, the mechanism is identifiable; without them it
> is not, whatever model one assumes.
>
> Concretely, each of the 82 rows records a 7-step dilution series from 0.0156
> to 2 µM, so the request is on the order of **574 individual traces** across
> 19 compounds and six isozymes (CA I, II, VII, IX, XII, XIII), measured
> around 2016. Whatever form they exist in is fine — Biacore T200 exports,
> blanked or unblanked, with or without the reference channel subtracted. If
> the fitting model and any mass-transport parameters used can come with them,
> better still.
>
> I should say that I am not asking you to build anything new. PLBD already
> publishes raw instrument data through exactly the mechanism this would use:
> `tsa_file` links 2,282 raw thermal-shift files to their experiments, and
> `itc_file` links 16. The `spr_file` table exists with the same shape and
> holds nothing. From the dates, the coverage looks like it tracks when the
> file pipeline came in rather than the method — the attached files are
> 2017–2021 work, and the SPR set is 2016. If that is the reason, the data may
> simply be sitting in a lab archive rather than being unavailable in
> principle.
>
> If it would be useful, I would be glad to return the traces in a curated,
> documented form suitable for populating `spr_file`, so the request gives
> something back rather than only taking. I am also happy to share the model
> and its results with you before publication, and to acknowledge or involve
> your group in whatever way you think appropriate.
>
> If the raw traces cannot be shared, three smaller things would still help a
> great deal, in descending order of usefulness:
>
> 1. Any SPR measured at **more than one temperature** for the same pair. Every
>    kinetic row I can find — in PLBD and in BindingDB — sits at 25 °C, so
>    there is currently no way to separate the activation enthalpy of
>    association from the binding enthalpy.
> 2. The **pH-series kinetics** behind the intrinsic rate constants in
>    *J. Med. Chem.* **2018**, *61*, 2292, at whatever granularity exists. The
>    paper reports the intrinsic values; the underlying pH dependence is what
>    constrains the linkage model.
> 3. Per-concentration **fit residuals** for the existing 82 experiments. Much
>    less informative than the traces, but residual structure would still
>    discriminate a 1:1 model from a two-step one.
>
> I appreciate that requests like this cost real time, and that raw data from a
> decade ago may simply not be recoverable. Either way I am grateful for the
> database as it stands.
>
> With thanks and best wishes,
>
> [name]
> [position, institution]
> [contact]

---

## Appendix: what is being requested

Reproduce with `python -E -P experiments/kinetic_inventory.py`. Snapshot and
refetch commands in `data/raw/plbd_kinetics/README.md`.

| | |
|---|---|
| PLBD table | `experiment_spr`, ids 1–86, 82 rows |
| Isozymes | CA II (15), CA IX (15), CA VII (15), CA XIII (14), CA XII (13), CA I (10) |
| Compounds | 19, incl. acetazolamide (`C-00022`) and *p*-toluenesulfonamide (`C-MG0063`) |
| Series per row | 7-step dilution, 0.0156 – 2 µM |
| Implied traces | **574** |
| Conditions | 25 °C, pH 7.4, buffer `B-019` (phosphate, 140 mM NaCl/KCl) throughout |
| Recorded | `k_a_obs`, `k_d_obs`, `K_D,obs` and published intrinsic values — all 82/82 complete |
| Missing | `spr_file` 0 rows; `underlying_data` null in all 82; `device_id` unresolved |
| Dates | all recorded as 2016 |

### Raw-file coverage in PLBD, for context

The mechanism exists and is used heavily — just not for SPR.

| Link table | Rows | What it attaches |
|---|---|---|
| `tsa_file` | **2,282** | raw thermal-shift files (`.rex`, `.json`), 2017–2021 |
| `itc_file` | 16 | raw calorimetry, out of 1,217 ITC experiments |
| `sfa_file` | 0 | — |
| `spr_file` | **0** | the table this request would populate |

The paper's data-availability statement points at three Zenodo deposits, which
are the schema XML (10.5281/zenodo.7482008, CC-BY-4.0) and two code releases
(7468052, 7468801, GPL-2.0). None is a snapshot of the measurement data, so the
live server is the only source and `spr_file` being empty is the whole story.

### Why each fallback matters

| Fallback | What it would unlock |
|---|---|
| Multi-temperature SPR | Eyring analysis; separates activation enthalpy from binding enthalpy. The only condition axis our thermodynamic model already exploits, and it is entirely absent from the kinetics. |
| pH-series kinetics | Tests the linkage model on rates rather than equilibria — the one place the Wyman treatment makes an independent, checkable prediction. |
| Per-concentration residuals | Weak discrimination of 1:1 against two-step, without releasing raw data. |
