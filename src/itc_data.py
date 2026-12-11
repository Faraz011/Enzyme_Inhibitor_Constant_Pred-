"""Dataset assembly for the PLBD ITC physics route.

1,217 ITC records, 199 compounds, 14 UniProt entries, 13 buffers, T 7-43 C,
pH 5.5-11.5. Small enough that every modelling choice here is driven by
overfitting risk rather than by compute.

Featurisation
-------------
Morgan bits for the compound (512, not the 1,024 used for BindingDB: there are
199 distinct compounds, so wider fingerprints only add free parameters), and
amino-acid composition plus length for the protein. The 400 dipeptide features
from src/features.py are deliberately dropped -- with 14 distinct proteins they
would be a memorisation table, not a featurisation.

Splits
------
Five, each answering a different question:

  random_pair     grouped by (compound, protein) so no pair straddles folds.
                  The in-distribution number.
  cold_compound   unseen compounds. Tests the encoder.
  buffer_holdout  train on the two dominant buffers, test on the other eleven.
                  Tests the enthalpy linkage, which is the validated physics.
  T_holdout       train at 37 C only, test everywhere else. This is the
                  sharpest test of the route: a direct model given T as a
                  feature has seen no temperature variation at all and can only
                  predict a constant, while the physics model extrapolates
                  along van 't Hoff using the ITC-measured enthalpy. The
                  BindingDB route could not run this experiment, because there
                  dH was a latent with a flat direction rather than a label.
  pH_holdout      train at pH 7.0 only, test everywhere else. Tests the
                  affinity linkage, which this dataset could not validate.

Validation folds always come from the *training* conditions. Tuning on the
held-out condition would quietly convert extrapolation into interpolation.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import features as FEAT  # noqa: E402

MORGAN_BITS = 512
T_REF_C = 37.0
PH_REF = 7.0
MAIN_BUFFERS = (1.0, 2.0)

# Columns the physics layer consumes, with the scale each is divided by when it
# is also handed to a baseline as a plain input feature.
LINKAGE_COLS = {
    "pKa_cmpd": 10.0, "dHa_cmpd": 40.0,
    "pKa_Zn": 10.0, "dHa_Zn": 40.0,
    "pKa_buf": 10.0, "dHa_buf": 40.0,
}

# Per-pair structural columns, with the divisor that puts each on an O(1)
# scale. Grouped by physics term because the three terms have DIFFERENT
# support and therefore need separate masks: desolvation geometry exists on
# every structural row, His64 only where residue 64 is actually a histidine.
#
# n_water_5a and water_bfac_ratio are deliberately ABSENT. They correlate
# -0.455 and -0.444 with resolution, so a model given them learns
# crystallographic practice rather than solvation. n_water_bridging survives
# the same check at -0.169 because it has to satisfy a geometric criterion.
# The enzyme the two enzyme-holdout splits are built on. CA IX is the oncology
# target and the data-poorest isoform that still has enough rows to score:
# 29 ITC affinity rows over 25 compounds. CA IV (17), CA VI (6), CA VA (4) and
# CA VB (2) cannot support a held-out test set at all, which is a fact about
# the data and the reason this is a single named isoform rather than a sweep.
FEWSHOT_ENZYME = "CA IX"
FEWSHOT_TRAIN_FRAC = 0.40
# The enzyme carved out of training and into VALIDATION for the `_ve`
# variants, so that model selection happens in the regime the test rows
# occupy (gap (h)). A carbonic anhydrase and an established CA IX donor,
# because section 5.3 found pooling to be family-conditional -- a HSP 90
# validation enzyme would select for a regime CA IX is not in. CA VII is the
# mid-sized choice: 150 ITC rows over 106 compounds is enough signal to
# select on, and it costs the fewest auxiliary rows (779) of the candidates
# that size.
VAL_ENZYME = "CA VII"

STRUCT_DESOLV = {"buried_sasa": 400.0, "buried_frac": 1.0,
                 "buried_apolar": 200.0, "buried_polar": 200.0,
                 "n_charged_within_12a": 10.0}
STRUCT_WATER = {"n_water_bridging": 2.0}
STRUCT_HIS64 = {"his64_ne2_zn_dist": 10.0, "his64_lig_dist": 10.0}
STRUCT_CONTROL = {"resolution": 2.0, "n_structures_for_pair": 2.0}


def morgan(smiles: str, bits: int = MORGAN_BITS) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=bits)
    out = np.zeros(bits, dtype=np.float32)
    if not isinstance(smiles, str) or not smiles:
        return out
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return out
    return gen.GetFingerprintAsNumPy(mol).astype(np.float32)


def protein_vec(seq: str) -> np.ndarray:
    """AA composition (20) + length descriptors (3), sliced from features.py."""
    f = FEAT.protein_features(seq)
    return np.concatenate([f[:FEAT.N_AA], f[-3:]]).astype(np.float32)


def _struct_block(df: pd.DataFrame, verbose: bool = True):
    """Per-pair structural features with one mask per physics term, or None.

    Three rules, each of them load-bearing:

    ONE MASK PER TERM. Desolvation geometry is defined on all 397 structural
    rows; His64 only on the 253 where residue 64 is histidine at all. A single
    has_structure flag would silently impute two of the three terms.

    NOTHING IS IMPUTED TO A PLAUSIBLE VALUE. A missing column becomes 0 after
    scaling, which is outside the live range of every column carried here
    (buried_frac spans 0.62-0.92, resolution 0.98-2.50), and the term's own
    mask says it is missing. An imputed value that looks informative is the
    mistake that inflated a multi-condition count by 89% earlier on.

    THE MASK IS AN ISOFORM PROXY, AND THAT IS WHY SCORING IS SPLIT. Structural
    coverage is missing not at random by isoform -- CA VII (149 ITC rows) and
    CA I (126) have none at all, 281 ITC rows in total -- and isoform is the
    split variable. train_itc.py therefore reports the structure-bearing and
    structure-free test rows separately: within either subset the mask is
    constant and cannot stand in for the isoform.
    """
    groups = (("desolv", STRUCT_DESOLV), ("water", STRUCT_WATER),
              ("his64", STRUCT_HIS64), ("ctrl", STRUCT_CONTROL))
    if not any(c in df.columns for _, g in groups for c in g):
        return None, ()

    cols, names = [], []
    for term, spec in groups:
        present = [c for c in spec if c in df.columns]
        if not present:
            continue
        live = np.ones(len(df), bool)
        for c in present:
            v = pd.to_numeric(df[c], errors="coerce").to_numpy(np.float64)
            live &= np.isfinite(v)
            cols.append(np.where(np.isfinite(v), v, 0.0) / spec[c])
            names.append(c)
        cols.append(live.astype(np.float64))
        names.append(f"mask_{term}")

    # His64 identity and rotamer, as plain indicators under the his64 mask.
    if "his64_present" in df.columns:
        cols.append(df["his64_present"].fillna(False).to_numpy(bool)
                    .astype(np.float64))
        names.append("his64_present")
    if "his64_conf" in df.columns:
        cols.append((df["his64_conf"].astype("string").str.lower() == "in")
                    .fillna(False).to_numpy(bool).astype(np.float64))
        names.append("his64_conf_in")

    x = np.stack(cols, axis=1).astype(np.float32)
    if verbose:
        hs = (df["has_structure"].fillna(False).to_numpy(bool)
              if "has_structure" in df.columns else None)
        print(f"  structural block: {x.shape[1]} columns "
              f"({', '.join(names)})")
        if hs is not None:
            print(f"    rows with any structure {int(hs.sum()):,} of "
                  f"{len(df):,} ({100 * hs.mean():.1f}%)")
        for term, _ in groups:
            k = f"mask_{term}"
            if k in names:
                print(f"    mask_{term:7s} live on "
                      f"{int(x[:, names.index(k)].sum()):,} rows")
    return x, tuple(names)


@dataclass
class ITCData:
    df: pd.DataFrame
    pair_x: torch.Tensor        # compound + protein features
    cond_basic: torch.Tensor    # T, pH
    cond_full: torch.Tensor     # T, pH, every linkage input, masks, products
    phys: dict                  # tensors the physics layer consumes
    y_pkd: torch.Tensor
    y_dh: torch.Tensor
    m_pkd: torch.Tensor         # 1 where the label exists
    m_dh: torch.Tensor
    m_aux: torch.Tensor         # 1 on auxiliary-technique (TSA) rows
    stats_by_split: dict      # per split, from that split's TRAIN rows only
    splits: dict
    struct: torch.Tensor | None = None   # per-pair structural block, or None
    struct_cols: tuple = ()              # its column names, in order

    @property
    def n(self) -> int:
        return len(self.df)

    def stats_for(self, split: str) -> dict:
        """Label statistics for one split, computed from its train rows only.

        There is deliberately no dataset-wide `stats` attribute. These numbers
        are the loss denominators, the zero-init head offsets and the constant
        baseline that skill_vs_train_mean is scored against, so a consumer that
        forgets to name a split must fail loudly rather than quietly reach for
        a global that saw the test labels.
        """
        if split not in self.stats_by_split:
            raise KeyError(f"unknown split {split!r}; expected one of "
                           f"{sorted(self.stats_by_split)}")
        return self.stats_by_split[split]


def _label_stats(y_pkd: np.ndarray, y_dh: np.ndarray,
                 train: np.ndarray) -> dict:
    """Label mean/sd from TRAINING rows only.

    Both targets are partly missing (pKd 1193/1198 rows, dH 1183/1198), so the
    reductions run over the training rows that actually carry a label. A split
    whose training rows carry fewer than two live labels for either target is
    not trainable, and raises here rather than handing back a zero sd for the
    loss to divide by.
    """
    out = {}
    for key, y in (("pkd", y_pkd), ("dh", y_dh)):
        v = y[train]
        v = v[np.isfinite(v)]
        if v.size < 2:
            raise ValueError(f"split carries {v.size} live {key} labels in "
                             "train; cannot form label statistics")
        out[f"{key}_mean"] = float(v.mean())
        out[f"{key}_sd"] = float(v.std())
    return out


def _impute(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (values with missing replaced by a neutral constant, mask).

    The neutral constant never reaches a loss: the physics layer multiplies the
    term by the mask, and the baselines receive the mask as its own feature.
    Imputing with a constant rather than the column mean keeps a missing value
    from looking like an informative one -- the mistake that inflated the
    BindingDB multi-condition count by 89% (findings section 9).
    """
    v = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
    m = np.isfinite(v).astype(np.float32)
    neutral = 7.0 if col.startswith("pKa") else 0.0
    return np.where(np.isfinite(v), v, neutral).astype(np.float32), m


def load(path: Path | str | None = None, seed: int = 0,
         verbose: bool = True, with_struct: bool = False) -> ITCData:
    """Build the modelling tensors from one parquet table.

    `path` matters more than it looks. The default, plbd_itc.parquet, is the
    ITC-only build (1,198 usable rows, NO auxiliary rows), and every result in
    results/itc_ladder.json was produced on it. plbd_merged.parquet adds
    PLBD's thermal-shift measurements: 10,164 rows of which 8,966 are
    auxiliary, which is the only way the technique offset and the
    inverse-variance weight in itc_model are exercised at all.

    `with_struct` appends the per-pair structural block (see _struct_block) to
    pair_x. It requires plbd_merged_struct.parquet; on a table without the
    structural columns it is a no-op and says so. Note that the feature
    dimension therefore depends on both arguments, so a checkpoint is not
    portable between them.
    """
    path = Path(path) if path else ROOT / "data" / "processed" / "plbd_itc.parquet"
    df = pd.read_parquet(path)
    if verbose:
        print(f"  table {Path(path).name}")

    # A row is usable if it carries at least one of the two labels and the two
    # conditions the physics needs.
    df = df[(df.Kb_obs.notna() | df.dH_obs.notna())
            & df.T_K.notna() & df.pH.notna()].reset_index(drop=True)

    df["iso"] = df.isozyme.fillna("prot" + df.prot_id.astype(str)).str.strip()
    df["pair"] = df.cmpd_id.astype(str) + "|" + df.iso
    if verbose:
        print(f"  rows {len(df):,}  pairs {df.pair.nunique():,}  "
              f"compounds {df.cmpd_id.nunique()}  proteins {df.prot_id.nunique()}")

    # ---- features -------------------------------------------------------
    lig = {s: morgan(s) for s in df.smiles.dropna().unique()}
    pro = {s: protein_vec(s) for s in df.sequence.dropna().unique()}
    L = np.stack([lig.get(s, np.zeros(MORGAN_BITS, np.float32)) for s in df.smiles])
    P = np.stack([pro.get(s, np.zeros(FEAT.N_AA + 3, np.float32)) for s in df.sequence])
    # Drop fingerprint bits that are constant across the dataset: they can
    # carry no information and only add parameters.
    keep = L.std(axis=0) > 0
    L = L[:, keep]
    pair_x = np.concatenate([L, P], axis=1).astype(np.float32)
    if verbose:
        print(f"  features: {L.shape[1]} informative Morgan bits "
              f"(of {MORGAN_BITS}) + {P.shape[1]} protein = {pair_x.shape[1]}")

    # ---- structural block -----------------------------------------------
    # These are PAIR-level quantities, not conditions, so they belong in
    # pair_x. That placement is what lets rungs C/D/E consume them while
    # still never seeing a temperature, a pH or a buffer.
    struct, struct_cols = (None, ())
    if with_struct:
        struct, struct_cols = _struct_block(df, verbose=verbose)
        if struct is None:
            print(f"  WARNING: --struct requested but {Path(path).name} "
                  f"carries no structural columns; run src/structure_join.py "
                  f"and load plbd_merged_struct.parquet. Continuing without.")
        else:
            pair_x = np.concatenate([pair_x, struct], axis=1)
            if verbose:
                print(f"  pair_x with structure: {pair_x.shape[1]} "
                      f"(+{struct.shape[1]})")

    # ---- physics inputs -------------------------------------------------
    vals, masks = {}, {}
    for c in LINKAGE_COLS:
        vals[c], masks[c] = _impute(df, c)
    T_K = df.T_K.to_numpy(np.float32)
    pH = df.pH.to_numpy(np.float32)

    # A term is live only when every input it needs is present.
    m_exch = (masks["pKa_cmpd"] * masks["dHa_cmpd"] * masks["dHa_buf"])
    m_zn = (masks["pKa_Zn"] * masks["dHa_Zn"])
    if verbose:
        print(f"  linkage terms live: proton exchange {int(m_exch.sum()):,} rows, "
              f"Zn site {int(m_zn.sum()):,} rows")

    t = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float32))
    phys = dict(
        T=t(T_K), pH=t(pH),
        pKa_cmpd=t(vals["pKa_cmpd"]), dHa_cmpd=t(vals["dHa_cmpd"]),
        pKa_Zn=t(vals["pKa_Zn"]), dHa_Zn=t(vals["dHa_Zn"]),
        dHa_buf=t(vals["dHa_buf"]),
        mask_exch=t(m_exch), mask_zn=t(m_zn),
        mask_pka_cmpd=t(masks["pKa_cmpd"]), mask_pka_Zn=t(masks["pKa_Zn"]),
    )

    # ---- condition features for the baselines ---------------------------
    T_s = (T_K - (273.15 + T_REF_C)) / 10.0
    pH_s = pH - PH_REF
    basic = np.stack([T_s, pH_s], axis=1)
    cols = [basic]
    for c, scale in LINKAGE_COLS.items():
        cols.append((vals[c] / scale)[:, None])
        cols.append(masks[c][:, None])
    # the physics products themselves, so the strong baseline is handed the
    # engineered feature and only the *structure* separates it from the model
    f_c = 1.0 / (1.0 + np.power(10.0, pH - vals["pKa_cmpd"]))
    f_z = 1.0 / (1.0 + np.power(10.0, pH - vals["pKa_Zn"]))
    cols += [
        (f_c * (vals["dHa_buf"] - vals["dHa_cmpd"]) * m_exch / 40.0)[:, None],
        ((1.0 - f_z) * vals["dHa_Zn"] * m_zn / 40.0)[:, None],
        (f_c * m_exch)[:, None], (f_z * m_zn)[:, None],
        m_exch[:, None], m_zn[:, None],
    ]
    cond_full = np.concatenate(cols, axis=1).astype(np.float32)

    # ---- labels ---------------------------------------------------------
    y_pkd = df.pKd_obs.to_numpy(np.float64, na_value=np.nan)
    y_dh = df.dH_obs.to_numpy(np.float64, na_value=np.nan)
    m_pkd = np.isfinite(y_pkd).astype(np.float32)
    m_dh = np.isfinite(y_dh).astype(np.float32)
    # Auxiliary technique rows. TSA records affinity but never enthalpy, so
    # m_dh is already 0 there and the enthalpy term of the loss masks itself
    # off; m_aux is what lets the model carry a technique offset and the loss
    # weight those rows by their own precision.
    is_aux = ((df["technique"].to_numpy() != "ITC")
              if "technique" in df.columns else np.zeros(len(df), bool))
    m_aux = is_aux.astype(np.float32)
    # Label statistics are per split and come from that split's TRAIN rows
    # only. An earlier version computed one dict over the whole frame before
    # splitting, which put test labels into the loss denominators, the head
    # offsets and the constant baseline at once. The splits therefore have to
    # be built BEFORE the statistics, not alongside them.
    splits = make_splits(df, seed=seed, verbose=verbose)
    # ITC rows only, even though train now also holds TSA rows. These numbers
    # are the loss denominators, the zero-init head offsets and the constant
    # baseline. TSA labels have a +0.301 offset and a far wider spread
    # (sd 1.66 vs 0.90), so folding them in would move every denominator and
    # silently make each metric incomparable with the ITC-only results.
    stats_by_split = {name: _label_stats(y_pkd, y_dh, s["train"] & ~is_aux)
                      for name, s in splits.items()}

    data = ITCData(
        df=df, pair_x=t(pair_x), cond_basic=t(basic), cond_full=t(cond_full),
        phys=phys,
        y_pkd=t(np.nan_to_num(y_pkd)), y_dh=t(np.nan_to_num(y_dh)),
        m_pkd=t(m_pkd), m_dh=t(m_dh), m_aux=t(m_aux),
        stats_by_split=stats_by_split,
        splits=splits,
        struct=t(struct) if struct is not None else None,
        struct_cols=struct_cols,
    )
    return data


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------

def _group_holdout(groups: pd.Series, frac: float, seed: int) -> np.ndarray:
    """Boolean test mask holding out whole groups, approximately frac of rows."""
    rng = np.random.default_rng(seed)
    # via numpy object array: shuffling a pandas/Arrow extension array in place
    # is not guaranteed to be a permutation and can duplicate entries.
    uniq = np.asarray(list(groups.unique()), dtype=object)
    rng.shuffle(uniq)
    sizes = groups.value_counts()
    target = frac * len(groups)
    taken, got = [], 0
    for g in uniq:
        if got >= target:
            break
        taken.append(g)
        got += sizes[g]
    return groups.isin(taken).to_numpy()


def _carve_val(train_mask: np.ndarray, groups: pd.Series, seed: int,
               frac: float = 0.15) -> tuple[np.ndarray, np.ndarray]:
    """Split a training mask into (train, val), holding out whole groups.

    Val is drawn from the training rows only, so for the condition holdouts it
    shares the training conditions. That is the point: early stopping must not
    see the condition it will be judged on.
    """
    idx = np.flatnonzero(train_mask)
    sub = groups.iloc[idx]
    val_sub = _group_holdout(sub, frac, seed + 991)
    val = np.zeros_like(train_mask)
    val[idx[val_sub]] = True
    return train_mask & ~val, val


def _is_itc(df: pd.DataFrame) -> np.ndarray:
    return ((df["technique"].to_numpy() == "ITC")
            if "technique" in df.columns else np.ones(len(df), bool))


def enzyme_rules(df: pd.DataFrame, target: str, seed: int = 0,
                 frac: float = FEWSHOT_TRAIN_FRAC,
                 rng_offset: int = 11) -> dict:
    """The zero-shot and few-shot holdout rules for ANY target enzyme.

    `make_splits` calls this for CA IX (the test target, rng_offset 11) and
    for CA VII (the validation enzyme of the _ve variants, rng_offset 13).
    The leave-one-enzyme-out selection in `experiments/loeo_select.py` calls
    it for each donor, which is why it is public and takes the target by
    name: a donor cell has to be built the same way the real cell is, or the
    penalty it chooses is chosen in a different regime and the whole point of
    the protocol is lost.

    The offsets keep each caller's compound draw independent, so adding a
    donor cannot reshuffle which of CA IX's compounds stay in training.
    """
    iso = df["iso"].to_numpy()
    is_t = iso == target
    if not is_t.sum():
        raise KeyError(f"no rows for enzyme {target!r}")
    g_cmpd = df.cmpd_id.astype(str)
    cs = g_cmpd[is_t & _is_itc(df)].unique()
    n_keep = max(1, int(round(len(cs) * frac)))
    keep = set(np.random.default_rng(seed + rng_offset).permutation(cs)[:n_keep])
    return dict(holdout=is_t,
                fewshot=is_t & ~g_cmpd.isin(keep).to_numpy(),
                n_compounds=len(cs), n_keep=n_keep)


def assemble_split(df: pd.DataFrame, rule: np.ndarray, seed: int = 0,
                   val_enz: np.ndarray | None = None) -> dict:
    """train/val/test from a holdout rule, the way `make_splits` builds them.

    Held out rows leave BOTH techniques; auxiliary rows the rule rejects
    rejoin train; test is ITC only. `val_enz`, when given, is a second
    enzyme whose ITC rows become validation and whose every row leaves
    train -- the _ve mechanism of section 5.6.
    """
    is_itc = _is_itc(df)
    elig = (~rule) & is_itc
    if val_enz is not None:
        elig = elig & ~val_enz
    tr, va = _carve_val(elig, df.pair, seed)
    tr = tr | ((~rule) & ~is_itc)
    if val_enz is not None:
        # its ITC rows become validation; every row of it, auxiliary
        # included, leaves train, or the intercept would not be zero
        va = va | (val_enz & is_itc)
        tr = tr & ~val_enz
    return dict(train=tr, val=va, test=rule & is_itc)


def register_split(data, name: str, rule: np.ndarray, seed: int = 0,
                   val_enz: np.ndarray | None = None,
                   test: np.ndarray | None = None) -> str:
    """Add a split to an already-loaded ITCData, label statistics included.

    `stats_for` raises on an unknown split by design -- it is the guard that
    stopped an earlier version computing one statistics dict over the whole
    frame -- so a split added after `load` has to bring its own. They come
    from the new split's TRAIN rows only, the way `load` builds them, and
    from the raw labels in `data.df` rather than `data.y_pkd`, whose missing
    entries have already been replaced by zero.

    `test` overrides the rule's test rows. That is what the
    leave-one-enzyme-out cells of `experiments/loeo_select.py` need: each
    holds out the real target AND a donor, so that the model being judged
    has never seen the target either, but scores the donor alone.
    """
    sp = assemble_split(data.df, rule, seed, val_enz)
    if test is not None:
        sp["test"] = test & _is_itc(data.df)
    y_pkd = data.df.pKd_obs.to_numpy(np.float64, na_value=np.nan)
    y_dh = data.df.dH_obs.to_numpy(np.float64, na_value=np.nan)
    data.splits[name] = sp
    data.stats_by_split[name] = _label_stats(y_pkd, y_dh,
                                             sp["train"] & _is_itc(data.df))
    return name


def make_splits(df: pd.DataFrame, seed: int = 0,
                verbose: bool = True) -> dict:
    g_pair = df.pair
    g_cmpd = df.cmpd_id.astype(str)

    # Auxiliary techniques (TSA) are TRAINING-ONLY, and they are held to the
    # same condition restriction as the ITC training rows.
    #
    # Each split is a rule evaluated on every row. test takes only the ITC
    # rows the rule selects, so every test set stays bit-identical to the
    # ITC-only build and the numbers remain comparable. train takes the rows
    # the rule rejects, from both techniques -- which is what keeps the splits
    # honest. Letting TSA rows into train merely because they are not ITC
    # would break three things at once:
    #   T_holdout relies on training temperature having ZERO variance (see
    #     below); TSA measures at 25 C as well as 37 C, so admitting its 25 C
    #     rows would silently turn this split into T_holdout_2temp and the
    #     headline physics result with it.
    #   pH_holdout likewise trains at pH 7.0 only, and TSA also runs at 7.5.
    #   cold_compound and random_pair hold out whole groups, and TSA shares
    #     169 of its compounds with ITC, so those rows would reveal exactly
    #     the groups being tested.
    # Applying the rule to TSA rows too closes all three: a TSA row the rule
    # selects is used by neither side.
    #
    # The group selections are drawn from the ITC rows alone, so adding TSA
    # cannot reshuffle which compounds and pairs are held out.
    is_itc = _is_itc(df)
    itc_rows = np.flatnonzero(is_itc)
    test_pairs = set(g_pair.iloc[itc_rows][
        _group_holdout(g_pair.iloc[itc_rows], 0.20, seed)])
    test_cmpds = set(g_cmpd.iloc[itc_rows][
        _group_holdout(g_cmpd.iloc[itc_rows], 0.20, seed + 7)])

    raw = {
        "random_pair": g_pair.isin(test_pairs).to_numpy(),
        "cold_compound": g_cmpd.isin(test_cmpds).to_numpy(),
        "buffer_holdout": ~df.buffer_id.isin(MAIN_BUFFERS).to_numpy(),
        "T_holdout": (df.T_C.to_numpy() != T_REF_C),
        # The fairer temperature test. In T_holdout the training rows are all
        # at 37 C, so temperature has zero variance and a direct model cannot
        # learn a trend from it even in principle -- beating it there shows
        # only that physics supplies what the data omits. Here training spans
        # 25 and 37 C, so the baseline HAS seen temperature move and could fit
        # a trend; the physics only wins if extrapolating beyond the training
        # range beats interpolating a learned one.
        "T_holdout_2temp": ~np.isin(df.T_C.to_numpy(), (25.0, 37.0)),
        "pH_holdout": (np.abs(df.pH.to_numpy() - PH_REF) > 1e-6),
    }

    # Enzyme holdouts, for framework components 3 and 4.
    #
    # None of the six splits above holds out an ENZYME: every isoform appears
    # in training in all of them, so they measure pooling across enzymes but
    # say nothing about reaching a new one. These two do, on the data-poorest
    # measurable isoform -- which is the case the project exists to serve.
    #
    #   enzyme_holdout   every row of that isoform is held out, auxiliary rows
    #                    included. Zero-shot: the per-enzyme random intercept
    #                    is exactly 0 because no training row incremented its
    #                    count, so this measures the pooled fallback.
    #   enzyme_fewshot   a compound-grouped fraction of the isoform stays in
    #                    training. Few-shot: the intercept is fitted from
    #                    those rows in closed form, with no fine-tuning, and
    #                    scored on the isoform's other compounds.
    #
    # The fraction is held out BY COMPOUND, so no compound is on both sides
    # and the test is generalisation to new chemistry on a barely-measured
    # enzyme rather than interpolation within it.
    iso = df["iso"].to_numpy()
    is_fs = iso == FEWSHOT_ENZYME
    if is_fs.sum():
        r_fs = enzyme_rules(df, FEWSHOT_ENZYME, seed)
        raw["enzyme_holdout"] = r_fs["holdout"]
        raw["enzyme_fewshot"] = r_fs["fewshot"]
        if verbose:
            print(f"  enzyme holdout target {FEWSHOT_ENZYME!r}: "
                  f"{int((is_fs & is_itc).sum())} ITC rows over "
                  f"{r_fs['n_compounds']} compounds; few-shot keeps "
                  f"{r_fs['n_keep']} compounds in train")
    elif verbose:
        print(f"  no rows for enzyme holdout target {FEWSHOT_ENZYME!r}; "
              "those two splits are omitted")
    # Gap (h). The two splits above select in the WRONG REGIME. Their
    # validation rows are all enzymes the offset table has seen, while the
    # test enzyme's offset is exactly 0 (holdout) or fitted from a handful of
    # rows (few-shot). So the stopping epoch, the hyperparameters and lam_enz
    # are all chosen somewhere the test rows never are, and section 5.5
    # measured what that costs: tuning the effect-OFF arm makes every
    # `enzyme_holdout` rung worse, and validation picks the test-preferred
    # lam_enz in 1 of 6 cells.
    #
    # These variants carve a SECOND enzyme out of training and into
    # validation, mirroring whatever the test enzyme gets:
    #
    #   enzyme_holdout_ve   the validation enzyme leaves training entirely,
    #                       auxiliary rows included, so its intercept is also
    #                       exactly 0 -- the test enzyme's regime.
    #   enzyme_fewshot_ve   the validation enzyme keeps the same
    #                       compound-grouped fraction in training as the test
    #                       enzyme does, so its intercept is also fitted from
    #                       a handful of rows.
    #
    # Compounds still cross the boundary -- a compound measured on the
    # validation enzyme usually appears on other isoforms in training. That is
    # not a leak to fix: the test rows have exactly the same property, since
    # CA IX's compounds appear on other carbonic anhydrases too. It is what
    # makes validation resemble test rather than something harder.
    val_enz: dict = {}
    is_ve = iso == VAL_ENZYME
    if is_fs.sum() and is_ve.sum():
        r_ve = enzyme_rules(df, VAL_ENZYME, seed, rng_offset=13)
        raw["enzyme_holdout_ve"] = raw["enzyme_holdout"]
        val_enz["enzyme_holdout_ve"] = r_ve["holdout"]
        raw["enzyme_fewshot_ve"] = raw["enzyme_fewshot"]
        val_enz["enzyme_fewshot_ve"] = r_ve["fewshot"]
        if verbose:
            print(f"  validation enzyme {VAL_ENZYME!r}: "
                  f"{int((is_ve & is_itc).sum())} ITC rows over "
                  f"{r_ve['n_compounds']} compounds; the _ve variants move "
                  "it out of train")
    elif is_fs.sum() and verbose:
        print(f"  no rows for validation enzyme {VAL_ENZYME!r}; "
              "the _ve variants are omitted")

    out = {}
    for name, rule in raw.items():
        # val is carved from the ITC training rows only: model selection on
        # labels that disagree with ITC by 0.589 pKd would mis-select.
        sp = assemble_split(df, rule, seed, val_enz.get(name))
        out[name] = sp
        tr, va, test = sp["train"], sp["val"], sp["test"]
        if verbose:
            aux = int((tr & ~is_itc).sum())
            print(f"  split {name:16s} train {int(tr.sum()):5d} "
                  f"({aux:5d} aux)  val {int(va.sum()):4d}  "
                  f"test {int(test.sum()):4d}")
    return out


def split_integrity(df: pd.DataFrame, splits: dict) -> dict:
    """Pairs that straddle train and test.

    For random_pair and cold_compound this must be zero. For the three
    condition holdouts it must NOT be zero -- the same pair measured at two
    temperatures is exactly the signal those splits probe, so pair integrity
    would defeat them (findings section 10 made the same distinction).
    """
    rep = {}
    for name, s in splits.items():
        tr = set(df.pair[s["train"] | s["val"]])
        te = set(df.pair[s["test"]])
        rep[name] = len(tr & te)
    return rep


if __name__ == "__main__":
    d = load()
    print("\n  label coverage: pKd %d, dH %d, both %d"
          % (int(d.m_pkd.sum()), int(d.m_dh.sum()),
             int((d.m_pkd * d.m_dh).sum())))
    for name, st in d.stats_by_split.items():
        print(f"  stats[{name:16s}]",
              {k: round(v, 3) for k, v in st.items()})
    print("  cond_basic", tuple(d.cond_basic.shape),
          " cond_full", tuple(d.cond_full.shape))
    print("  straddling pairs:", split_integrity(d.df, d.splits))
