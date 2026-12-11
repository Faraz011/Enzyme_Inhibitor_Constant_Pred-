"""Synthetic data generator for the Phase 0b identifiability experiments.

stage2-ki-bindingdb-plan.md §8 / experiment-plan.md §5:

    Simulate pairs from known (dH0, dS0, dCp, pKa1, pKa2). Generate Ki at
    2-4 temperatures and 2-3 pH values. Add Gaussian noise at sigma = 0.44
    log units (the real reproducibility figure).

Sampling strategy: we draw a realistic pKi first, then a realistic dH0, and
*derive* dS0 from dG = dH0 - T0*dS0. Drawing dH0 and dS0 independently would
put most pairs outside the assayable pKi range, and deriving dS0 reproduces
the enthalpy-entropy correlation that real systems show.

Note on dS0 metrics: because dS0 is derived, it is centred near -10 J/mol/K
with a spread of ~50, so it crosses zero constantly and *relative* error on
dS0 is not a meaningful statistic. Use absolute error and correlation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import physics as P

NOISE_SIGMA_LOG = 0.44  # pKi reproducibility, JCIM 2024 / Kalliokoski 2013


@dataclass
class SyntheticSet:
    # per-pair ground truth, shape (n_pairs,)
    dH0: np.ndarray
    dS0: np.ndarray
    dCp: np.ndarray
    pKa1: np.ndarray
    pKa2: np.ndarray
    # per-record, shape (n_records,)
    pair_idx: np.ndarray
    T: np.ndarray
    pH: np.ndarray
    pKi_true: np.ndarray
    pKi_obs: np.ndarray
    # per-pair condition counts
    n_T: np.ndarray
    n_pH: np.ndarray
    noise_sigma: float

    @property
    def n_pairs(self) -> int:
        return len(self.dH0)

    @property
    def n_records(self) -> int:
        return len(self.pKi_obs)

    @property
    def records_per_pair(self) -> float:
        return self.n_records / self.n_pairs


def _ln_Ki_np(dH0, dS0, dCp, T):
    dH = dH0 + dCp * (T - P.T0)
    dS = dS0 * 1e-3 + dCp * np.log(T / P.T0)
    return (dH - T * dS) / (P.R * T)


def _pH_corr_np(pKa1, pKa2, pH):
    return np.log1p(10.0 ** (pKa1 - pH) + 10.0 ** (pH - pKa2))


def generate(
    n_pairs: int = 5000,
    multi_T: bool = True,
    noise_sigma: float = NOISE_SIGMA_LOG,
    seed: int = 0,
    T_lo: float = 283.15,
    T_hi: float = 313.15,
    pH_lo: float = 5.5,
    pH_hi: float = 9.0,
    n_T_fixed: int | None = None,
    n_pH_fixed: int | None = None,
    n_replicates: int = 1,
    dCp_zero: bool = False,
) -> SyntheticSet:
    """Generate a synthetic Ki dataset.

    multi_T=True   : 2-4 distinct temperatures per pair
    multi_T=False  : every record at T0 (the deliberate negative control;
                     only dG is identifiable there)
    n_T_fixed      : override, exactly this many distinct temperatures per
                     pair (1 == single-T). Spaced evenly across [T_lo, T_hi]
                     so coverage is controlled rather than random.
    n_pH_fixed     : exactly this many distinct pH values, evenly spaced
                     across [pH_lo, pH_hi].
    n_replicates   : independent repeat measurements of the whole condition
                     grid - this is what buys down the 0.44 noise floor.
    dCp_zero       : generate with dCp == 0 exactly (for testing the
                     2-parameter / linear van 't Hoff branch).
    """
    rng = np.random.default_rng(seed)

    # --- ground-truth thermodynamic parameters -----------------------------
    pKi_ref = rng.normal(6.5, 1.8, n_pairs).clip(2.0, 12.0)
    dG_ref = -np.log(10.0) * P.R * P.T0 * pKi_ref  # kJ/mol, negative
    dH0 = rng.normal(-40.0, 15.0, n_pairs)  # kJ/mol
    dS0 = (dH0 - dG_ref) / P.T0 * 1e3  # J/mol/K, derived
    if dCp_zero:
        dCp = np.zeros(n_pairs)
    else:
        dCp = -np.abs(rng.normal(2.0, 1.0, n_pairs))  # kJ/mol/K, negative
    pKa1 = rng.uniform(4.0, 6.5, n_pairs)
    pKa2 = rng.uniform(7.5, 10.0, n_pairs)

    # --- per-pair condition grids ------------------------------------------
    if n_T_fixed is not None:
        n_T = np.full(n_pairs, int(n_T_fixed))
    elif multi_T:
        n_T = rng.integers(2, 5, n_pairs)
    else:
        n_T = np.ones(n_pairs, dtype=int)

    if n_pH_fixed is not None:
        n_pH = np.full(n_pairs, int(n_pH_fixed))
    else:
        n_pH = rng.integers(2, 4, n_pairs)

    pair_idx, Ts, pHs = [], [], []
    for i in range(n_pairs):
        k = int(n_T[i])
        if k <= 1:
            T_i = np.array([P.T0])
        elif n_T_fixed is not None:
            T_i = np.linspace(T_lo, T_hi, k)  # controlled coverage
        else:
            T_i = rng.uniform(T_lo, T_hi, k)

        m = int(n_pH[i])
        if n_pH_fixed is not None:
            pH_i = np.linspace(pH_lo, pH_hi, m)
        else:
            pH_i = rng.uniform(pH_lo, pH_hi, m)

        for _ in range(n_replicates):
            for Tv in T_i:
                for pv in pH_i:
                    pair_idx.append(i)
                    Ts.append(Tv)
                    pHs.append(pv)

    pair_idx = np.asarray(pair_idx)
    T = np.asarray(Ts)
    pH = np.asarray(pHs)

    # --- forward model + noise --------------------------------------------
    lnK = _ln_Ki_np(dH0[pair_idx], dS0[pair_idx], dCp[pair_idx], T)
    lnK = lnK + _pH_corr_np(pKa1[pair_idx], pKa2[pair_idx], pH)
    pKi_true = -lnK / np.log(10.0)
    noise = rng.normal(0.0, noise_sigma, pKi_true.shape) if noise_sigma > 0 else 0.0
    pKi_obs = pKi_true + noise

    return SyntheticSet(
        dH0=dH0, dS0=dS0, dCp=dCp, pKa1=pKa1, pKa2=pKa2,
        pair_idx=pair_idx, T=T, pH=pH,
        pKi_true=pKi_true, pKi_obs=pKi_obs,
        n_T=n_T, n_pH=n_pH, noise_sigma=noise_sigma,
    )


@dataclass
class EncoderTask(SyntheticSet):
    """A SyntheticSet plus per-pair embeddings, for the encoder experiment."""
    z: np.ndarray = None  # (n_pairs, d_embed)


def generate_encoder_task(
    n_pairs: int = 3000,
    d_embed: int = 64,
    n_T: int = 8,
    n_pH: int = 3,
    T_lo: float = 283.15,
    T_hi: float = 318.15,
    pH_lo: float = 5.5,
    pH_hi: float = 8.5,
    noise_sigma: float = NOISE_SIGMA_LOG,
    seed: int = 0,
) -> EncoderTask:
    """Build a task where the true physics parameters are a smooth, learnable
    function of a per-pair embedding.

    This stands in for "ESM-2 + ChemBERTa embedding -> thermodynamic
    parameters". The point is not the realism of the embedding but that a
    *shared* mapping has to be learned across all pairs, which is what the real
    architecture does and what the per-pair fit in recovery.py deliberately
    does not.

    Temperatures are an even grid across [T_lo, T_hi] so that a train window
    can be carved out of the middle and the rest used for extrapolation.
    """
    rng = np.random.default_rng(seed)

    z = rng.normal(0.0, 1.0, (n_pairs, d_embed))

    # fixed random smooth map z -> 5 latent factors in (-1, 1)
    W1 = rng.normal(0, 1 / np.sqrt(d_embed), (d_embed, 32))
    W2 = rng.normal(0, 1 / np.sqrt(32), (32, 5))
    raw = np.tanh(np.tanh(z @ W1) @ W2 * 2.0)

    dH0 = -40.0 + 15.0 * raw[:, 0]
    pKi_ref = (6.5 + 1.8 * raw[:, 1]).clip(2.0, 12.0)
    dG_ref = -np.log(10.0) * P.R * P.T0 * pKi_ref
    dS0 = (dH0 - dG_ref) / P.T0 * 1e3
    dCp = -(2.0 + 1.0 * raw[:, 2]).clip(0.2, None)
    pKa1 = 4.0 + 2.5 * (raw[:, 3] + 1.0) / 2.0
    pKa2 = 7.5 + 2.5 * (raw[:, 4] + 1.0) / 2.0

    T_grid = np.linspace(T_lo, T_hi, n_T)
    pH_grid = np.linspace(pH_lo, pH_hi, n_pH)
    TT, PP = np.meshgrid(T_grid, pH_grid, indexing="ij")
    TT, PP = TT.ravel(), PP.ravel()
    per_pair = TT.size

    pair_idx = np.repeat(np.arange(n_pairs), per_pair)
    T = np.tile(TT, n_pairs)
    pH = np.tile(PP, n_pairs)

    lnK = _ln_Ki_np(dH0[pair_idx], dS0[pair_idx], dCp[pair_idx], T)
    lnK = lnK + _pH_corr_np(pKa1[pair_idx], pKa2[pair_idx], pH)
    pKi_true = -lnK / np.log(10.0)
    pKi_obs = pKi_true + rng.normal(0.0, noise_sigma, pKi_true.shape)

    return EncoderTask(
        dH0=dH0, dS0=dS0, dCp=dCp, pKa1=pKa1, pKa2=pKa2,
        pair_idx=pair_idx, T=T, pH=pH,
        pKi_true=pKi_true, pKi_obs=pKi_obs,
        n_T=np.full(n_pairs, n_T), n_pH=np.full(n_pairs, n_pH),
        noise_sigma=noise_sigma, z=z,
    )
