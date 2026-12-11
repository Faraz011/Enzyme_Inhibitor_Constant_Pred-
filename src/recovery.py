"""Per-pair maximum-likelihood recovery of the physics parameters.

This fits the physics layer directly, one free parameter set per pair, with no
encoder. That isolates identifiability of the thermodynamic decomposition from
anything to do with representation learning.

It is deliberately the *hardest* version of the problem: in the real model the
six heads are produced by an encoder shared across every pair, so thousands of
pairs constrain one mapping. Here each pair must stand on its own data alone.
Parameters that are unrecoverable here may still be recoverable by the shared
encoder; parameters that are recoverable here are safe.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch

import physics as P

DT = torch.float64
LN10 = math.log(10.0)

# parameter scales, so every raw variable is O(1) for the optimiser
SCALE_H = 50.0  # kJ/mol
SCALE_S = 100.0  # J/mol/K
SCALE_CP = 2.0  # kJ/mol/K


def unpack(raw: dict, fit_dCp: bool = True) -> dict:
    """Constrained heads, identical to the model's (stage2 §5)."""
    dCp = (
        -torch.nn.functional.softplus(raw["c"]) * SCALE_CP
        if fit_dCp
        else torch.zeros_like(raw["h"])
    )
    return {
        "dH0": raw["h"] * SCALE_H,
        "dS0": raw["s"] * SCALE_S,
        "dCp": dCp,
        "pKa1": 2.0 + 10.0 * torch.sigmoid(raw["a1"]),
        "pKa2": 2.0 + 10.0 * torch.sigmoid(raw["a2"]),
    }


def fit_per_pair(
    ds,
    steps: int = 4000,
    lr: float = 0.05,
    fit_dCp: bool = True,
    fit_pH: bool = True,
    verbose: bool = False,
) -> dict:
    """fit_pH=False drops the Dixon-Webb layer entirely (f = 1), which makes
    the model misspecified against pH-dependent data but removes two heads
    that are unidentifiable when the assay pH range does not bracket both pKa
    values. See results/PHASE0B_FINDINGS.md §5."""
    n = ds.n_pairs
    idx = torch.as_tensor(ds.pair_idx, dtype=torch.long)
    T = torch.as_tensor(ds.T, dtype=DT)
    pH = torch.as_tensor(ds.pH, dtype=DT)
    obs = torch.as_tensor(ds.pKi_obs, dtype=DT)
    pH_mask = None if fit_pH else torch.zeros_like(pH)

    # initialisation: match each pair's mean observed pKi at T0
    pair_sum = torch.zeros(n, dtype=DT).index_add_(0, idx, obs)
    pair_cnt = torch.zeros(n, dtype=DT).index_add_(0, idx, torch.ones_like(obs))
    pair_mean = pair_sum / pair_cnt

    dH0_init = torch.full((n,), -40.0, dtype=DT)
    dG_init = -LN10 * P.R * P.T0 * pair_mean
    dS0_init = (dH0_init - dG_init) / P.T0 * 1e3

    raw = {
        "h": (dH0_init / SCALE_H).clone().requires_grad_(True),
        "s": (dS0_init / SCALE_S).clone().requires_grad_(True),
        "c": torch.zeros(n, dtype=DT).requires_grad_(True),
        "a1": torch.full((n,), -0.85, dtype=DT).requires_grad_(True),  # ~pKa 5
        "a2": torch.full((n,), 0.85, dtype=DT).requires_grad_(True),   # ~pKa 9
    }
    params = [raw["h"], raw["s"]]
    if fit_pH:
        params += [raw["a1"], raw["a2"]]
    if fit_dCp:
        params.append(raw["c"])

    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.time()
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        h = unpack(raw, fit_dCp)
        lnK = P.ln_Ki_app(
            h["dH0"][idx], h["dS0"][idx], h["dCp"][idx],
            h["pKa1"][idx], h["pKa2"][idx], T, pH, None,
        )
        loss = ((P.pKi_from_ln_Ki(lnK) - obs) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and (step % 500 == 0 or step == steps - 1):
            print(f"    step {step:5d}  mse {loss.item():.5f}  "
                  f"rmse {loss.item() ** 0.5:.4f}")

    with torch.no_grad():
        h = unpack(raw, fit_dCp)
        lnK = P.ln_Ki_app(
            h["dH0"][idx], h["dS0"][idx], h["dCp"][idx],
            h["pKa1"][idx], h["pKa2"][idx], T, pH, None,
        )
        out = {k: v.detach().numpy() for k, v in h.items()}
        out["pKi_pred"] = P.pKi_from_ln_Ki(lnK).numpy()
        out["fit_seconds"] = time.time() - t0
        out["final_mse"] = float(loss.item())
    return out


def pearson(a, b) -> float:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    sa, sb = a[ok].std(), b[ok].std()
    if sa < 1e-12 or sb < 1e-12:
        return float("nan")  # a constant series has no correlation
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def dG_at_T0(dH0, dS0):
    """Binding free energy at the reference temperature, kJ/mol."""
    return dH0 - P.T0 * np.asarray(dS0) * 1e-3


def metrics(ds, rec: dict) -> dict:
    true_dG = dG_at_T0(ds.dH0, ds.dS0)
    rec_dG = dG_at_T0(rec["dH0"], rec["dS0"])

    # dG error expressed in log10 Ki units (1 log10 unit = 5.71 kJ/mol @ 298 K)
    dG_err_log = np.abs(rec_dG - true_dG) / P.KJ_PER_LOG10_AT_T0
    dH_rel = np.abs(rec["dH0"] - ds.dH0) / np.abs(ds.dH0)
    dS_abs = np.abs(rec["dS0"] - ds.dS0)
    # dS0 crosses zero, so scale its error by the population spread instead
    dS_scaled = dS_abs / ds.dS0.std()

    return {
        "n_pairs": int(ds.n_pairs),
        "n_records": int(ds.n_records),
        "records_per_pair": round(float(ds.records_per_pair), 2),
        "noise_sigma": float(ds.noise_sigma),
        "fit_rmse_vs_obs": float(np.sqrt(np.mean((rec["pKi_pred"] - ds.pKi_obs) ** 2))),
        "fit_rmse_vs_true": float(np.sqrt(np.mean((rec["pKi_pred"] - ds.pKi_true) ** 2))),
        "dG_median_err_log": float(np.median(dG_err_log)),
        "dG_frac_within_0p3_log": float(np.mean(dG_err_log < 0.3)),
        "dG_pearson_r": pearson(rec_dG, true_dG),
        "dH0_median_rel_err": float(np.median(dH_rel)),
        "dH0_frac_within_20pct": float(np.mean(dH_rel < 0.20)),
        "dH0_pearson_r": pearson(rec["dH0"], ds.dH0),
        "dH0_median_abs_err_kJ": float(np.median(np.abs(rec["dH0"] - ds.dH0))),
        "dS0_median_abs_err_J": float(np.median(dS_abs)),
        "dS0_median_err_over_sd": float(np.median(dS_scaled)),
        "dS0_pearson_r": pearson(rec["dS0"], ds.dS0),
        "dCp_pearson_r": pearson(rec["dCp"], ds.dCp),
        "dCp_median_abs_err": float(np.median(np.abs(rec["dCp"] - ds.dCp))),
        "pKa1_median_abs_err": float(np.median(np.abs(rec["pKa1"] - ds.pKa1))),
        "pKa2_median_abs_err": float(np.median(np.abs(rec["pKa2"] - ds.pKa2))),
        "fit_seconds": round(float(rec["fit_seconds"]), 1),
    }
