"""Calibration metrics for the uncertainty pivot.

Accuracy alone cannot evaluate this project any more. The point of a predicted
sigma is that it tells you which predictions to trust, so the evaluation has to
ask whether the stated uncertainty is honest — a model with excellent RMSE and
badly calibrated sigma is useless for the triage task, and a model can get
perfect calibration by predicting a huge constant sigma, which is useless for
the opposite reason. Report calibration and sharpness together; neither alone
means anything.

Metrics:
  nll                 mean negative log-likelihood (censoring-aware)
  coverage(level)     fraction of observations inside the central interval
  ece                 mean |empirical - nominal| coverage over a grid
  sharpness           mean predicted sigma (lower is better AT equal coverage)
  spearman_sigma_err  does predicted sigma rank |error| correctly? the single
                      most relevant number for triage
  rmse_by_confidence  RMSE within predicted-sigma quantile bins; this is the
                      CatPred comparison, which reported R^2 rising from 0.639
                      to 0.78 on its lowest-uncertainty quartile
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _as_arrays(pred, obs, sigma):
    pred = np.asarray(pred, float).ravel()
    obs = np.asarray(obs, float).ravel()
    sigma = np.asarray(sigma, float).ravel()
    ok = np.isfinite(pred) & np.isfinite(obs) & np.isfinite(sigma) & (sigma > 0)
    return pred[ok], obs[ok], sigma[ok]


def gaussian_nll(pred, obs, sigma) -> float:
    pred, obs, sigma = _as_arrays(pred, obs, sigma)
    z = (obs - pred) / sigma
    return float(np.mean(0.5 * z**2 + np.log(sigma) + 0.5 * math.log(2 * math.pi)))


def coverage(pred, obs, sigma, level: float = 0.90) -> float:
    """Empirical coverage of the central `level` interval."""
    pred, obs, sigma = _as_arrays(pred, obs, sigma)
    if not len(pred):
        return float("nan")
    z = stats.norm.ppf(0.5 + level / 2.0)
    return float(np.mean(np.abs(obs - pred) <= z * sigma))


def calibration_curve(pred, obs, sigma, levels=None):
    levels = levels if levels is not None else np.arange(0.05, 1.0, 0.05)
    return [(float(l), coverage(pred, obs, sigma, l)) for l in levels]


def ece(pred, obs, sigma, levels=None) -> float:
    """Expected calibration error: mean |empirical - nominal| coverage."""
    curve = calibration_curve(pred, obs, sigma, levels)
    if not curve:
        return float("nan")
    return float(np.mean([abs(emp - nom) for nom, emp in curve]))


def sharpness(sigma) -> float:
    sigma = np.asarray(sigma, float).ravel()
    sigma = sigma[np.isfinite(sigma) & (sigma > 0)]
    return float(sigma.mean()) if len(sigma) else float("nan")


def spearman_sigma_error(pred, obs, sigma) -> float:
    """Rank correlation between predicted sigma and realised |error|.

    This is the metric that matters for triage: if it is near zero the sigma
    head is decorative, however well calibrated it is on average.
    """
    pred, obs, sigma = _as_arrays(pred, obs, sigma)
    if len(pred) < 3:
        return float("nan")
    # a constant sigma has no ranking to give; scipy warns and returns nan
    if sigma.std() < 1e-12:
        return float("nan")
    return float(stats.spearmanr(sigma, np.abs(obs - pred)).statistic)


def rmse_by_confidence(pred, obs, sigma, n_bins: int = 4):
    """RMSE and R^2 within predicted-sigma quantile bins, most confident first.

    A working sigma head should show RMSE rising monotonically across bins.
    """
    pred, obs, sigma = _as_arrays(pred, obs, sigma)
    if len(pred) < n_bins * 5:
        return []
    edges = np.quantile(sigma, np.linspace(0, 1, n_bins + 1))
    edges[-1] = np.inf
    out = []
    var_all = obs.var()
    for i in range(n_bins):
        m = (sigma >= edges[i]) & (sigma < edges[i + 1])
        if m.sum() < 3:
            continue
        err = obs[m] - pred[m]
        out.append({
            "bin": i,
            "n": int(m.sum()),
            "sigma_mean": float(sigma[m].mean()),
            "rmse": float(np.sqrt(np.mean(err**2))),
            "mae": float(np.mean(np.abs(err))),
            "r2": float(1 - np.mean(err**2) / obs[m].var())
            if obs[m].var() > 0 else float("nan"),
            "r2_vs_global_var": float(1 - np.mean(err**2) / var_all)
            if var_all > 0 else float("nan"),
        })
    return out


def report(pred, obs, sigma, n_bins: int = 4) -> dict:
    """Everything at once. Read `coverage_90` and `sharpness` as a pair."""
    p, o, s = _as_arrays(pred, obs, sigma)
    err = o - p
    bins = rmse_by_confidence(p, o, s, n_bins)
    monotone = all(bins[i]["rmse"] <= bins[i + 1]["rmse"]
                   for i in range(len(bins) - 1)) if len(bins) > 1 else None
    return {
        "n": int(len(p)),
        "rmse": float(np.sqrt(np.mean(err**2))) if len(p) else float("nan"),
        "mae": float(np.mean(np.abs(err))) if len(p) else float("nan"),
        "r2": float(1 - np.mean(err**2) / o.var()) if len(p) and o.var() > 0
        else float("nan"),
        "frac_within_1_log": float(np.mean(np.abs(err) <= 1.0)) if len(p)
        else float("nan"),
        "nll": gaussian_nll(p, o, s),
        "coverage_50": coverage(p, o, s, 0.50),
        "coverage_90": coverage(p, o, s, 0.90),
        "coverage_95": coverage(p, o, s, 0.95),
        "ece": ece(p, o, s),
        "sharpness": sharpness(s),
        "spearman_sigma_error": spearman_sigma_error(p, o, s),
        "rmse_by_confidence": bins,
        "rmse_monotone_in_sigma": monotone,
    }


def format_report(r: dict) -> str:
    lines = [
        f"  n                     {r['n']:>10,}",
        f"  RMSE (pKi)            {r['rmse']:>10.4f}",
        f"  MAE                   {r['mae']:>10.4f}",
        f"  R^2                   {r['r2']:>10.4f}",
        f"  within 1 log unit     {r['frac_within_1_log']:>10.1%}",
        f"  NLL                   {r['nll']:>10.4f}",
        f"  coverage @50%         {r['coverage_50']:>10.1%}   (target 50.0%)",
        f"  coverage @90%         {r['coverage_90']:>10.1%}   (target 90.0%)",
        f"  coverage @95%         {r['coverage_95']:>10.1%}   (target 95.0%)",
        f"  ECE                   {r['ece']:>10.4f}",
        f"  sharpness (mean sd)   {r['sharpness']:>10.4f}",
        f"  spearman(sd, |err|)   {r['spearman_sigma_error']:>10.4f}",
    ]
    if r["rmse_by_confidence"]:
        lines.append("  RMSE by predicted-sigma quartile (most confident first):")
        for b in r["rmse_by_confidence"]:
            lines.append(f"    q{b['bin'] + 1}  n={b['n']:>7,}  "
                         f"sd={b['sigma_mean']:.3f}  rmse={b['rmse']:.4f}  "
                         f"r2={b['r2']:.4f}")
        lines.append(f"  RMSE monotone in sigma: {r['rmse_monotone_in_sigma']}")
    return "\n".join(lines)
