"""Loss terms for the physics-informed Ki model.

    L = L_Ki + l1*L_bounds + l2*L_multi + l3*L_prior   (stage2 §6)

L_Ki is heteroscedastic and non-negotiable: BindingDB/ChEMBL Ki
reproducibility is ~0.44 log units and independent remeasurements of the same
pair correlate at R^2 ~ 0.13, so a homoscedastic MSE forces the model to fit
noise (physics-loss-design §4).
"""

from __future__ import annotations

import math

import torch

from physics import bounds_penalty


def hetero_nll(
    pred: torch.Tensor,
    obs: torch.Tensor,
    log_var: torch.Tensor,
) -> torch.Tensor:
    """Per-sample Gaussian NLL with predicted log-variance.

        0.5 * [ (pred-obs)^2 / sigma^2 + ln sigma^2 ]
    """
    return 0.5 * ((pred - obs) ** 2 * torch.exp(-log_var) + log_var)


def _log_ndtr(x: torch.Tensor) -> torch.Tensor:
    """log of the standard normal CDF, numerically stable in the far tails."""
    if hasattr(torch.special, "log_ndtr"):
        return torch.special.log_ndtr(x)
    return torch.log(torch.clamp(
        0.5 * torch.erfc(-x / math.sqrt(2.0)), min=1e-30))


def tobit_nll(
    pred: torch.Tensor,
    obs: torch.Tensor,
    log_var: torch.Tensor,
    censor_dir: torch.Tensor,
) -> torch.Tensor:
    """Heteroscedastic Gaussian NLL with censored observations handled properly.

    12.98% of BindingDB Ki values are censored (">100", "<0.5"), so dropping
    them discards an eighth of the data and biases the label distribution
    toward tighter binders, while treating them as exact trains the model to
    reproduce an assay limit as if it were a measurement.

    `censor_dir` is in pKi space (see preprocess.py):
        0  uncensored      -> Gaussian density
       -1  upper bound     -> P(true <= obs) = Phi(z)
       +1  lower bound     -> P(true >= obs) = Phi(-z)
    with z = (obs - pred) / sigma.

    The uncensored branch keeps the full 0.5*log(2*pi) constant, which
    `hetero_nll` drops. That constant is irrelevant when every term is a
    density, but here censored terms are genuine log-probabilities, so omitting
    it would silently change the relative weight of censored and uncensored
    observations.
    """
    log_sigma = 0.5 * log_var
    z = (obs - pred) * torch.exp(-log_sigma)

    gaussian = 0.5 * z**2 + log_sigma + 0.5 * math.log(2.0 * math.pi)
    upper = -_log_ndtr(z)   # true value lies below the reported bound
    lower = -_log_ndtr(-z)  # true value lies above it

    return torch.where(
        censor_dir == 0, gaussian,
        torch.where(censor_dir < 0, upper, lower),
    )


def huber_nll(
    pred: torch.Tensor,
    obs: torch.Tensor,
    log_var: torch.Tensor,
    delta: float = 1.0,
) -> torch.Tensor:
    """Huberised variant, for when outliers dominate early training."""
    resid = (pred - obs) * torch.exp(-0.5 * log_var)
    huber = torch.where(
        resid.abs() <= delta,
        0.5 * resid**2,
        delta * (resid.abs() - 0.5 * delta),
    )
    return huber + 0.5 * log_var


def multi_condition_loss(
    pred: torch.Tensor,
    obs: torch.Tensor,
    multi_mask: torch.Tensor,
) -> torch.Tensor:
    """L_multi - one parameter set must reproduce every condition of a pair.

    `multi_mask` is 1.0 for rows belonging to a (sequence, SMILES) pair that
    has >= 2 distinct T or pH values, else 0.0.

    This is the only term that makes dH0 and dS0 separately identifiable
    (physics-loss-design §4, §5). It is free supervision already present in
    BindingDB and entirely absent from CatPred-DB.
    """
    n = multi_mask.sum()
    if n == 0:
        return pred.new_zeros(())
    return (((pred - obs) ** 2) * multi_mask).sum() / n


def dCp_prior(dCp: torch.Tensor, dCp_est: float = -2.0, scale: float = 2.0):
    """Weak Gaussian prior on dCp, centred on the literature scale (kJ/mol/K).

    Prevents the degenerate drift described in physics-loss-design §5 in
    regions with no multi-temperature coverage.
    """
    return ((dCp - dCp_est) / scale) ** 2


def total_loss(
    pKi_pred: torch.Tensor,
    pKi_obs: torch.Tensor,
    heads: dict,
    T: torch.Tensor,
    multi_mask: torch.Tensor | None = None,
    lam_bounds: float = 0.3,
    lam_multi: float = 0.5,
    lam_prior: float = 0.1,
    physics_scale: float = 1.0,
    heteroscedastic: bool = True,
) -> tuple[torch.Tensor, dict]:
    """Assemble the loss. `physics_scale` implements the two-stage ramp:
    0.0 during stage A (data only), ramped to 1.0 across stage B.
    """
    if heteroscedastic:
        l_data = hetero_nll(pKi_pred, pKi_obs, heads["log_var"]).mean()
    else:
        l_data = ((pKi_pred - pKi_obs) ** 2).mean()

    l_bounds = bounds_penalty(
        heads["dH0"], heads["dS0"], heads["dCp"],
        heads["pKa1"], heads["pKa2"], T, pKi_pred,
    ).mean()

    if multi_mask is None:
        l_multi = pKi_pred.new_zeros(())
    else:
        l_multi = multi_condition_loss(pKi_pred, pKi_obs, multi_mask)

    l_prior = dCp_prior(heads["dCp"]).mean()

    loss = l_data + physics_scale * (
        lam_bounds * l_bounds + lam_multi * l_multi + lam_prior * l_prior
    )
    parts = {
        "data": l_data.detach(),
        "bounds": l_bounds.detach(),
        "multi": l_multi.detach(),
        "prior": l_prior.detach(),
        "total": loss.detach(),
    }
    return loss, parts
