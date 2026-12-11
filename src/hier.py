"""Hierarchical partial pooling (framework component 3) and the few-shot
penalty schedule (component 4), written once so the experiments cannot drift.

Why this module exists
----------------------
The previous version of this code lived twice, in `experiments/ca9_curve.py`
and `experiments/local_vs_global.py`, and the two copies disagreed with their
own docstrings. `local_vs_global`'s module header described "a per-target
intercept"; neither copy had one. Both implemented a random *slope* only:

    K = G/lam_g + (G*S)/lam_d

In primal terms that is `y = mu + x . (beta + delta_t)` -- a per-enzyme
deviation on the slopes, with one global intercept. Since the feature matrix
is Morgan bits with every constant column dropped, there is no constant
feature for `delta_t` to act on, so the model could not express a per-enzyme
offset at all. That is the one component of an enzyme effect a handful of rows
can actually estimate, and it was the piece missing.

The model
---------
For a row with features x belonging to enzyme t:

    y = mu + b_t + x . (beta + delta_t)
        ^^   ^^^        ^^^^   ^^^^^^^
        |    |          |      per-enzyme slope deviation, penalty lam_d
        |    |          global slope, penalty lam_g
        |    per-enzyme intercept, penalty lam_b
        global intercept, unpenalised

`b_t` and `delta_t` are random effects: penalised toward zero, so an enzyme
with few rows keeps the pooled prediction and one with many rows is allowed to
depart from it. That is what "partial pooling" means here.

Why the intercept carries the low-data regime
---------------------------------------------
With the slope deviation switched off, the ridge posterior mean of the
intercept is exactly the textbook shrinkage estimator

    b_t = sum_i r_i / (n_t + lam_b)

summed over enzyme t's own rows, with r the residual from the pooled part.
At n_t = 0 it is 0 -- the pooled prediction, which is the correct behaviour
for an enzyme you have never measured. As n_t grows it approaches the local
mean residual. The N-dependence is automatic: it falls out of the solve and is
not a schedule anybody has to tune. A random slope has no such property, which
is why the old curve could be *worse* than predicting the donor enzymes' mean
at N = 0.

The dual form
-------------
Every term is a kernel, so all three penalties are one n x n solve:

    K = G/lam_g + (G*S)/lam_d + S/lam_b

with G the linear gram matrix of the features and S[i,j] = 1 when rows i and j
share an enzyme. S is itself the linear kernel of the one-hot enzyme
indicator, which is what makes a random intercept a kernel term and keeps the
cost independent of how many enzymes there are.

Limits, all inside the grids below, so a win here is a win over the baselines
rather than a compromise between them:

    lam_d, lam_b -> inf    pooled: one global fit, no enzyme term at all
    lam_d -> inf           random intercept only
    lam_b -> inf           random slope only (the old, broken estimator)
    lam_d, lam_b -> 0      a separate unpenalised fit per enzyme

Component 4: choosing the penalties without the target
------------------------------------------------------
Shrinkage needs a penalty, and tuning it on the target's own rows is the
fine-tuning this project is trying to avoid. `select_schedule` instead
simulates the few-shot problem on *donor* enzymes -- the ones that do have
data -- holding each out in turn, giving it exactly N rows, and scoring. The
penalties that win there are applied frozen to the real target. The target's
rows never enter selection, and the result is a schedule lam(N) rather than
one fixed triple, because the right amount of shrinkage at N=2 is not the
right amount at N=21.
"""
from __future__ import annotations

import numpy as np

# Grids. Each one spans the corner that switches its term off, so `pooled`,
# `intercept only` and `slope only` are all reachable and a search cannot
# win merely by having more knobs than the baselines.
#
# OFF has to be large enough that the term is genuinely gone, not merely
# small: the gram entries here are O(10), so at 1e4 a nominally disabled
# slope term still contributed about 0.01 in prediction units -- enough that
# `pooled` was not exactly reachable and the claim "the baselines are inside
# the grid" was not quite true. 1e9 makes the contribution ~1e-8.
OFF = 1e9                      # "this term is switched off"
# lam_d = 0.3 and lam_b = 0.3 are here so the `local` corner is genuinely
# reachable. Without a small value the claim that this estimator contains
# `local` is false, and a target where pooling hurts -- HSP 90, the only
# non-carbonic-anhydrase family in the table -- has no setting to retreat to.
LAM_G = (10.0, 30.0, 100.0)
LAM_D = (0.3, 3.0, 30.0, OFF)       # OFF: no slope deviation
LAM_B = (0.3, 1.0, 3.0, 10.0, OFF)  # OFF: no intercept deviation


def kernel(G: np.ndarray, S: np.ndarray,
           lam_g: float, lam_d: float, lam_b: float) -> np.ndarray:
    """The three-term hierarchical kernel. See the module docstring."""
    return G / lam_g + (G * S) / lam_d + S / lam_b


def fit_predict(G_tr: np.ndarray, S_tr: np.ndarray,
                G_te: np.ndarray, S_te: np.ndarray,
                y_tr: np.ndarray, lam_g: float, lam_d: float, lam_b: float,
                w_tr: np.ndarray | None = None) -> np.ndarray:
    """Weighted hierarchical kernel ridge; returns predictions for the test block.

    Weighting a row by w is the same as scaling that row of X and y by
    sqrt(w), so in kernel form the training block picks up sqrt(w) on both
    sides and the test block on one side only. The unpenalised global
    intercept is handled by centring y on its weighted mean and adding it
    back, which is equivalent to an unpenalised constant column.
    """
    n = len(y_tr)
    w = np.ones(n) if w_tr is None else np.asarray(w_tr, np.float64)
    r = np.sqrt(w)
    K = kernel(G_tr, S_tr, lam_g, lam_d, lam_b) * r[:, None] * r[None, :]
    Kte = kernel(G_te, S_te, lam_g, lam_d, lam_b) * r[None, :]
    mu = float(np.average(y_tr, weights=w))
    alpha = np.linalg.solve(K + np.eye(n), (y_tr - mu) * r)
    return Kte @ alpha + mu


def fit_predict_local(G_tr: np.ndarray, G_te: np.ndarray,
                      y_tr: np.ndarray, lam: float) -> np.ndarray:
    """Plain kernel ridge on one enzyme's own rows -- the `local` baseline.

    Given its own penalty, selected the same way as the hierarchical one. The
    old code reused lam_d here, a value chosen as the modal slope penalty
    across data-rich enzymes, which at N=2 is far too weak: that, and not any
    property of few-shot learning, is why the old curve showed two rows being
    worse than none.
    """
    n = len(y_tr)
    mu = float(y_tr.mean())
    alpha = np.linalg.solve(G_tr / lam + np.eye(n), y_tr - mu)
    return G_te / lam @ alpha + mu


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


# --------------------------------------------------------------------------
# component 4: the few-shot penalty schedule, selected on donor enzymes
# --------------------------------------------------------------------------

def select_schedule(G: np.ndarray, S: np.ndarray, y: np.ndarray,
                    tgt: np.ndarray, cmpd: np.ndarray,
                    donors: list, n_grid: tuple, *,
                    exclude: list | None = None,
                    repeats: int = 3, test_frac: float = 0.40,
                    seed: int = 0, cold: bool = True,
                    verbose: bool = True) -> dict:
    """Pick penalties per N by simulating few-shot adaptation on donor enzymes.

    Each donor is held out in turn and treated as if it were the new target:
    its compounds are split into a test set and an adaptation pool, the model
    is given N rows from the pool, and it is scored on the held-out rows. The
    configuration with the lowest mean error across donors and repeats wins,
    separately for each N.

    `exclude` names enzymes to drop from the simulation entirely -- pass the
    real target, so that no row of it influences the chosen penalties even
    indirectly through another enzyme's fit. That is what makes the resulting
    numbers a genuine prediction for an unmeasured enzyme rather than a tuned
    one.

    `cold` removes the donor's test compounds from every other enzyme too,
    matching the harder of the two evaluation regimes; the schedule is then
    conservative for the warm one.

    Returns {"hier": {N: (lam_g, lam_d, lam_b)}, "local": {N: lam},
             "pooled": lam_g, "donor_rmse": {kind: {N: rmse}}}.
    """
    drop = set(exclude or ())
    live = ~np.isin(tgt, list(drop)) if drop else np.ones(len(y), bool)
    rng = np.random.default_rng(seed)

    # accumulators: kind -> config -> N -> list of rmse
    acc: dict = {"hier": {}, "local": {}, "pooled": {}}
    hier_cfgs = [(g, d, b) for g in LAM_G for d in LAM_D for b in LAM_B]

    for donor in donors:
        if donor in drop:
            continue
        d_rows = np.flatnonzero(live & (tgt == donor))
        o_rows = np.flatnonzero(live & (tgt != donor))
        d_cmpds = np.unique(cmpd[d_rows])
        if len(d_rows) < 8 or len(d_cmpds) < 4:
            continue
        for _ in range(repeats):
            perm = rng.permutation(d_cmpds)
            n_te = max(1, int(round(len(d_cmpds) * test_frac)))
            te_c = set(perm[:n_te])
            te = np.array([i for i in d_rows if cmpd[i] in te_c])
            pool = np.array([i for i in d_rows if cmpd[i] not in te_c])
            if len(te) == 0 or len(pool) == 0:
                continue
            order = rng.permutation(pool)
            others = (o_rows[~np.isin(cmpd[o_rows], list(te_c))]
                      if cold else o_rows)
            if len(others) < 10:
                continue

            # pooled: N-independent, one fit per lam_g
            for lam_g in LAM_G:
                p = fit_predict(G[np.ix_(others, others)],
                                S[np.ix_(others, others)],
                                G[np.ix_(te, others)], S[np.ix_(te, others)],
                                y[others], lam_g, OFF, OFF)
                acc["pooled"].setdefault(lam_g, []).append(rmse(p, y[te]))

            for n in n_grid:
                adapt = order[:min(n, len(order))]
                tr = np.concatenate([others, adapt]).astype(int)
                # Slice the kernel blocks once per (donor, repeat, N): they do
                # not depend on the penalties, and re-slicing them inside the
                # 36-way sweep costs more than every solve put together.
                Gtr, Str = G[np.ix_(tr, tr)], S[np.ix_(tr, tr)]
                Gte, Ste = G[np.ix_(te, tr)], S[np.ix_(te, tr)]
                ytr = y[tr]
                for cfg in hier_cfgs:
                    p = fit_predict(Gtr, Str, Gte, Ste, ytr, *cfg)
                    acc["hier"].setdefault(cfg, {}).setdefault(
                        n, []).append(rmse(p, y[te]))
                if len(adapt) >= 2:
                    Gl = G[np.ix_(adapt, adapt)]
                    Glt = G[np.ix_(te, adapt)]
                    for lam in LAM_G + LAM_D[:2] + (300.0, 1000.0):
                        p = fit_predict_local(Gl, Glt, y[adapt], lam)
                        acc["local"].setdefault(lam, {}).setdefault(
                            n, []).append(rmse(p, y[te]))

    def argmin_per_n(store: dict, keep=None) -> dict:
        out = {}
        for n in n_grid:
            best, best_cfg = np.inf, None
            for cfg, by_n in store.items():
                if keep is not None and not keep(cfg):
                    continue
                v = by_n.get(n)
                if v:
                    m = float(np.mean(v))
                    if m < best:
                        best, best_cfg = m, cfg
            out[n] = (best_cfg, best)
        return out

    h = argmin_per_n(acc["hier"])
    # The intercept-only variant, selected on the same donor runs with the
    # slope deviation switched off. Reported alongside the full estimator
    # because the split between the two says where the enzyme effect lives,
    # and in the low-data regime the answer should be "almost all intercept".
    hb = argmin_per_n(acc["hier"], keep=lambda c: c[1] >= OFF)
    l = argmin_per_n(acc["local"])
    pooled_best = min(acc["pooled"], key=lambda k: np.mean(acc["pooled"][k])) \
        if acc["pooled"] else LAM_G[1]

    sched = {
        "hier": {n: h[n][0] for n in n_grid if h[n][0] is not None},
        "hier_b": {n: hb[n][0] for n in n_grid if hb[n][0] is not None},
        "local": {n: l[n][0] for n in n_grid if l[n][0] is not None},
        "pooled": pooled_best,
        "donor_rmse": {"hier": {n: h[n][1] for n in n_grid},
                       "hier_b": {n: hb[n][1] for n in n_grid},
                       "local": {n: l[n][1] for n in n_grid},
                       "pooled": float(np.mean(acc["pooled"][pooled_best]))},
    }
    if verbose:
        print("component 4: penalties selected on donor enzymes only "
              f"({len([d for d in donors if d not in drop])} donors, "
              f"{repeats} repeats, target excluded)")
        print(f"  pooled: lam_g={pooled_best:g}  "
              f"donor rmse {sched['donor_rmse']['pooled']:.3f}")
        print(f"  {'N':>4s} {'lam_g':>7s} {'lam_d':>7s} {'lam_b':>7s} "
              f"{'donor':>7s} {'local lam':>10s}")
        for n in n_grid:
            cfg = sched["hier"].get(n)
            lam = sched["local"].get(n)
            if cfg is None:
                continue
            print(f"  {n:4d} {cfg[0]:7g} {cfg[1]:7g} {cfg[2]:7g} "
                  f"{h[n][1]:7.3f} {('-' if lam is None else f'{lam:g}'):>10s}")
        print()
    return sched
