"""Which accuracy targets are reachable, on the metric that matters?

RMSE is capped by the label noise (0.277 pKd for ITC), so some targets are
arithmetically out of reach whatever the model. But a medicinal-chemistry
decision is "which of these do I make next", which is a RANKING and a
CLASSIFICATION, and those are not capped the same way: a model can order two
compounds correctly even when it misses both their absolute values.

For each enzyme with enough data, the same hierarchical estimator used
elsewhere is scored three ways, each against the ceiling the label noise
imposes on that metric:

  RMSE        ceiling = the replicate sd
  Spearman    ceiling = the rank correlation between two noisy replicates of
              the same truth, obtained by simulation
  accuracy    classifying above/below the enzyme's median potency; ceiling
              likewise simulated, since labels near the threshold flip

Penalties are fixed, never tuned per enzyme. Folds are grouped by compound.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itc_data import morgan as morgan_one  # noqa: E402

SIGMA = 0.277      # measured ITC within-cell replicate sd
LAM_G, LAM_D = 30.0, 3.0
N_FOLDS, SEED, MIN_ROWS = 5, 0, 100


def morgan(sm: list[str], bits: int = 512) -> np.ndarray:
    return np.stack([morgan_one(s, bits) for s in sm])


def hier(G_tr, S_tr, G_te, S_te, y_tr, lam_g=LAM_G, lam_d=LAM_D):
    K = G_tr / lam_g + (G_tr * S_tr) / lam_d
    Kte = G_te / lam_g + (G_te * S_te) / lam_d
    mu = y_tr.mean()
    a = np.linalg.solve(K + np.eye(len(y_tr)), y_tr - mu)
    return Kte @ a + mu


def ceilings(truth: np.ndarray, sigma: float, thr: float,
             n: int = 400, seed: int = 0) -> tuple[float, float, float]:
    """What a PERFECT model scores against noisy labels of this truth.

    The labels are truth + noise. A perfect model predicts truth exactly, so
    simulate the label draw and score truth against it.
    """
    rng = np.random.default_rng(seed)
    rh, ac = [], []
    for _ in range(n):
        lab = truth + rng.normal(0, sigma, len(truth))
        if np.ptp(lab) > 0:
            rh.append(spearmanr(truth, lab).statistic)
        ac.append(np.mean((truth > thr) == (lab > thr)))
    return sigma, float(np.nanmean(rh)), float(np.mean(ac))


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")
    d = d[(d.technique == "ITC") & d.pKd_obs.notna() & d.smiles.notna()].copy()
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])
    d.loc[d.target.str.startswith("Heat"), "target"] = "HSP90"

    X = morgan(d.smiles.tolist()).astype(np.float64)
    X = X[:, X.std(0) > 0]
    y = d.pKd_obs.to_numpy(float)
    tgt = d["target"].to_numpy()
    cmp_ = d.cmpd_id.to_numpy()
    G = X @ X.T
    S = (tgt[:, None] == tgt[None, :]).astype(float)

    print(f"label noise sigma = {SIGMA:.3f} pKd (measured from replicates)\n")
    print("            |------------ achieved ------------|"
          "----------- ceiling -----------|")
    hdr = (f"{'enzyme':9s} {'n':>4s} {'RMSE':>7s} {'rho':>7s} {'acc':>7s}  "
           f"{'RMSE':>7s} {'rho':>7s} {'acc':>7s}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    rng = np.random.default_rng(SEED)
    for t, g in sorted(d.groupby("target"), key=lambda x: -len(x[1])):
        if len(g) < MIN_ROWS:
            continue
        m_t = tgt == t
        uniq = np.unique(cmp_[m_t])
        fold = dict(zip(uniq, rng.integers(0, N_FOLDS, len(uniq))))
        thr = float(np.median(y[m_t]))

        pred = np.full(len(d), np.nan)
        for f in range(N_FOLDS):
            te = m_t & np.array([fold.get(c, -1) == f for c in cmp_])
            if te.sum() == 0:
                continue
            ok = ~np.isin(cmp_, np.unique(cmp_[te]))
            itr, ite = np.flatnonzero(ok), np.flatnonzero(te)
            pred[ite] = hier(G[np.ix_(itr, itr)], S[np.ix_(itr, itr)],
                             G[np.ix_(ite, itr)], S[np.ix_(ite, itr)], y[ok])

        ok = m_t & ~np.isnan(pred)
        p, a = pred[ok], y[ok]
        r_rmse = float(np.sqrt(np.mean((p - a) ** 2)))
        r_rho = float(spearmanr(p, a).statistic)
        r_acc = float(np.mean((p > thr) == (a > thr)))

        # ceiling: the truth is unknown, so use the labels de-noised in
        # spread only -- shrink toward the mean by the noise fraction, which
        # is the best unbiased guess at the true spread
        sd = a.std()
        k = np.sqrt(max(sd ** 2 - SIGMA ** 2, 1e-9)) / sd
        truth = a.mean() + k * (a - a.mean())
        c_rmse, c_rho, c_acc = ceilings(truth, SIGMA, thr)

        print(f"{t:9s} {int(ok.sum()):4d} {r_rmse:7.3f} {r_rho:7.3f} "
              f"{r_acc:7.1%}  {c_rmse:7.3f} {c_rho:7.3f} {c_acc:7.1%}")
        rows.append((t, r_rmse, r_rho, r_acc, c_rmse, c_rho, c_acc))

    print("-" * len(hdr))
    print(f"\n{'':9s} achieved vs ceiling, as a fraction of what is reachable:")
    for t, rr, rh, ra, cr, ch, ca in rows:
        print(f"  {t:9s} RMSE {cr / rr:5.0%} of ceiling   "
              f"rho {rh / ch:5.0%}   acc {ra / ca:5.0%}")

    print("""
Reading this: the RMSE column is where the model is weakest relative to what
is possible, and the accuracy column is where it is closest. That is the case
for targeting a ranking or a classification objective rather than RMSE -- not
because it is easier to report, but because it is the quantity a synthesis
decision actually consumes, and the one where the remaining headroom is
small enough to close.""")


if __name__ == "__main__":
    main()
