"""Is the LIGAND representation the bottleneck, or the head on top of it?

CatPred encodes ligands with a D-MPNN graph network and reports Ki R2 = 0.525
from substrate features alone. Ours are 446 Morgan bits under a linear kernel.
Before investing in a graph network, find out which half is limiting.

Swapping the linear kernel for Tanimoto on the same bits changes only the
similarity measure, not the information available:

    K_lin(a,b) = a.b                     (what we use now)
    K_tan(a,b) = a.b / (|a| + |b| - a.b) (the standard fingerprint measure)

If Tanimoto wins clearly, the bits carry more than a linear head extracts, and
a graph network -- which learns its own nonlinear aggregation -- should help a
lot. If the two tie, the bits themselves are the ceiling and a graph network
is the right investment for a different reason: it replaces them.

An RBF kernel on the bits is included as a second nonlinear probe, so a null
result is not just one unlucky choice of kernel.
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

LAM_G, LAM_D = 30.0, 3.0
N_FOLDS, SEED, MIN_ROWS = 5, 0, 100
SIGMA = 0.277


def morgan(sm, bits=512):
    return np.stack([morgan_one(s, bits) for s in sm])


def kernels(X: np.ndarray) -> dict[str, np.ndarray]:
    G = X @ X.T
    d = np.diag(G).copy()
    # Tanimoto: shared bits over union of set bits. The denominator cannot be
    # zero here because all-zero fingerprints were dropped upstream.
    den = d[:, None] + d[None, :] - G
    tan = np.divide(G, den, out=np.zeros_like(G), where=den > 0)
    # RBF on Hamming distance, which for binary vectors is d_i + d_j - 2*G
    ham = d[:, None] + d[None, :] - 2.0 * G
    rbf = np.exp(-ham / np.median(ham[ham > 0]))
    # scale each to a comparable magnitude so one shared lambda grid is fair
    return {"linear": G / np.mean(np.diag(G)),
            "tanimoto": tan,
            "rbf": rbf}


def hier(Ktr, Str, Kte, Ste, y, lam_g=LAM_G, lam_d=LAM_D):
    A = Ktr / lam_g + (Ktr * Str) / lam_d
    B = Kte / lam_g + (Kte * Ste) / lam_d
    mu = y.mean()
    a = np.linalg.solve(A + np.eye(len(y)), y - mu)
    return B @ a + mu


def main() -> None:
    d = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")
    d = d[(d.technique == "ITC") & d.pKd_obs.notna() & d.smiles.notna()].copy()
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])
    d.loc[d.target.str.startswith("Heat"), "target"] = "HSP90"

    X = morgan(d.smiles.tolist()).astype(np.float64)
    keep = X.sum(1) > 0
    d, X = d[keep].reset_index(drop=True), X[keep]
    X = X[:, X.std(0) > 0]
    y = d.pKd_obs.to_numpy(float)
    tgt = d["target"].to_numpy()
    cmp_ = d.cmpd_id.to_numpy()
    S = (tgt[:, None] == tgt[None, :]).astype(float)
    Ks = kernels(X)

    print(f"{len(d)} ITC rows, {X.shape[1]} bits, "
          f"label noise {SIGMA:.3f} pKd\n")
    names = list(Ks)
    hdr = (f"{'enzyme':9s} {'n':>4s} " +
           " ".join(f"{n:>17s}" for n in names))
    print(hdr)
    print(f"{'':14s} " + " ".join(f"{'RMSE / rho':>17s}" for _ in names))
    print("-" * len(hdr))

    rng = np.random.default_rng(SEED)
    totals = {n: [] for n in names}
    for t, g in sorted(d.groupby("target"), key=lambda x: -len(x[1])):
        if len(g) < MIN_ROWS:
            continue
        m_t = tgt == t
        uniq = np.unique(cmp_[m_t])
        fold = dict(zip(uniq, rng.integers(0, N_FOLDS, len(uniq))))

        cells = []
        for n in names:
            K = Ks[n]
            pred = np.full(len(d), np.nan)
            for f in range(N_FOLDS):
                te = m_t & np.array([fold.get(c, -1) == f for c in cmp_])
                if te.sum() == 0:
                    continue
                ok = ~np.isin(cmp_, np.unique(cmp_[te]))
                itr, ite = np.flatnonzero(ok), np.flatnonzero(te)
                pred[ite] = hier(K[np.ix_(itr, itr)], S[np.ix_(itr, itr)],
                                 K[np.ix_(ite, itr)], S[np.ix_(ite, itr)],
                                 y[ok])
            ok2 = m_t & ~np.isnan(pred)
            r = float(np.sqrt(np.mean((pred[ok2] - y[ok2]) ** 2)))
            rho = float(spearmanr(pred[ok2], y[ok2]).statistic)
            cells.append(f"{r:.3f} / {rho:+.3f}")
            totals[n].append((r, rho))
        print(f"{t:9s} {int(m_t.sum()):4d} " +
              " ".join(f"{c:>17s}" for c in cells))

    print("-" * len(hdr))
    print(f"\n{'mean over enzymes':20s}")
    for n in names:
        r = np.mean([x[0] for x in totals[n]])
        rho = np.mean([x[1] for x in totals[n]])
        print(f"  {n:10s} RMSE {r:.3f}   rho {rho:+.3f}")

    base = np.mean([x[0] for x in totals["linear"]])
    best = min(names, key=lambda n: np.mean([x[0] for x in totals[n]]))
    gain = base - np.mean([x[0] for x in totals[best]])
    print(f"\nbest kernel: {best}, worth {gain:+.3f} pKd over linear")
    print(f"gap still open to the {SIGMA:.3f} noise floor: "
          f"{np.mean([x[0] for x in totals[best]]) - SIGMA:.3f} pKd")
    print("""
Interpretation. A large kernel gain means the Morgan bits already hold
information a linear head cannot reach, and a learned graph encoder should
capture more of it. A small gain means the bits are the binding constraint,
and the case for a graph network is that it replaces the representation
rather than that it adds capacity.""")


if __name__ == "__main__":
    main()
