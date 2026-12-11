"""How accurate can we get on CA IX, the data-poorest measurable isozyme?

The headline experiment for framework components 3 (hierarchical partial
pooling) and 4 (few-shot adaptation without fine-tuning). CA IX is the
oncology target: 29 ITC rows with an affinity label over 25 compounds, one pH,
two temperatures, plus 768 affinity-only TSA rows.

For each of R repeats: split CA IX's compounds into a test set and an
adaptation pool, give each estimator N rows from the pool, and score every
estimator on the same held-out rows.

  mean      predict the adaptation rows' mean (the donor enzymes' mean at
            N=0). CA IX's own pKd sd is 0.60, so this is a strong baseline
            and the thing to beat before anything else.
  local     ridge on the N CA IX rows only
  pooled    ridge on the other enzymes' rows, no CA IX term; cannot use the
            N rows, so it is flat in N by construction
  hier_b    partial pooling, random INTERCEPT only
  hier      partial pooling, random intercept + random slope
  hier+tsa  the same, plus CA IX's own TSA rows, offset-corrected and
            inverse-variance weighted

Two regimes:

  cold   the test compounds are removed from EVERY enzyme's rows. Tests
         generalisation to a compound never measured anywhere.
  warm   the test compounds may appear in OTHER enzymes' rows, but never in
         CA IX's own -- neither its ITC rows nor its TSA rows. This is the
         real medicinal-chemistry situation: the series has been screened
         against CA II and you want CA IX numbers for it.

What changed, and why the old numbers are not comparable
--------------------------------------------------------
1. The estimator had no random intercept. It was a random *slope* on Morgan
   bits with every constant column dropped, so it could not express a
   per-enzyme offset -- the one part of an enzyme effect that a few rows can
   estimate. See `src/hier.py`. This is why the old curve had `hier` at N=0
   (0.627) losing to the donor enzymes' mean (0.602), which a correctly
   specified random intercept cannot do.

2. The warm regime leaked. `ok_tsa` was set to CA IX's TSA rows unfiltered,
   so warm `hier+tsa` trained on thermal-shift measurements of the very
   (CA IX, compound) pairs it was scored on, contradicting this docstring's
   own definition of warm. Its old best figure of 0.528 pKd was assay-to-assay
   transfer on an already-measured pair, not few-shot prediction.

3. Penalties were a single fixed triple for the whole curve, taken as the
   modal choice across data-rich enzymes. At N=2 that is drastically
   under-regularised, which is the whole reason the old curve showed two rows
   being worse than none. Penalties are now selected per N by simulating the
   few-shot problem on donor enzymes, with CA IX excluded from selection
   entirely (`hier.select_schedule`). That is component 4: the shrinkage
   schedule is learned from enzymes that have data and applied frozen to one
   that does not.

Nothing here fine-tunes anything. Every estimator is a closed-form solve, and
no penalty is chosen using a CA IX row.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import hier  # noqa: E402
from itc_data import morgan as morgan_one  # noqa: E402

TARGET = "CA IX"
SEED = 0
R = 30                  # repeats; 25 compounds make any single split noisy
TEST_FRAC = 0.40
# CA IX has 768 TSA rows. A fresh random subsample per repeat characterises
# the target well enough and keeps the dual solve near 1,400 x 1,400 instead
# of 2,000 x 2,000, which is the difference between minutes and an hour.
N_TSA = 200
N_GRID = (0, 2, 5, 10, 16, 21)
DONOR_MIN_ROWS = 40     # an enzyme needs this many to stand in as a target
SIGMA_REPLICATE = 0.277
AUX_OFFSET = 0.301      # measured TSA - ITC, 608 paired cells
AUX_W = (0.277 / 0.569) ** 2   # inverse-variance weight for TSA rows
KINDS = ("mean", "local", "pooled", "hier_b", "hier", "hier+tsa")


def morgan(smiles: list[str], bits: int = 512) -> np.ndarray:
    return np.stack([morgan_one(s, bits) for s in smiles])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/plbd_merged.parquet")
    ap.add_argument("--target", default=TARGET)
    ap.add_argument("--repeats", type=int, default=R)
    ap.add_argument("--donor-repeats", type=int, default=3,
                    help="repeats inside the penalty-selection simulation")
    ap.add_argument("--out", default="results/ca9_curve.json")
    args = ap.parse_args()
    target = args.target

    d = pd.read_parquet(ROOT / args.data)
    d = d[d.pKd_obs.notna() & d.smiles.notna()].copy()
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])

    # Keep only the rows any estimator can use: every ITC row, plus the
    # target's own auxiliary rows. Other enzymes' TSA rows are never touched
    # by this experiment, and carrying them makes the gram matrix 10,164 x
    # 10,164 (825 MB) instead of about 1,964 x 1,964 (31 MB), which is the
    # difference between minutes and most of an hour.
    keep_rows = ((d.technique == "ITC")
                 | (d["target"].to_numpy() == target)).to_numpy()
    d = d[keep_rows].copy()

    X = morgan(d.smiles.tolist()).astype(np.float64)
    # Dropping constant bits uses the inputs of every row, test rows included.
    # It is label-free and standard, but it is transductive, so it is recorded
    # rather than left implicit.
    X = X[:, X.std(0) > 0]
    y = d.pKd_obs.to_numpy(np.float64)
    tgt = d["target"].to_numpy()
    cmp_ = d.cmpd_id.to_numpy()
    itc = (d.technique == "ITC").to_numpy()

    is_t = tgt == target
    t_itc = np.flatnonzero(is_t & itc)
    t_tsa = np.flatnonzero(is_t & ~itc)
    other = np.flatnonzero(~is_t & itc)
    cmpds = np.unique(cmp_[t_itc])

    print(f"{target}: {len(t_itc)} ITC rows over {len(cmpds)} compounds, "
          f"{len(t_tsa)} TSA rows")
    print(f"other enzymes: {len(other)} ITC rows")
    print(f"{target} pKd sd = {y[t_itc].std():.3f}  "
          f"(the mean-baseline bar); replicate floor {SIGMA_REPLICATE:.3f}\n")

    G = X @ X.T
    S = (tgt[:, None] == tgt[None, :]).astype(np.float64)

    # ---- component 4: the penalty schedule, selected without the target ----
    itc_tgt = tgt[itc]
    counts = pd.Series(itc_tgt).value_counts()
    donors = [t for t, c in counts.items()
              if c >= DONOR_MIN_ROWS and t != target]
    sched = hier.select_schedule(
        G, S, y, tgt, cmp_, donors, N_GRID,
        exclude=[target], repeats=args.donor_repeats, seed=SEED,
        cold=True, verbose=True)
    lam_pooled = sched["pooled"]

    acc = {reg: {k: {n: [] for n in N_GRID} for k in KINDS}
           for reg in ("cold", "warm")}

    rng = np.random.default_rng(SEED)
    for rep in range(args.repeats):
        perm = rng.permutation(cmpds)
        n_te = max(1, int(round(len(cmpds) * TEST_FRAC)))
        te_c, pool_c = set(perm[:n_te]), perm[n_te:]

        te = np.array([i for i in t_itc if cmp_[i] in te_c])
        pool = np.array([i for i in t_itc if cmp_[i] not in te_c])
        if len(te) == 0 or len(pool) == 0:
            continue
        order = rng.permutation(pool)

        for reg in ("cold", "warm"):
            # The target's OWN rows never contain a test compound, in either
            # regime -- that is what makes this a prediction. Only the other
            # enzymes' rows differ: cold hides the test compounds from them
            # too, warm lets them be seen elsewhere.
            ok_tsa = t_tsa[~np.isin(cmp_[t_tsa], list(te_c))]
            ok_other = (other[~np.isin(cmp_[other], list(te_c))]
                        if reg == "cold" else other)
            if len(ok_tsa) > N_TSA:
                ok_tsa = rng.choice(ok_tsa, N_TSA, replace=False)

            # pooled never sees the N rows, so it is computed once per repeat
            # and reused across the curve: it is flat in N by construction.
            p_pooled = hier.fit_predict(
                G[np.ix_(ok_other, ok_other)], S[np.ix_(ok_other, ok_other)],
                G[np.ix_(te, ok_other)], S[np.ix_(te, ok_other)],
                y[ok_other], lam_pooled, hier.OFF, hier.OFF)
            rmse_pooled = hier.rmse(p_pooled, y[te])

            for n in N_GRID:
                adapt = order[:min(n, len(order))]

                # --- mean baseline -------------------------------------
                base = y[adapt].mean() if len(adapt) else y[ok_other].mean()
                acc[reg]["mean"][n].append(
                    hier.rmse(np.full(len(te), base), y[te]))

                # --- local: the N rows alone, own selected penalty ------
                lam_l = sched["local"].get(n)
                if len(adapt) >= 2 and lam_l is not None:
                    p = hier.fit_predict_local(
                        G[np.ix_(adapt, adapt)], G[np.ix_(te, adapt)],
                        y[adapt], lam_l)
                    acc[reg]["local"][n].append(hier.rmse(p, y[te]))
                else:
                    acc[reg]["local"][n].append(
                        hier.rmse(np.full(len(te), base), y[te]))

                acc[reg]["pooled"][n].append(rmse_pooled)

                # --- the hierarchical estimators -----------------------
                for kind in ("hier_b", "hier", "hier+tsa"):
                    cfg = sched["hier_b" if kind == "hier_b"
                                else "hier"].get(n)
                    if cfg is None:
                        continue
                    if kind == "hier+tsa":
                        tr = np.concatenate(
                            [ok_other, adapt, ok_tsa]).astype(int)
                        yy = y[tr].copy()
                        ww = np.ones(len(tr))
                        aux = np.zeros(len(tr), bool)
                        aux[len(ok_other) + len(adapt):] = True
                        yy[aux] -= AUX_OFFSET   # put TSA on the ITC scale
                        ww[aux] = AUX_W         # and down-weight it
                    else:
                        tr = np.concatenate([ok_other, adapt]).astype(int)
                        yy, ww = y[tr], np.ones(len(tr))
                    p = hier.fit_predict(
                        G[np.ix_(tr, tr)], S[np.ix_(tr, tr)],
                        G[np.ix_(te, tr)], S[np.ix_(te, tr)],
                        yy, *cfg, w_tr=ww)
                    acc[reg][kind][n].append(hier.rmse(p, y[te]))

    # ---- report ----------------------------------------------------------
    out: dict = {"target": target, "n_itc": len(t_itc),
                 "n_compounds": len(cmpds), "n_tsa": len(t_tsa),
                 "n_other_itc": len(other),
                 "target_pkd_sd": float(y[t_itc].std()),
                 "replicate_floor": SIGMA_REPLICATE,
                 "repeats": args.repeats, "n_grid": list(N_GRID),
                 "donors": donors,
                 "schedule": {k: {str(n): list(v) if isinstance(v, tuple)
                                  else v for n, v in d_.items()}
                              if isinstance(d_, dict) else d_
                              for k, d_ in sched.items()},
                 "regimes": {}}

    for reg in ("cold", "warm"):
        print(f"=== {reg} regime "
              + ("(test compound unseen everywhere)" if reg == "cold"
                 else "(test compound seen on other enzymes, never on "
                      f"{target})"))
        hdr = f"{'N rows':>7s} " + " ".join(f"{k:>13s}" for k in KINDS)
        print(hdr)
        print("-" * len(hdr))
        block: dict = {}
        for n in N_GRID:
            cells = []
            for k in KINDS:
                v = np.array(acc[reg][k][n])
                if len(v) == 0:
                    cells.append("-")
                    continue
                m, se = v.mean(), v.std() / np.sqrt(len(v))
                cells.append(f"{m:.3f}+-{se:.3f}")
                block.setdefault(k, {})[str(n)] = {
                    "rmse": float(m), "se": float(se), "reps": int(len(v))}
            print(f"{n:7d} " + " ".join(f"{c:>13s}" for c in cells))
        print()
        n = N_GRID[-1]
        h = np.array(acc[reg]["hier"][n])
        pairs = [("local", acc[reg]["local"][n]),
                 ("mean", acc[reg]["mean"][n]),
                 ("pooled", acc[reg]["pooled"][n]),
                 ("hier_b", acc[reg]["hier_b"][n]),
                 ("hier+tsa", acc[reg]["hier+tsa"][n])]
        block["paired_vs_hier"] = {}
        for name, arr in pairs:
            arr = np.array(arr)
            if len(arr) != len(h) or len(h) == 0:
                continue
            dif = arr - h
            se = dif.std() / np.sqrt(len(dif))
            print(f"  hier vs {name:9s} at N={n}: {dif.mean():+.3f} "
                  f"+- {se:.3f} pKd  (hier better if positive)")
            block["paired_vs_hier"][name] = {
                "delta": float(dif.mean()), "se": float(se)}
        out["regimes"][reg] = block
        print()

    print(f"The +- figures are resampling standard errors over "
          f"{args.repeats} repeats that draw {n_te} test compounds from the "
          f"same {len(cmpds)}, so the repeats overlap heavily. They describe "
          "the spread of this split, not uncertainty about the population, "
          "and they understate the latter.")

    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
