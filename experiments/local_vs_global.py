"""Does a per-enzyme model beat a pooled one? Measure it, per enzyme.

The question that decides the project's objective: if the goal is maximum
accuracy on one enzyme, is a model fit on that enzyme's rows alone the best
estimator for it?

Three estimators, each scored on the SAME held-out rows of one target, with
compound-grouped folds so a compound never appears on both sides:

  local    ridge on that target's ITC rows only
  pooled   ridge on every target's ITC rows, no target term
  hier     partial pooling: every target's rows, plus a per-target random
           intercept and a per-target random slope deviation, each penalised
           separately. lam_b, lam_d -> inf is exactly `pooled` and
           lam_b, lam_d -> 0 is exactly `local`, so this estimator CONTAINS
           both and a win is a win over both rather than a compromise.

Ridge, not the physics model: this is the baseline the per-enzyme claim has to
clear before any network is worth training, and it isolates the pooling
question from everything else. Features are the compound's Morgan bits, so
`local` and `pooled` differ only in which rows they see.

Two corrections from the previous version
-----------------------------------------
1. It had no per-target intercept. This module's header used to claim one --
   "ridge on every target's ITC rows + a per-target intercept" -- while the
   code implemented a random slope only, on a feature matrix with every
   constant column dropped, so no per-target offset was expressible. The
   estimator now lives in `src/hier.py` and has both terms.

2. Every penalty was chosen by minimising TEST RMSE. There was no validation
   split: the old code took `min` over the penalty grid of the score on the
   held-out folds, for all three estimators. That inflates all three, but
   `hier` swept 42 combinations against local's and pooled's 6, so it had
   seven times as many attempts at the test set -- and the gain it reported,
   +0.014 pKd, is about what selection advantage alone would buy. Penalties
   are now chosen on INNER validation folds carved out of each outer fold's
   training rows, so the outer test rows are never used for selection and the
   grid sizes no longer matter.

Reports RMSE in pKd units against the replicate noise floor, which is the
accuracy no estimator can beat.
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

SEED = 0
N_FOLDS = 5
N_INNER = 2
# 40 was the old threshold, which excluded every data-poor enzyme -- that is,
# exactly the regime the project cares about. 25 lets CA IX (29 rows) in. Any
# lower and an outer fold has fewer than about five test rows, which is not a
# measurement; `ca9_curve.py` is the right instrument below that.
MIN_ROWS = 25
SIGMA_REPLICATE = 0.277   # ITC within-cell replicate sd, 187 cells
LAMS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def morgan(smiles: list[str], bits: int = 512) -> np.ndarray:
    """Stack the project's own per-compound featuriser, so bits match training."""
    return np.stack([morgan_one(s, bits) for s in smiles])


def folds_by_compound(cmpd: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Assign each row a fold via its compound, so no compound straddles."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(cmpd)
    assign = dict(zip(uniq, rng.integers(0, k, len(uniq))))
    return np.array([assign[c] for c in cmpd])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/processed/plbd_merged.parquet")
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS)
    ap.add_argument("--out", default="results/local_vs_global.json")
    args = ap.parse_args()

    d = pd.read_parquet(ROOT / args.data)
    d = d[(d.technique == "ITC") & d.pKd_obs.notna() & d.smiles.notna()].copy()
    d["target"] = d["isozyme"].fillna(d["prot_name"].str.split(";").str[0])

    X_all = morgan(d.smiles.tolist()).astype(np.float64)
    X_all = X_all[:, X_all.std(0) > 0]   # drop bits constant across the set
    y_all = d.pKd_obs.to_numpy(np.float64)
    tgt = d["target"].to_numpy()
    cmp_ = d.cmpd_id.to_numpy()

    print(f"{len(d):,} ITC rows, {X_all.shape[1]} informative bits, "
          f"{d['target'].nunique()} targets")
    print(f"replicate noise floor: {SIGMA_REPLICATE:.3f} pKd "
          "-- no estimator can beat this")
    print(f"penalties chosen on {N_INNER} inner validation folds per outer "
          "fold; outer test rows never used for selection\n")

    targets = [t for t in np.unique(tgt)
               if (tgt == t).sum() >= args.min_rows]
    # A coarser grid than hier.py's, because here it is swept inside nested
    # cross-validation: 5 outer folds x 2 inner folds x every configuration,
    # per target. Selection is now unbiased, so grid size no longer buys an
    # advantage and there is nothing to gain by making it finer than the
    # spacing the inner folds can actually resolve. The corners that switch
    # each term off are kept, so `pooled` and `slope only` stay reachable.
    hier_cfgs = [(g, dd, b) for g in (10.0, 100.0)
                 for dd in (0.3, 3.0, hier.OFF)
                 for b in (0.3, 1.0, 10.0, hier.OFF)]

    G_full = X_all @ X_all.T
    S_full = (tgt[:, None] == tgt[None, :]).astype(np.float64)

    def score(kind, cfg, tr_rows, te_rows, m_t):
        """Fit `kind` on tr_rows, predict te_rows. tr_rows is already free of
        every compound appearing in te_rows."""
        if kind == "local":
            i = tr_rows[m_t[tr_rows]]
            if len(i) < 3:
                return None
            return hier.fit_predict_local(
                G_full[np.ix_(i, i)], G_full[np.ix_(te_rows, i)],
                y_all[i], cfg)
        if kind == "pooled":
            return hier.fit_predict(
                G_full[np.ix_(tr_rows, tr_rows)],
                S_full[np.ix_(tr_rows, tr_rows)],
                G_full[np.ix_(te_rows, tr_rows)],
                S_full[np.ix_(te_rows, tr_rows)],
                y_all[tr_rows], cfg, hier.OFF, hier.OFF)
        return hier.fit_predict(
            G_full[np.ix_(tr_rows, tr_rows)],
            S_full[np.ix_(tr_rows, tr_rows)],
            G_full[np.ix_(te_rows, tr_rows)],
            S_full[np.ix_(te_rows, tr_rows)],
            y_all[tr_rows], *cfg)

    hdr = (f"{'target':10s} {'rows':>5s} {'local':>7s} {'pooled':>7s} "
           f"{'hier':>7s} {'best':>7s} {'gain':>7s}")
    print(hdr)
    print("-" * len(hdr))

    summary = []
    for t in targets:
        m_t = tgt == t
        fold = np.full(len(d), -1)
        fold[m_t] = folds_by_compound(cmp_[m_t], N_FOLDS, SEED)

        preds = {k: [] for k in ("local", "pooled", "hier")}
        truth = []
        picked = {k: [] for k in ("local", "pooled", "hier")}

        for f in range(N_FOLDS):
            te_m = m_t & (fold == f)
            if te_m.sum() == 0:
                continue
            ok = ~np.isin(cmp_, np.unique(cmp_[te_m]))
            if ok.sum() < 10 or (ok & m_t).sum() < 6:
                continue
            te_rows = np.flatnonzero(te_m)
            tr_rows = np.flatnonzero(ok)

            # Inner validation: split the TARGET's remaining compounds, so
            # selection faces the same task as the outer fold does.
            inner_src = np.flatnonzero(ok & m_t)
            ifold = folds_by_compound(cmp_[inner_src], N_INNER, SEED + f + 1)

            # All three estimators must succeed on a fold or the fold is
            # dropped for all of them. Appending per-estimator would leave
            # the three prediction vectors different lengths, and the whole
            # target would then be skipped -- which is how HSP 90, the only
            # non-carbonic-anhydrase target and so the only held-out-family
            # case, silently vanished from this table.
            fold_p, fold_cfg, ok_fold = {}, {}, True
            for kind, grid in (("local", LAMS), ("pooled", hier.LAM_G),
                               ("hier", hier_cfgs)):
                best, best_cfg = np.inf, None
                for cfg in grid:
                    sq, cnt = 0.0, 0
                    for g in range(N_INNER):
                        iv = inner_src[ifold == g]
                        if len(iv) == 0:
                            continue
                        it = tr_rows[~np.isin(cmp_[tr_rows],
                                              np.unique(cmp_[iv]))]
                        if len(it) < 10:
                            continue
                        p = score(kind, cfg, it, iv, m_t)
                        if p is None:
                            continue
                        sq += float(((p - y_all[iv]) ** 2).sum())
                        cnt += len(iv)
                    if cnt and sq / cnt < best:
                        best, best_cfg = sq / cnt, cfg
                p = (None if best_cfg is None
                     else score(kind, best_cfg, tr_rows, te_rows, m_t))
                if p is None:
                    ok_fold = False
                    break
                fold_p[kind], fold_cfg[kind] = p, best_cfg
            if not ok_fold:
                continue
            for kind, p in fold_p.items():
                preds[kind].append(p)
                picked[kind].append(fold_cfg[kind])
            truth.append(y_all[te_rows])

        if not truth or not all(preds[k] for k in preds):
            print(f"{t:10s} {int(m_t.sum()):5d}   "
                  "skipped: no fold where all three estimators could fit")
            continue
        yy = np.concatenate(truth)
        scores = {k: hier.rmse(np.concatenate(v), yy)
                  for k, v in preds.items()}
        win = min(scores, key=scores.get)
        gain = scores["local"] - scores[win]
        print(f"{t:10s} {int(m_t.sum()):5d} {scores['local']:7.3f} "
              f"{scores['pooled']:7.3f} {scores['hier']:7.3f} "
              f"{win:>7s} {gain:+7.3f}")
        summary.append({"target": t, "rows": int(m_t.sum()),
                        "scores": scores, "winner": win, "gain": gain,
                        "picked_hier": [list(c) for c in picked["hier"]]})

    print("-" * len(hdr))
    wins = {k: sum(1 for s in summary if s["winner"] == k)
            for k in ("local", "pooled", "hier")}
    print("\nwins: " + "  ".join(f"{k}={v}" for k, v in wins.items())
          + f"  (of {len(summary)} targets)")
    g = [s["gain"] for s in summary if s["gain"] > 0]
    if g:
        print(f"improvement over a local-only fit: mean {np.mean(g):.3f}, "
              f"max {max(g):.3f} pKd")
    if summary:
        print("best RMSE across all targets: "
              f"{min(min(s['scores'].values()) for s in summary):.3f} pKd  "
              f"(noise floor {SIGMA_REPLICATE:.3f})")

    dst = ROOT / args.out
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(
        {"n_rows": int(len(d)), "n_bits": int(X_all.shape[1]),
         "min_rows": args.min_rows, "n_folds": N_FOLDS, "n_inner": N_INNER,
         "replicate_floor": SIGMA_REPLICATE,
         "selection": "inner validation folds; outer test never used",
         "wins": wins, "targets": summary}, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
