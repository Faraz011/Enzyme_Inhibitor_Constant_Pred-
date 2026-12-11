#!/usr/bin/env python
"""Is CA IX's error SHIFTED in ligand space, or STRUCTURED in it?

Section 10 bounded the per-enzyme constant: the best shift any estimator could
ever apply buys +0.004 RMSE, 8% of the noise floor, so component 3 as
specified -- random intercepts -- is arithmetically incapable of mattering on
BindingDB Ki. That bound says nothing about a per-enzyme SLOPE. If CA IX's
error varies with the ligand instead of sitting at a constant offset, a
random-intercept model is the wrong shape for it and this is where the
mechanism would show up.

The model makes the comparison exact. `head_mean` is a single Linear on the
512-dim trunk output, so:

    random intercept  = per-enzyme perturbation of head_mean.BIAS
    random slope      = per-enzyme perturbation of head_mean.WEIGHT too

Both are fitted on the enzyme's N labelled rows with the trunk frozen -- still
the no-fine-tuning case the objective names.

Nesting
-------
Ridge on X = [1, Z] with penalty diag(lam_b, alpha*I). At alpha -> inf the
slopes vanish and the intercept becomes exactly sum(r)/(N + lam_b), the
section-9 estimator. So alpha = inf is not a separate baseline, it IS the
intercept model, and any gain from alpha < inf is specifically the slope's.

Solved in the dual, which costs O(N) not O(512):
    G(a)  = J/lam_b + K/a          K = Zs Zs'      (N x N)
    c     = (G + I)^-1 r
    corr  = sum(c)/lam_b + (Z_test Zs') c / a
At alpha -> inf this collapses to sum(r)/(N + lam_b) analytically; the test
below pins that, because a nesting claim that is only asserted is worthless.

Feature spaces
--------------
trunk  the 512-dim trunk output -- the space the model's own error lives in
lig    the raw ligand features -- directions the trunk may have DISCARDED,
       which is the interesting case and the one `trunk` cannot see

The control that decides what a gain MEANS
------------------------------------------
A slope correction fitted on CA IX's rows could be doing either of two things,
and they have opposite consequences for the framework:

  per-enzyme   it captures how CA IX specifically differs -> component 3 lives,
               in slope form rather than intercept form
  global       it patches residual structure the trunk underfits for EVERY
               enzyme -> nothing per-enzyme is happening, the trunk is simply
               undertrained, and the right fix is a better trunk

`global` fits the identical correction on N rows drawn from the TRAINING
isozymes and applies it to the CA IX test set. If that helps as much, the gain
is not per-enzyme and must not be reported as component 3.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import train as T                                      # noqa: E402
from features import build_tables                      # noqa: E402
from ca9_ki_curve import TARGET, VAL_ISO, rmse, train_trunk   # noqa: E402

N_GRID = [2, 5, 10, 16, 21, 50, 100, 250, 500, 1000]
LAM_B = [30.0, 100.0]
ALPHAS = [1e1, 1e2, 1e3, 1e4, 1e5, 1e6, np.inf]
FLOOR = 0.047


def trunk_embed(model, b, rows, bs=4096):
    """The 512-dim trunk output, captured by hook so it cannot drift from
    forward()."""
    store = []
    h = model.trunk.register_forward_hook(
        lambda m, i, o: store.append(o.detach().numpy().copy()))
    try:
        T.predict(model, b, rows, bs=bs)
    finally:
        h.remove()
    return np.concatenate(store).astype(np.float32)


def stream_stats(table, rows, bs=8192):
    """Mean/std over expanded rows without materialising them (1024 Morgan
    bits over 30k rows is 247 MB in float64 for two vectors of statistics)."""
    d = table.shape[1]
    n, s1, s2 = 0, np.zeros(d, np.float64), np.zeros(d, np.float64)
    for i in range(0, len(rows), bs):
        x = table[rows[i:i + bs]].astype(np.float64)
        n += len(x)
        s1 += x.sum(0)
        s2 += (x * x).sum(0)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0.0))
    sd[sd < 1e-8] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def apply_stats(mu, sd, *blocks):
    return [((x.astype(np.float32) - mu) / sd) for x in blocks]


def corrections(Zn, rn, Zt, lam_b, alphas):
    """Ridge corrections on Zt for every alpha, from N rows. Dual form."""
    n = len(rn)
    K = (Zn @ Zn.T).astype(np.float64)
    M = Zt @ Zn.T
    J = np.ones((n, n))
    eye = np.eye(n)
    out = {}
    for a in alphas:
        if not np.isfinite(a):
            out[a] = np.full(len(Zt), float(rn.sum() / (n + lam_b)))
            continue
        c = np.linalg.solve(J / lam_b + K / a + eye, rn.astype(np.float64))
        out[a] = c.sum() / lam_b + (M @ c.astype(M.dtype)) / a
    return out


def _check_nesting() -> None:
    """alpha -> inf must reproduce sum(r)/(N+lam) exactly, not approximately."""
    rng = np.random.default_rng(0)
    Zn, rn, Zt = rng.normal(size=(7, 5)), rng.normal(size=7), rng.normal(size=(3, 5))
    got = corrections(Zn, rn, Zt, 30.0, [1e12])[1e12][0]
    want = rn.sum() / (7 + 30.0)
    assert abs(got - want) < 1e-6, f"nesting broken: {got} vs {want}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--big-repeats", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results/ca9_ki_slopes.json")
    a = ap.parse_args()

    _check_nesting()
    print("  nesting check passed: alpha->inf reproduces the intercept exactly")

    df = pd.read_parquet(ROOT / "data/processed/ca_ki_splits.parquet")
    df, _ = T.collapse_propagated(df)
    df = df[df.isozyme.notna()].reset_index(drop=True)
    fs, iso = df.split_fewshot_iso, df.isozyme
    is_tgt = iso.eq(TARGET).to_numpy()

    tr = np.flatnonzero((~is_tgt) & fs.eq("train").to_numpy())
    va = np.flatnonzero((~is_tgt) & fs.eq("val").to_numpy())
    pool = np.flatnonzero(is_tgt & fs.eq("train").to_numpy())
    test = np.flatnonzero(is_tgt & fs.eq("test").to_numpy())
    vpool = np.flatnonzero(iso.eq(VAL_ISO).to_numpy() & fs.eq("train").to_numpy())

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    m, val = train_trunk(b, tr, va, False, a.epochs, 2e-3, a.seed)

    y_t, y_s = b.y[test], b.y[va]
    mu_t = T.predict(m, b, test)[0]
    mu_s = T.predict(m, b, va)[0]
    r_pool = b.y[pool] - T.predict(m, b, pool)[0]
    r_vpool = b.y[vpool] - T.predict(m, b, vpool)[0]
    r_tr = b.y[tr] - T.predict(m, b, tr)[0]
    pooled = rmse(mu_t, y_t)
    print(f"  pooled RMSE on {TARGET} test {pooled:.4f}   "
          f"(label sd {float(np.std(y_t)):.3f})", flush=True)

    spaces, ctrl = {}, {}
    Ztr = trunk_embed(m, b, tr)
    mu_z, sd_z = Ztr.mean(0), Ztr.std(0)
    sd_z[sd_z < 1e-8] = 1.0
    spaces["trunk"] = apply_stats(
        mu_z, sd_z, trunk_embed(m, b, pool), trunk_embed(m, b, test),
        trunk_embed(m, b, vpool), trunk_embed(m, b, va))
    ctrl["trunk"] = apply_stats(mu_z, sd_z, Ztr)[0]
    del Ztr
    mu_l, sd_l = stream_stats(lig_tab, b.l_rows[tr])
    spaces["lig"] = apply_stats(
        mu_l, sd_l, *(lig_tab[b.l_rows[v]]
                      for v in (pool, test, vpool, va)))
    ctrl["lig"] = apply_stats(mu_l, sd_l, lig_tab[b.l_rows[tr]])[0]

    out = dict(target=TARGET, pooled_rmse=pooled, test_sd=float(np.std(y_t)),
               n_pool=int(len(pool)), n_test=int(len(test)),
               n_grid=N_GRID, lam_b=LAM_B,
               alphas=[("inf" if not np.isfinite(x) else x) for x in ALPHAS],
               val_loss=float(val), spaces={})

    for name, (Zp, Zt, Zvp, Zv) in spaces.items():
        Ztr_s = ctrl[name]
        print(f"\n=== feature space '{name}'  d={Zp.shape[1]} ===", flush=True)
        res = {"d": int(Zp.shape[1]), "by_n": {}}
        rng = np.random.default_rng(a.seed + 7)
        for n in N_GRID:
            reps = a.repeats if n <= 100 else a.big_repeats
            acc = {"icept": [], "sel": [], "oracle": [], "global": []}
            picks = []
            for _ in range(reps):
                idx = rng.choice(len(pool), size=n, replace=False)
                sidx = rng.choice(len(vpool), size=min(n, len(vpool)),
                                  replace=False)
                # candidate corrections on CA IX test and on the CA XII picker
                cand_t, cand_s = {}, {}
                for lb in LAM_B:
                    ct = corrections(Zp[idx], r_pool[idx], Zt, lb, ALPHAS)
                    cs = corrections(Zvp[sidx], r_vpool[sidx], Zv, lb, ALPHAS)
                    for al in ALPHAS:
                        cand_t[(lb, al)] = rmse(mu_t + ct[al], y_t)
                        cand_s[(lb, al)] = rmse(mu_s + cs[al], y_s)
                # the intercept model: alpha = inf, lam_b picked on CA XII
                lb_i = min(LAM_B, key=lambda l: cand_s[(l, np.inf)])
                acc["icept"].append(cand_t[(lb_i, np.inf)])
                key = min(cand_s, key=cand_s.get)
                acc["sel"].append(cand_t[key])
                acc["oracle"].append(min(cand_t.values()))
                picks.append(key)
                # control: same correction, fitted on the TRAINING isozymes
                gidx = rng.choice(len(tr), size=n, replace=False)
                cg = corrections(Ztr_s[gidx], r_tr[gidx], Zt, key[0], [key[1]])
                acc["global"].append(rmse(mu_t + cg[key[1]], y_t))
            row = {}
            for k, v in acc.items():
                v = np.asarray(v, float)
                row[k] = dict(rmse=float(v.mean()),
                              se=float(v.std() / max(np.sqrt(v.size), 1)),
                              reps=int(v.size))
            fin = sum(1 for _, al in picks if np.isfinite(al))
            row["picked_finite_alpha"] = f"{fin}/{len(picks)}"
            res["by_n"][str(n)] = row
            d = row["icept"]["rmse"] - row["sel"]["rmse"]
            print(f"    N={n:<5} pooled {pooled:.3f}   "
                  f"intercept {row['icept']['rmse']:.3f}   "
                  f"slope {row['sel']['rmse']:.3f}+-{row['sel']['se']:.3f}"
                  f"   global-ctrl {row['global']['rmse']:.3f}"
                  f"   oracle {row['oracle']['rmse']:.3f}"
                  f"   slope buys {d:+.3f}"
                  f"   enzyme-specific {row['global']['rmse'] - row['sel']['rmse']:+.3f}"
                  f"   finite alpha {row['picked_finite_alpha']}",
                  flush=True)
        out["spaces"][name] = res

    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
