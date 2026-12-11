#!/usr/bin/env python
"""How many Ki measurements does a new enzyme need before the offset pays?

Section 9 found the enzyme intercept doing nothing on the few-shot split, and
the reason was that the split hands CA IX 2,883 training rows. The shrinkage
estimator is a low-data device; this sweeps the low-data range it was built for.

Design
------
The trunk is trained ONCE per arm with CA IX entirely absent, and the offset is
then solved in closed form at each N. That is not a shortcut: it is the
scenario the project's objective names -- accuracy on one enzyme from few rows
WITHOUT fine-tuning. Retraining the trunk on the N rows would be fine-tuning,
and would also make the experiment 200 training runs instead of 2.

  cold arm   trunk trained with no enzyme effect at all
  warm arm   trunk trained with the effect active on the OTHER isozymes, so it
             has learned to leave per-enzyme level to the offsets

Both arms give CA XII a compound-grouped 40% in training and validate on its
remaining 60%, so epoch selection happens in the fitted-offset regime. Getting
this wrong is what invalidated the first run of section 9: a validation isozyme
held out entirely sits at offset 0 and penalises the mechanism under test.

The test set is FIXED across every N -- the 4,530 CA IX rows whose ligands are
disjoint from the sampling pool -- so the curve is comparable along its own
x-axis. The PLBD curve shrank its test set as N grew, which this avoids.

Baselines at each N, both honest and both available to someone holding N
measurements of a new enzyme:
  pooled     the trunk's own prediction, offset 0 (N-independent)
  N-mean     predict the mean of the N labels and nothing else

lambda is reported three ways, because picking it on the CA IX test set would
make the whole curve an oracle:
  lam30      the value fixed a priori by the earlier PLBD work -- the headline
  sel        picked at each N on a SECOND enzyme (CA XII) given the same number
             of rows, then applied to CA IX. This is the protocol someone could
             actually run.
  oracle     the best lambda per N on the CA IX test set. Upper bound only; the
             gap between sel and oracle is the cost of not knowing lambda.
CA XII's 40% slice is in the trunk's training set in both arms, so its
residuals are in-sample and `sel` is mildly optimistic as a stand-in for a
genuinely new enzyme. Removing that would need a third held-out isozyme and a
third trunk.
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
from model import KiModel                               # noqa: E402

TARGET, VAL_ISO = "CA IX", "CA XII"
N_GRID = [0, 2, 5, 10, 16, 21, 50, 100, 250, 500, 1000, 2883]
LAMS = [3.0, 10.0, 30.0, 100.0]
REPEATS = 30


def train_trunk(b, tr, va, enz_effect, epochs, lr, seed, warmup_enz=3):
    cfg = T.LADDER["A"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m = KiModel(b.seq_tab.shape[1], b.lig_tab.shape[1],
                use_conditions=cfg["use_conditions"],
                heteroscedastic=cfg["heteroscedastic"],
                use_pH_layer=cfg["use_pH_layer"],
                n_enz=b.n_enz if enz_effect else 0, lam_enz=30.0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, best_state = float("inf"), None
    for ep in range(epochs):
        on = enz_effect and ep >= warmup_enz
        if on:
            r = T.pooled_residuals(m, b, tr)
            rt, et = torch.from_numpy(r), torch.from_numpy(b.enz[tr])
            m.refresh_offsets(rt, et)
            b.enz_off[:] = 0.0
            b.enz_off[tr] = m.loo_offsets(rt, et).numpy()
        trl = T.run_epoch(m, b, tr, cfg, opt, rng=rng,
                          enz_mode="loo" if on else "off")
        val = T.run_epoch(m, b, va, cfg, None,
                          enz_mode="table" if on else "off")
        ok = (not enz_effect) or ep >= warmup_enz
        if val < best and ok:
            best = val
            best_state = {k: v.clone() for k, v in m.state_dict().items()}
        sched.step()
        print(f"    epoch {ep:2d}  train {trl:8.4f}  val {val:8.4f}"
              f"{'  *' if val == best and ok else ''}", flush=True)
    if best_state:
        m.load_state_dict(best_state)
    return m, best


def rmse(a, b_):
    return float(np.sqrt(np.mean((a - b_) ** 2)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path,
                    default=ROOT / "data/processed/ca_ki_splits.parquet")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--warmup-enz", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "results/ca9_ki_curve.json")
    a = ap.parse_args()

    df = pd.read_parquet(a.data)
    df, _ = T.collapse_propagated(df)
    df = df[df.isozyme.notna()].reset_index(drop=True)
    fs = df.split_fewshot_iso
    iso = df.isozyme

    is_tgt = iso.eq(TARGET).to_numpy()
    pool = np.flatnonzero(is_tgt & fs.eq("train").to_numpy())
    test = np.flatnonzero(is_tgt & fs.eq("test").to_numpy())
    tr = np.flatnonzero((~is_tgt) & fs.eq("train").to_numpy())
    va = np.flatnonzero((~is_tgt) & fs.eq("val").to_numpy())
    vpool = np.flatnonzero(iso.eq(VAL_ISO).to_numpy()
                           & fs.eq("train").to_numpy())
    print(f"  trunk train {len(tr):,} (no {TARGET})   val {len(va):,} "
          f"({VAL_ISO}, 60%)   {TARGET} pool {len(pool):,}  test {len(test):,}"
          f"   {VAL_ISO} lam-pick pool {len(vpool):,}")

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df.sequence, df.smiles)
    b = T.Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    b.seq_tab, b.lig_tab = seq_tab, lig_tab
    y_test, y_pool = b.y[test], b.y[pool]
    sd_test = float(np.std(y_test))
    print(f"  {TARGET} test label sd {sd_test:.3f}  "
          f"(pool sd {float(np.std(y_pool)):.3f})")

    out = dict(target=TARGET, n_grid=N_GRID, lams=LAMS, repeats=a.repeats,
               n_trunk_train=int(len(tr)), n_pool=int(len(pool)),
               n_test=int(len(test)), test_sd=sd_test,
               n_sel_pool=int(len(vpool)), n_sel_test=int(len(va)), arms={})

    for arm, enz in (("cold", False), ("warm", True)):
        print(f"\n=== {arm} trunk (enzyme effect during training: {enz}) ===",
              flush=True)
        m, val = train_trunk(b, tr, va, enz, a.epochs, a.lr, a.seed,
                             warmup_enz=min(a.warmup_enz, a.epochs - 1))
        mu_test, _ = T.predict(m, b, test)          # offset off: pooled
        r_pool = y_pool - T.predict(m, b, pool)[0]
        pooled_rmse = rmse(mu_test, y_test)
        print(f"  pooled RMSE on {TARGET} test: {pooled_rmse:.3f}   "
              f"(val {val:.4f})", flush=True)

        # the lambda-selection enzyme: same machinery, CA XII
        mu_sel, _ = T.predict(m, b, va)
        r_selpool = b.y[vpool] - T.predict(m, b, vpool)[0]
        y_sel = b.y[va]

        res = {"pooled_rmse": pooled_rmse, "val_loss": float(val), "by_n": {}}
        rng = np.random.default_rng(a.seed + 7)
        for n in N_GRID:
            reps = 1 if n in (0, len(pool)) else max(1, a.repeats)
            keys = [f"lam{l:g}" for l in LAMS] + ["sel", "oracle_rep"]
            acc = {k: [] for k in keys}
            acc["nmean"], acc["sel_lam"] = [], []
            for _ in range(reps):
                idx = (rng.choice(len(pool), size=n, replace=False)
                       if 0 < n < len(pool) else np.arange(len(pool))[:n])
                rs = r_pool[idx]
                per_lam = {}
                for l in LAMS:
                    bt = float(rs.sum() / (n + l)) if n else 0.0
                    per_lam[l] = rmse(mu_test + bt, y_test)
                    acc[f"lam{l:g}"].append(per_lam[l])
                acc["oracle_rep"].append(min(per_lam.values()))
                if n:
                    acc["nmean"].append(
                        rmse(np.full_like(y_test, y_pool[idx].mean()), y_test))
                    # pick lambda on CA XII with the same row budget
                    k = min(n, len(vpool))
                    sidx = rng.choice(len(vpool), size=k, replace=False)
                    srs = r_selpool[sidx].sum()
                    sl = min(LAMS, key=lambda l: rmse(
                        mu_sel + float(srs / (k + l)), y_sel))
                else:
                    sl = LAMS[0]
                acc["sel_lam"].append(sl)
                acc["sel"].append(per_lam[sl])
            row = {}
            for k, v in acc.items():
                if k == "sel_lam":
                    row[k] = dict(mode=float(max(set(v), key=v.count)),
                                  spread=sorted({float(x) for x in v}))
                    continue
                v = np.asarray(v, float)
                row[k] = dict(
                    rmse=(float(v.mean()) if v.size else float("nan")),
                    se=(float(v.std() / max(np.sqrt(v.size), 1))
                        if v.size else float("nan")),
                    reps=int(v.size))
            res["by_n"][str(n)] = row
            best = min(LAMS, key=lambda l: row[f"lam{l:g}"]["rmse"])
            print(f"    N={n:<5} pooled {pooled_rmse:.3f}  "
                  + "  ".join(f"lam{l:g} {row[f'lam{l:g}']['rmse']:.3f}"
                              for l in LAMS)
                  + f"  sel {row['sel']['rmse']:.3f}"
                  + f" (lam{row['sel_lam']['mode']:g})"
                  + f"  oracle {row['oracle_rep']['rmse']:.3f}"
                  + f"  N-mean {row['nmean']['rmse']:.3f}"
                  + f"   bestlam {best:g}", flush=True)
        out["arms"][arm] = res

    a.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
