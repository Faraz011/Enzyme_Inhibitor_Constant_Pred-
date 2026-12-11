"""Phase 0b++ - the B-vs-C claim on synthetic data with known ground truth.

The per-pair fit (run_synthetic_recovery.py) shows the thermodynamic
decomposition is weakly identifiable from one pair's own measurements. But the
real architecture does not fit pairs independently: a single encoder maps
(enzyme, ligand) -> six heads for every pair at once, so thousands of pairs
constrain one mapping. This script tests whether that sharing rescues it.

It is also the paper's central claim, run where the answer is checkable
(stage2 §7, experiment-plan §5 Phase 2):

    B  MLP(z, T, pH) -> pKi            conditions as input features
    C  MLP(z) -> 5 params -> physics   conditions only in closed form

Evaluated on the four cells that matter:

                    seen T          unseen T
    seen pairs      in-distribution T-extrapolation
    unseen pairs    cold-pair       cold-pair + T-extrapolation

Expectation from both plans: B wins or ties in-distribution, C wins on
T-extrapolation "by construction". If C does not beat B here - with a perfectly
learnable embedding, a correctly specified forward model and known ground truth
- then it will not beat B on BindingDB, and that is worth knowing before any
GPU time is spent.

Usage:
    python experiments/run_encoder_recovery.py [--n-pairs 3000] [--epochs 3000] [--seeds 3]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import physics as P  # noqa: E402
from recovery import SCALE_CP, SCALE_H, SCALE_S, dG_at_T0, pearson  # noqa: E402
from synthetic import generate_encoder_task  # noqa: E402

DT = torch.float32

# the temperature window the models are allowed to train on; everything
# outside it is held out for the extrapolation test
TRAIN_T_LO, TRAIN_T_HI = 288.0, 303.5


def mlp(d_in: int, d_out: int, hidden: int = 256) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(d_in, hidden), nn.GELU(),
        nn.Linear(hidden, hidden), nn.GELU(),
        nn.Linear(hidden, d_out),
    )


class ModelB(nn.Module):
    """Naive conditioning: temperature and pH are just input features."""

    def __init__(self, d_embed: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(d_embed + 2, 1, hidden)

    def forward(self, z, T, pH):
        x = torch.cat([z, ((T - P.T0) / 10.0)[:, None], ((pH - 7.0))[:, None]], -1)
        return self.net(x).squeeze(-1), None


class ModelC(nn.Module):
    """Physics layer: the encoder never sees a condition."""

    def __init__(self, d_embed: int, hidden: int = 256):
        super().__init__()
        self.trunk = mlp(d_embed, hidden, hidden)
        self.head = nn.Linear(hidden, 5)

    def heads(self, z):
        r = self.head(self.trunk(z))
        return {
            "dH0": r[:, 0] * SCALE_H,
            "dS0": r[:, 1] * SCALE_S,
            "dCp": -F.softplus(r[:, 2]) * SCALE_CP,
            "pKa1": 2.0 + 10.0 * torch.sigmoid(r[:, 3]),
            "pKa2": 2.0 + 10.0 * torch.sigmoid(r[:, 4]),
        }

    def forward(self, z, T, pH):
        h = self.heads(z)
        lnK = P.ln_Ki_app(
            h["dH0"], h["dS0"], h["dCp"], h["pKa1"], h["pKa2"], T, pH, None
        )
        return P.pKi_from_ln_Ki(lnK), h


def train(model, Z, idx, T, pH, obs, train_rows, epochs, lr=1e-3, bs=4096):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = train_rows.numel()
    for ep in range(epochs):
        perm = train_rows[torch.randperm(n)]
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            opt.zero_grad(set_to_none=True)
            pred, _ = model(Z[idx[b]], T[b], pH[b])
            loss = F.mse_loss(pred, obs[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()
    return model


@torch.no_grad()
def rmse_on(model, Z, idx, T, pH, target, rows):
    pred, _ = model(Z[idx[rows]], T[rows], pH[rows])
    return float(torch.sqrt(F.mse_loss(pred, target[rows])).item())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pairs", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    args = ap.parse_args()

    per_seed = []
    for seed in range(args.seeds):
        print(f"\n=== seed {seed} ===", flush=True)
        torch.manual_seed(seed)
        ds = generate_encoder_task(n_pairs=args.n_pairs, seed=seed)

        Z = torch.as_tensor(ds.z, dtype=DT)
        idx = torch.as_tensor(ds.pair_idx, dtype=torch.long)
        T = torch.as_tensor(ds.T, dtype=DT)
        pH = torch.as_tensor(ds.pH, dtype=DT)
        obs = torch.as_tensor(ds.pKi_obs, dtype=DT)
        true = torch.as_tensor(ds.pKi_true, dtype=DT)

        # --- splits --------------------------------------------------------
        rng = np.random.default_rng(seed)
        is_test_pair = np.zeros(ds.n_pairs, bool)
        is_test_pair[rng.choice(ds.n_pairs, ds.n_pairs // 5, replace=False)] = True

        seen_pair = ~is_test_pair[ds.pair_idx]
        seen_T = (ds.T >= TRAIN_T_LO) & (ds.T <= TRAIN_T_HI)

        cells = {
            "in_distribution": seen_pair & seen_T,
            "T_extrapolation": seen_pair & ~seen_T,
            "cold_pair": ~seen_pair & seen_T,
            "cold_pair_and_T_extrap": ~seen_pair & ~seen_T,
        }
        train_rows = torch.as_tensor(np.flatnonzero(cells["in_distribution"]))
        print(f"  {ds.n_records} records; train rows {train_rows.numel()}; "
              f"train T in [{TRAIN_T_LO}, {TRAIN_T_HI}] K")
        for k, v in cells.items():
            print(f"    {k:26s} {int(v.sum()):>7}")

        seed_res = {"seed": seed, "cells": {}, "params": {}}
        for name, Model in [("B", ModelB), ("C", ModelC)]:
            model = Model(ds.z.shape[1])
            print(f"  training model {name} "
                  f"({sum(p.numel() for p in model.parameters()):,} params) ...",
                  flush=True)
            train(model, Z, idx, T, pH, obs, train_rows, args.epochs)

            for cname, mask in cells.items():
                rows = torch.as_tensor(np.flatnonzero(mask))
                seed_res["cells"].setdefault(cname, {})[name] = {
                    "rmse_vs_obs": rmse_on(model, Z, idx, T, pH, obs, rows),
                    "rmse_vs_true": rmse_on(model, Z, idx, T, pH, true, rows),
                }

            if name == "C":
                with torch.no_grad():
                    h = model.heads(Z)
                rec = {k: v.numpy() for k, v in h.items()}
                tp = is_test_pair
                seed_res["params"] = {
                    "dH0_r_all": pearson(rec["dH0"], ds.dH0),
                    "dH0_r_test_pairs": pearson(rec["dH0"][tp], ds.dH0[tp]),
                    "dH0_median_rel_err": float(np.median(
                        np.abs(rec["dH0"] - ds.dH0) / np.abs(ds.dH0))),
                    "dS0_r_all": pearson(rec["dS0"], ds.dS0),
                    "dCp_r_all": pearson(rec["dCp"], ds.dCp),
                    "pKa1_r_all": pearson(rec["pKa1"], ds.pKa1),
                    "pKa2_r_all": pearson(rec["pKa2"], ds.pKa2),
                    "dG_r_all": pearson(dG_at_T0(rec["dH0"], rec["dS0"]),
                                        dG_at_T0(ds.dH0, ds.dS0)),
                    "dG_median_err_log": float(np.median(np.abs(
                        dG_at_T0(rec["dH0"], rec["dS0"])
                        - dG_at_T0(ds.dH0, ds.dS0)) / P.KJ_PER_LOG10_AT_T0)),
                }
        per_seed.append(seed_res)

    # --- aggregate ---------------------------------------------------------
    def agg(path_fn):
        vals = [path_fn(s) for s in per_seed]
        return float(np.mean(vals)), float(np.std(vals))

    cell_names = list(per_seed[0]["cells"].keys())
    report = {"config": vars(args) | {"out": str(args.out)},
              "per_seed": per_seed, "summary": {}}

    print("\n" + "=" * 78)
    print(f"RMSE vs NOISELESS TRUTH  (mean +/- sd over {args.seeds} seeds, "
          f"noise floor = {0.44})")
    print("=" * 78)
    print(f"{'split':<26}{'B (T,pH as features)':>26}{'C (physics layer)':>24}")
    print("-" * 78)
    for c in cell_names:
        bm, bs_ = agg(lambda s, c=c: s["cells"][c]["B"]["rmse_vs_true"])
        cm, cs_ = agg(lambda s, c=c: s["cells"][c]["C"]["rmse_vs_true"])
        report["summary"][c] = {"B_mean": bm, "B_sd": bs_,
                                "C_mean": cm, "C_sd": cs_,
                                "C_better": bool(cm < bm),
                                "pct_change": float(100 * (cm - bm) / bm)}
        flag = "  <-- C wins" if cm < bm else ""
        print(f"{c:<26}{bm:>14.4f} +/-{bs_:<8.4f}{cm:>14.4f} +/-{cs_:<6.4f}{flag}")
    print("-" * 78)

    print("\nModel C parameter recovery (shared encoder, mean over seeds):")
    for k in per_seed[0]["params"]:
        m, s_ = agg(lambda s, k=k: s["params"][k])
        print(f"  {k:<24}{m:>10.4f} +/-{s_:.4f}")
        report["summary"][k] = {"mean": m, "sd": s_}

    verdict = {
        "C_beats_B_on_T_extrapolation":
            report["summary"]["T_extrapolation"]["C_better"],
        "C_beats_B_on_cold_pair_and_T_extrap":
            report["summary"]["cold_pair_and_T_extrap"]["C_better"],
        "B_competitive_in_distribution":
            not report["summary"]["in_distribution"]["C_better"],
        "encoder_recovers_dH0_within_20pct":
            bool(report["summary"]["dH0_median_rel_err"]["mean"] < 0.20),
        "encoder_recovers_dG_within_0p3_log":
            bool(report["summary"]["dG_median_err_log"]["mean"] < 0.30),
    }
    report["verdict"] = verdict
    print("\nVERDICT")
    for k, v in verdict.items():
        print(f"  [{'YES' if v else 'NO '}] {k}")

    args.out.mkdir(parents=True, exist_ok=True)
    out_json = args.out / "encoder_recovery.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n  report -> {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
