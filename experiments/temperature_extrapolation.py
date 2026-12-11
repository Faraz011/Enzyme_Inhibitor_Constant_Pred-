"""Does the ITC enthalpy label buy temperature extrapolation?

This is the experiment the BindingDB route could not run. There, dH was a
latent with a flat direction at a single temperature (findings section 4), so
nothing pinned the van 't Hoff slope. Here ITC measures dH directly at every
row, so a model trained at ONE temperature still knows how affinity should
move with temperature:

    d ln Kd / d(1/T) = dH(T) / R

The test: train at 37 C only (986 rows) and predict at 7, 12, 13, 19, 20, 31
and 43 C (231 rows). A direct model is given T as an input feature but has seen
no variation in it, so it can only emit a constant. The physics model never
sees T in its encoder at all and gets its temperature response entirely from
the closed form.

Three things are measured:

  1. test RMSE by temperature bin -- does error grow with distance from 37 C?
  2. temperature SENSITIVITY: hold the rows fixed, move T, and see how much
     each model's prediction moves. This isolates the mechanism from the fit.
  3. the van 't Hoff slope recovered per pair against the slope implied by
     each pair's own measured enthalpy.

Run:
    python -I experiments/temperature_extrapolation.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import itc_data  # noqa: E402
import physics_itc as PI  # noqa: E402
import train_itc as TI  # noqa: E402
from itc_model import ITCModel  # noqa: E402

RUNGS = ["A_direct", "B_direct_linkage", "C_physics_fixed",
         "D_physics_learned", "E_physics_dCp"]
SEEDS = [0, 1, 2]


def fit(data, rung, seed, cfg, split="T_holdout"):
    """Retrain and hand back the model itself, which train_one does not."""
    torch.manual_seed(seed)
    s = data.splits[split]
    tr = TI.subset(data, s["train"])
    va = TI.subset(data, s["val"])
    use_full = rung == "B_direct_linkage"
    ckey = "cond_full" if use_full else "cond_basic"
    kw = {k: v for k, v in cfg.items() if k != "val_loss"}
    model = ITCModel(rung, data.pair_x.shape[1], getattr(data, ckey).shape[1],
                     data.stats_for(split), hidden=kw.get("hidden", 64),
                     depth=2,
                     dropout=kw.get("dropout", 0.2))
    phys_p = {id(p) for p in model.physics_parameters()}
    opt = torch.optim.Adam([
        {"params": [p for p in model.parameters() if id(p) not in phys_p],
         "weight_decay": kw.get("wd", 1e-4)},
        {"params": model.physics_parameters(), "weight_decay": 0.0},
    ], lr=kw.get("lr", 3e-3))

    def step(batch, train):
        out = model(batch["pair_x"], batch[ckey], batch["phys"])
        return out, TI.loss_fn(out, batch["y_pkd"], batch["y_dh"],
                               batch["m_pkd"], batch["m_dh"],
                               data.stats_for(split),
                               dCp_weight=0.05 if train else 0.0,
                               dCp=out.get("dCp"))

    best, state, best_ep = float("inf"), None, -1
    for ep in range(1500):
        model.train(); opt.zero_grad()
        _, loss = step(tr, True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                _, vl = step(va, False)
            if float(vl) < best - 1e-6:
                best, best_ep = float(vl), ep
                state = {k: t.clone() for k, t in model.state_dict().items()}
            elif ep - best_ep > 250:
                break
    if state:
        model.load_state_dict(state)
    return model.eval(), ckey


def run_split(data, split: str, chosen: dict) -> dict:
    s = data.splits[split]
    te = TI.subset(data, s["test"])
    df_te = data.df[s["test"]].reset_index(drop=True)
    train_T = sorted(data.df.T_C[s["train"] | s["val"]].unique().tolist())
    print(f"\n########## {split} ##########")
    print(f"  trained at {train_T} C on {int(s['train'].sum())} rows; "
          f"test {int(s['test'].sum())} rows at "
          f"{sorted(df_te.T_C.unique().tolist())} C")

    report: dict = {"train_temperatures": train_T,
                    "test_temperatures": sorted(df_te.T_C.unique().tolist())}

    # ---------------------------------------------------------------- 1 & 2
    print("\n  1. test RMSE by temperature, and 2. temperature sensitivity")
    bins = sorted(df_te.T_C.unique())
    rows = {}
    for rung in RUNGS:
        cfg = chosen.get(f"{split}|{rung}", dict(TI.GRID[0]))
        per_seed_bin, sens, slopes = [], [], []
        for seed in SEEDS:
            model, ckey = fit(data, rung, seed, cfg, split=split)
            with torch.no_grad():
                p = model(te["pair_x"], te[ckey], te["phys"])["pkd"].numpy()
                # sensitivity: same rows, temperature shifted by +10 K
                phys2 = dict(te["phys"], T=te["phys"]["T"] + 10.0)
                cond2 = te[ckey].clone()
                if ckey == "cond_basic":
                    cond2[:, 0] = cond2[:, 0] + 1.0        # T scaled by 10 K
                else:
                    cond2[:, 0] = cond2[:, 0] + 1.0
                p_hot = model(te["pair_x"], cond2, phys2)["pkd"].numpy()
            sens.append(float(np.abs(p_hot - p).mean()))
            obs = te["y_pkd"].numpy(); m = te["m_pkd"].numpy().astype(bool)
            per_seed_bin.append({
                int(b): float(np.sqrt(np.mean(
                    (p[m & (df_te.T_C.to_numpy() == b)]
                     - obs[m & (df_te.T_C.to_numpy() == b)]) ** 2)))
                for b in bins})
            # van 't Hoff slope the model implies, d pKd / dT at 310 K
            slopes.append(float(np.mean((p_hot - p) / 10.0)))
        rows[rung] = dict(
            rmse_by_T={str(int(b)): float(np.mean([d[b] for d in per_seed_bin]))
                       for b in bins},
            sensitivity_pkd_per_10K=float(np.mean(sens)),
            sensitivity_sd=float(np.std(sens)),
            mean_dpkd_dT=float(np.mean(slopes)))
        r = rows[rung]
        print(f"\n  {rung}")
        print("    RMSE by T: " + "  ".join(
            f"{int(b)}C={r['rmse_by_T'][str(int(b))]:.2f}" for b in bins))
        print(f"    moves {r['sensitivity_pkd_per_10K']:.3f} pKd units per "
              f"+10 K  (sd {r['sensitivity_sd']:.3f})")
    report["by_rung"] = rows

    # ------------------------------------------------------------------- 3
    print("\n  3. what the measured enthalpy says the slope should be")
    # d pKd / dT = -dH / (R T^2 ln 10), from van 't Hoff with Kd dissociation.
    dh = df_te.dH_obs.to_numpy(float)
    T = df_te.T_K.to_numpy(float)
    implied = -dh / (PI.R * T ** 2 * PI.LN10) * 10.0   # per 10 K
    ok = np.isfinite(implied)
    print(f"     implied |d pKd| per 10 K from each row's own dH: "
          f"mean {np.abs(implied[ok]).mean():.3f}  "
          f"median {np.median(np.abs(implied[ok])):.3f}  "
          f"(dH mean {np.nanmean(dh):.1f} kJ/mol)")
    report["implied_sensitivity_per_10K"] = dict(
        mean_abs=float(np.abs(implied[ok]).mean()),
        median_abs=float(np.median(np.abs(implied[ok]))))

    # row-weighted summary by extrapolation distance
    import pandas as pd
    cnt = df_te.groupby("T_C").size()
    ref = float(np.mean(train_T))
    tab = pd.DataFrame([
        dict(T=int(t), dT=abs(int(t) - round(ref)), n=int(n),
             **{r: rows[r]["rmse_by_T"][str(int(t))] for r in RUNGS})
        for t, n in cnt.items()])
    beyond = tab.dT > (max(train_T) - min(train_T)) / 2 + 6
    report["weighted"] = {}
    print("\n     row-weighted pKd RMSE")
    for label, g in (("inside/near the training range", tab[~beyond]),
                     ("beyond it", tab[beyond]), ("all", tab)):
        if not len(g):
            continue
        n = g.n.sum()
        vals = {r: float(np.sqrt((g.n * g[r] ** 2).sum() / n)) for r in RUNGS}
        report["weighted"][label] = dict(n=int(n), **vals)
        print(f"       {label:32s} n={n:4d}   "
              + "  ".join(f"{r.split('_')[0]}={v:.3f}" for r, v in vals.items()))
    return report


def main() -> int:
    print("Loading data")
    data = itc_data.load(verbose=False)
    ladder = ROOT / "results" / "itc_ladder.json"
    chosen = {}
    if ladder.exists():
        chosen = json.loads(ladder.read_text()).get("chosen_config", {})
    else:
        print("  (no tuned configs yet; using the first grid entry)")

    report = {s: run_split(data, s, chosen)
              for s in ("T_holdout", "T_holdout_2temp")}
    out = ROOT / "results" / "temperature_extrapolation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
