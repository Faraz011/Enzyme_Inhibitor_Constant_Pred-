"""The ceiling of the physics route, with the encoder taken out of the way.

A neural model that fails on a condition holdout has two possible excuses: the
physics is wrong, or the encoder could not predict the pair. This experiment
removes the second one. Each (compound, protein) pair gets its OWN free
intrinsic parameters -- pKd_int and dH0, fitted directly -- and the only thing
shared across the dataset is the handful of stoichiometries. There is no
featurisation and no generalisation to unseen pairs.

Fit on the training rows of a split; predict the held-out condition for pairs
that appeared in training. For the three condition holdouts that is a real
test, because the same pair genuinely recurs at other temperatures, pH values
and buffers (51, 24 and 16 pairs straddle, by design -- itc_data.split_integrity).

What the result means:

  oracle does well, network does not   -> physics is sound, encoder is the
                                          bottleneck. Expected on 192 compounds.
  oracle does badly                    -> the closed form is wrong, and no
                                          encoder will rescue it.

The no-linkage control refits the same per-pair parameters with every
stoichiometry pinned at zero, which is the "observed equals intrinsic"
assumption. Comparing against it isolates what the linkage contributes when
pair identity is free, so the comparison cannot be confounded by encoder
quality in either direction.

Run:
    python -I experiments/oracle_physics.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import itc_data  # noqa: E402
import physics_itc as PI  # noqa: E402

SPLITS = ("T_holdout", "pH_holdout", "buffer_holdout")

# the cross-buffer measurement, and the value theory would have assumed
MEASURED = dict(n_H=0.51, n_Zn=0.36, m_c=0.37, m_z=0.41)
UNITY = dict(n_H=1.0, n_Zn=1.0, m_c=1.0, m_z=1.0)
NONE = dict(n_H=0.0, n_Zn=0.0, m_c=0.0, m_z=0.0)


def fit_oracle(data, split: str, learn_stoich: bool, init: dict,
               use_dCp: bool = False, mode: str = "physics",
               steps: int = 4000, lr: float = 0.05) -> dict:
    """mode 'physics' runs the full closed form; mode 'constant' gives each
    pair two free numbers and no physics whatsoever -- no van 't Hoff, no
    Gibbs, no linkage. That is the control the earlier 'no linkage' config was
    NOT: zeroing the stoichiometries leaves the thermodynamic chain running, so
    it cannot say what the chain contributes."""
    df = data.df
    s = data.splits[split]
    train = s["train"] | s["val"]
    st = data.stats_for(split)   # train-rows-only; never the whole dataset

    codes, uniq = pd.factorize(df["pair"])
    idx = torch.as_tensor(codes.astype(np.int64))
    n_pair = len(uniq)

    pkd_int = torch.full((n_pair,), st["pkd_mean"], requires_grad=True)
    dH0 = torch.full((n_pair,), st["dh_mean"], requires_grad=True)
    params = [pkd_int, dH0]
    dCp_p = torch.zeros(n_pair, requires_grad=True) if use_dCp else None
    if dCp_p is not None:
        params.append(dCp_p)

    stoich = {k: torch.tensor(float(v), requires_grad=learn_stoich)
              for k, v in init.items()}
    if learn_stoich:
        params += list(stoich.values())

    opt = torch.optim.Adam(params, lr=lr)
    tr = torch.as_tensor(np.flatnonzero(train))
    P = {k: v for k, v in data.phys.items()}

    def predict(sel):
        i = idx[sel]
        p_int, h0 = pkd_int[i], dH0[i]
        if mode == "constant":
            return p_int, h0          # two free numbers per pair, nothing else
        dcp = dCp_p[i] if dCp_p is not None else torch.zeros_like(h0)
        dS0 = PI.dS0_from_dH_and_pKd(h0, p_int)
        ln_kd = PI.ln_Kd_observed(
            dH0=h0, dS0=dS0, dCp=dcp, T=P["T"][sel], pH=P["pH"][sel],
            pKa_cmpd=P["pKa_cmpd"][sel], pKa_Zn=P["pKa_Zn"][sel],
            m_c=stoich["m_c"], m_z=stoich["m_z"],
            mask_pka_cmpd=P["mask_pka_cmpd"][sel],
            mask_pka_Zn=P["mask_pka_Zn"][sel])
        dh = PI.dH_observed(
            dH0=h0, dCp=dcp, T=P["T"][sel], pH=P["pH"][sel],
            pKa_cmpd=P["pKa_cmpd"][sel], dHa_cmpd=P["dHa_cmpd"][sel],
            dHa_buf=P["dHa_buf"][sel], pKa_Zn=P["pKa_Zn"][sel],
            dHa_Zn=P["dHa_Zn"][sel], n_H=stoich["n_H"], n_Zn=stoich["n_Zn"],
            mask_cmpd=P["mask_exch"][sel], mask_Zn=P["mask_zn"][sel])
        return PI.pKd_from_ln_Kd(ln_kd), dh

    for _ in range(steps):
        opt.zero_grad()
        p, h = predict(tr)
        mp, mh = data.m_pkd[tr], data.m_dh[tr]
        loss = (((p - data.y_pkd[tr]) ** 2 * mp).sum() / mp.sum().clamp(min=1)
                / st["pkd_sd"] ** 2
                + ((h - data.y_dh[tr]) ** 2 * mh).sum() / mh.sum().clamp(min=1)
                / st["dh_sd"] ** 2)
        if dCp_p is not None:
            loss = loss + 0.05 * (dCp_p ** 2).mean()
        loss.backward()
        opt.step()

    # evaluate only on test rows whose pair was fitted
    seen = np.zeros(n_pair, bool)
    seen[codes[train]] = True
    test_sel = s["test"] & seen[codes]
    out = {"n_test_rows": int(test_sel.sum()),
           "n_pairs_fitted": int(seen.sum()),
           "train_loss": float(loss.detach()),
           "stoichiometry": {k: float(v.detach()) for k, v in stoich.items()}}
    with torch.no_grad():
        ts = torch.as_tensor(np.flatnonzero(test_sel))
        if len(ts) == 0:
            return out
        p, h = predict(ts)
        # Stratify by whether the linkage term is live on the row. A physics
        # model and a no-physics control are IDENTICAL on rows where pKa or
        # dHa is missing, because the masked term is exactly zero. Pooling
        # those rows in dilutes any real effect toward nothing, and on the
        # pH holdout only 19% of test rows carry a live exchange term.
        live = data.phys["mask_exch"][ts].numpy().astype(bool)
        out["n_live"] = int(live.sum())
        out["frac_live"] = float(live.mean())
        for tag, pred, obs, m in (
            ("pkd", p, data.y_pkd[ts], data.m_pkd[ts]),
            ("dh", h, data.y_dh[ts], data.m_dh[ts]),
        ):
            ok = m.numpy().astype(bool)
            err = pred.numpy() - obs.numpy()
            for suffix, keep in (("", ok), ("_live", ok & live),
                                 ("_dead", ok & ~live)):
                e = err[keep]
                if len(e) < 2:
                    out[tag + suffix] = dict(n=int(len(e)))
                    continue
                out[tag + suffix] = dict(
                    n=int(len(e)),
                    rmse=float(np.sqrt((e ** 2).mean())),
                    mae=float(np.abs(e).mean()),
                    bias=float(e.mean()))
    return out


if __name__ == "__main__":
    print("Loading data")
    data = itc_data.load(verbose=False)
    report: dict = {}
    configs = [
        ("per-pair constant (no physics at all)",
         dict(learn_stoich=False, init=NONE, mode="constant")),
        ("thermo chain only, no linkage",
         dict(learn_stoich=False, init=NONE)),
        ("+ linkage, stoichiometry pinned at 1",
         dict(learn_stoich=False, init=UNITY)),
        ("+ linkage, pinned at the measured 0.51",
         dict(learn_stoich=False, init=MEASURED)),
        ("+ linkage, stoichiometry learned",
         dict(learn_stoich=True, init=MEASURED)),
        ("+ linkage learned + dCp",
         dict(learn_stoich=True, init=MEASURED, use_dCp=True)),
    ]
    for split in SPLITS:
        print(f"\n=== {split} ===")
        report[split] = {}
        for label, kw in configs:
            r = fit_oracle(data, split, **kw)
            report[split][label] = r
            if "pkd" not in r:
                print(f"  {label:40s} no test rows with a fitted pair")
                continue
            lv = r.get("dh_live", {})
            print(f"  {label:40s} pKd {r['pkd']['rmse']:.3f}  "
                  f"dH {r['dh']['rmse']:5.2f}   |   on the "
                  f"{r['n_live']} rows where the linkage is live: "
                  f"pKd {r['pkd_live'].get('rmse', float('nan')):.3f}  "
                  f"dH {lv.get('rmse', float('nan')):5.2f}")
        st = report[split]["+ linkage, stoichiometry learned"]["stoichiometry"]
        print("  learned stoichiometry: "
              + "  ".join(f"{k}={v:+.3f}" for k, v in st.items()))

    out = ROOT / "results" / "oracle_physics.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")
