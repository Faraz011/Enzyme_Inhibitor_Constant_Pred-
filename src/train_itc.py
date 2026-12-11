"""Train and evaluate the ITC ladder across five splits and several seeds.

Run:
    python -I src/train_itc.py                       # full ladder, 3 seeds
    python -I src/train_itc.py --rungs D_physics_learned --splits T_holdout

Why seeds matter here more than usual: the training folds are ~820 rows, so a
single run's test RMSE moves by more than most of the differences between
rungs. Every number reported is a mean over seeds with its spread, and the
ladder comparison is paired by seed -- the same seed gives every rung the same
split and the same initialisation stream, so the difference between two rungs
is measured on matched runs rather than across independent draws.

A mean-predictor row is always reported. On a shifted test set, R2 against the
test variance can be negative while the model is still better than any constant
it could have learned, so the constant has to be on the table to read the
number at all.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import itc_data  # noqa: E402
import loeo  # noqa: E402
from itc_model import (AUX_W_DEFAULT, RUNGS, ITCModel,  # noqa: E402
                       loo_intercepts, loss_fn)


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------

def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    r = np.empty(len(a), float)
    r[order] = np.arange(len(a), dtype=float)
    # average ties, so repeated affinity values do not bias the correlation
    _, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    if (cnt > 1).any():
        sums = np.zeros(len(cnt))
        np.add.at(sums, inv, r)
        r = (sums / cnt)[inv]
    return r


def metrics(pred: np.ndarray, obs: np.ndarray, mask: np.ndarray,
            train_mean: float) -> dict:
    sel = mask.astype(bool) & np.isfinite(pred) & np.isfinite(obs)
    p, o = pred[sel], obs[sel]
    n = len(o)
    if n < 2:
        return dict(n=n)
    err = p - o
    ss_tot = float(((o - o.mean()) ** 2).sum())
    const_err = o - train_mean
    out = dict(
        n=int(n),
        rmse=float(np.sqrt((err ** 2).mean())),
        mae=float(np.abs(err).mean()),
        bias=float(err.mean()),
        r2=float(1 - (err ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan"),
        # skill against the best constant the model could have carried over
        # from training -- the honest reference on a shifted test set
        skill_vs_train_mean=float(
            1 - (err ** 2).sum() / (const_err ** 2).sum())
        if (const_err ** 2).sum() > 0 else float("nan"),
        rmse_train_mean=float(np.sqrt((const_err ** 2).mean())),
    )
    if p.std() > 0 and o.std() > 0:
        out["pearson"] = float(np.corrcoef(p, o)[0, 1])
        out["spearman"] = float(np.corrcoef(_rank(p), _rank(o))[0, 1])
    else:
        out["pearson"] = out["spearman"] = 0.0
    return out


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------

def enz_codes(data: itc_data.ITCData) -> tuple[torch.Tensor, int]:
    """Integer enzyme id per row, from the isoform label itc_data builds.

    The mapping is global over the whole table, not per split, so an enzyme
    that appears only in the test rows still has an id -- and therefore a
    random-intercept table entry of exactly zero, since no training row ever
    incremented its count. That is the behaviour a held-out enzyme should
    have: the pooled prediction, with no offset invented for it.
    """
    cached = getattr(data, "_enz_cache", None)
    if cached is not None:
        return cached
    iso = data.df["iso"].to_numpy()
    uniq = np.unique(iso)
    code = {u: i for i, u in enumerate(uniq)}
    out = (torch.as_tensor([code[v] for v in iso], dtype=torch.long),
           len(uniq))
    data._enz_cache = out
    return out


def subset(data: itc_data.ITCData, m: np.ndarray) -> dict:
    i = torch.as_tensor(np.flatnonzero(m))
    enz, _ = enz_codes(data)
    return dict(
        pair_x=data.pair_x[i],
        cond_basic=data.cond_basic[i], cond_full=data.cond_full[i],
        phys={k: v[i] for k, v in data.phys.items()},
        y_pkd=data.y_pkd[i], y_dh=data.y_dh[i],
        m_pkd=data.m_pkd[i], m_dh=data.m_dh[i], m_aux=data.m_aux[i],
        enz=enz[i],
    )


def _struct_mask(data: itc_data.ITCData, test: np.ndarray):
    """has_structure for the test rows, in test order, or None.

    Structural coverage is missing not at random by isoform (CA VII and CA I
    have none at all, 281 ITC rows between them) and isoform is the split
    variable, so a pooled score on a structural rung is not interpretable: the
    term can lift the pooled number purely by improving the isozymes that
    happen to have crystallography. Both subsets get their own metrics, and
    neither is imputed to make them match.
    """
    if "has_structure" not in data.df.columns:
        return None
    hs = data.df["has_structure"].fillna(False).to_numpy(bool)
    return hs[np.flatnonzero(test)]


def train_one(data: itc_data.ITCData, rung: str, split: str, seed: int,
              epochs: int = 1500, lr: float = 3e-3, wd: float = 1e-4,
              patience: int = 250, hidden: int = 64, depth: int = 2,
              dropout: float = 0.2, w_dh: float = 1.0,
              dCp_weight: float = 0.05, w_aux: float | None = None,
              enz_effect: bool = False, lam_enz: float = 10.0,
              refresh_every: int = 10, warmup_enz: int = 300,
              enz_select: str = "zero",
              verbose: bool = False) -> dict:
    torch.manual_seed(seed)
    s = data.splits[split]
    st = data.stats_for(split)   # train-rows-only; never the whole dataset
    tr, va, te = subset(data, s["train"]), subset(data, s["val"]), subset(data, s["test"])

    use_full = rung == "B_direct_linkage"
    ckey = "cond_full" if use_full else "cond_basic"
    d_cond = getattr(data, ckey).shape[1]
    # Auxiliary rows exist only when a second technique was merged in. With
    # an ITC-only dataset there is no offset parameter and no reweighting, so
    # this path is bit-identical to the ITC-only results.
    has_aux = bool(tr["m_aux"].sum() > 0)
    if w_aux is None:
        w_aux = AUX_W_DEFAULT if has_aux else 1.0
    _, n_enz_all = enz_codes(data)
    model = ITCModel(rung, data.pair_x.shape[1], d_cond,
                     st, hidden=hidden, depth=depth, dropout=dropout,
                     aux_offset=has_aux,
                     n_enz=n_enz_all if enz_effect else 0, lam_enz=lam_enz)

    # The stoichiometries get no weight decay: they are physical quantities,
    # not capacity, and shrinking them toward zero would quietly reintroduce
    # the no-linkage model.
    # The technique offset joins them: it is a property of the instrument,
    # and decaying it toward zero would push the bias back into the encoder.
    no_decay = list(model.physics_parameters())
    if isinstance(model.aux_offset, torch.nn.Parameter):
        # only when it is learned; by default it is a fixed buffer
        no_decay.append(model.aux_offset)
    phys_p = set(id(p) for p in no_decay)
    groups = [
        {"params": [p for p in model.parameters() if id(p) not in phys_p],
         "weight_decay": wd},
        {"params": no_decay, "weight_decay": 0.0, "lr": lr},
    ]
    opt = torch.optim.Adam(groups, lr=lr)

    # Leave-one-out enzyme offsets for the training rows, refreshed every
    # `refresh_every` epochs. None means "read the table", which is correct
    # everywhere except the rows that fitted it.
    loo: dict = {"pkd": None, "dh": None}

    def run(batch, train: bool, b=(None, None)):
        out = model(batch["pair_x"], batch[ckey], batch["phys"],
                    m_aux=batch["m_aux"], enz=batch["enz"],
                    b_pkd=b[0], b_dh=b[1])
        return out, loss_fn(out, batch["y_pkd"], batch["y_dh"],
                            batch["m_pkd"], batch["m_dh"], st,
                            w_dh=w_dh,
                            dCp_weight=dCp_weight if train else 0.0,
                            dCp=out.get("dCp"),
                            m_aux=batch["m_aux"], w_aux=w_aux)

    def refresh() -> None:
        """Re-solve the enzyme intercept table from the current residuals.

        The residuals are taken with the offsets switched off, because the
        shrinkage formula wants the residual of the POOLED part. The offsets
        live on the intrinsic quantities, but each observed quantity is the
        intrinsic one plus an additive condition correction -- pKd_obs =
        pKd_int + f(T, pH) through ln Kd, and dH_obs = dH0 + dCp dT + the
        linkage terms -- so a residual measured on the observed scale is the
        same number as one measured on the intrinsic scale. No inversion of
        the physics is needed, which is the only reason a closed-form update
        is available at all.
        """
        if not model.n_enz:
            return
        model.eval()
        with torch.no_grad():
            z = torch.zeros(len(tr["enz"]))
            out = model(tr["pair_x"], tr[ckey], tr["phys"],
                        m_aux=tr["m_aux"], b_pkd=z, b_dh=z)
            r_pkd = torch.nan_to_num(tr["y_pkd"] - out["pkd"])
            r_dh = torch.nan_to_num(tr["y_dh"] - out["dh"])
            model.refresh_offsets(r_pkd, r_dh, tr["enz"],
                                  tr["m_pkd"], tr["m_dh"])
            loo["pkd"] = loo_intercepts(r_pkd, tr["enz"], model.n_enz,
                                        model.lam_enz, tr["m_pkd"])
            loo["dh"] = loo_intercepts(r_dh, tr["enz"], model.n_enz,
                                       model.lam_enz, tr["m_dh"])

    # Gap (g), first half. The closed-form table re-solves to its exact
    # optimum at every refresh while the trunk only takes gradient steps, so
    # with the refresh live from epoch 0 the offsets claim the per-enzyme
    # signal before the trunk can learn it. Section 5.3 measures the
    # consequence: the median stopping epoch collapses from 480 with the
    # effect off to 20 at lam_enz=10, and those runs have HIGHER validation
    # loss, so it is a stall and not a metric being gamed. `warmup_enz` holds
    # the table at exactly zero for the first N epochs, so the trunk sees the
    # whole residual before anything competes for it.
    #
    # Selection is suspended over the same window on purpose: an epoch chosen
    # during warm-up would restore an offsets-off model, and the arm would be
    # silently inert while still being labelled "on".
    warm = min(int(warmup_enz) if model.n_enz else 0, max(epochs - 1, 0))

    # Gap (g), second half. Every validation enzyme is in the table, while a
    # held-out enzyme's offset is exactly zero -- on `enzyme_holdout` the
    # validation set has 0 of 176 rows from the test enzyme. So a stopping
    # epoch picked on the table-fed validation loss is picked in a regime the
    # test rows are never in. "zero" scores validation with the offsets
    # switched off: it selects the trunk on the trunk alone and leaves the
    # table to the closed form, which needs no selecting because it is not
    # fitted by gradient descent.
    if enz_select not in ("table", "zero"):
        raise ValueError("enz_select must be 'table' or 'zero', got "
                         f"{enz_select!r}")
    sel_zero = bool(model.n_enz) and enz_select == "zero"
    z_va = torch.zeros(len(va["enz"]))

    best, best_state, best_ep = float("inf"), None, -1
    best_v_table = float("nan")
    for ep in range(epochs):
        if model.n_enz and ep >= warm and (ep - warm) % refresh_every == 0:
            refresh()
        model.train()
        opt.zero_grad()
        _, loss = run(tr, True, (loo["pkd"], loo["dh"]))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if ep % 10 == 0 or ep == epochs - 1:
            if ep < warm:
                continue
            model.eval()
            v_table = float("nan")
            with torch.no_grad():
                _, vl = run(va, False,
                            (z_va, z_va) if sel_zero else (None, None))
                v = float(vl)
                if sel_zero:
                    # kept only as a diagnostic: this is the number the
                    # "table" selector would have minimised instead.
                    _, vt = run(va, False)
                    v_table = float(vt)
            if v < best - 1e-6:
                best, best_ep, best_v_table = v, ep, v_table
                best_state = {k: t.detach().clone()
                              for k, t in model.state_dict().items()}
            elif ep - best_ep > patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    res = {"rung": rung, "split": split, "seed": seed,
           "val_loss": best, "best_epoch": best_ep,
           "n_params": sum(p.numel() for p in model.parameters()),
           "stoichiometry": model.stoichiometry(),
           "enz_effect": bool(model.n_enz)}
    if model.n_enz:
        # How far the intercepts actually moved, and over how many enzymes.
        # A table that stays near zero means the pooled encoder already
        # places each enzyme, and the random effect is inert; a wide one
        # means the enzyme axis carries signal the features do not.
        seen = (model.enz_n > 0)
        res["enz"] = {
            "n_enzymes": int(model.n_enz),
            "n_seen_in_train": int(seen.sum()),
            "lam_enz": model.lam_enz,
            "warmup_enz": int(warm),
            "enz_select": enz_select,
            "val_loss_table": best_v_table,
            "b_pkd_sd": float(model.b_pkd[seen].std()) if seen.sum() > 1
            else 0.0,
            "b_pkd_absmax": float(model.b_pkd.abs().max()),
            "b_dh_sd": float(model.b_dh[seen].std()) if seen.sum() > 1
            else 0.0,
            "b_dh_absmax": float(model.b_dh.abs().max()),
        }
    te_hs = _struct_mask(data, s["test"])
    with torch.no_grad():
        for name, batch in (("train", tr), ("test", te)):
            # The train block uses leave-one-out offsets, so its numbers stay
            # comparable with the test block's rather than being flattered by
            # intercepts those same rows paid for. Test rows read the table,
            # which they never touched -- and which is zero for any enzyme
            # absent from training.
            b = (loo["pkd"], loo["dh"]) if name == "train" else (None, None)
            out = model(batch["pair_x"], batch[ckey], batch["phys"],
                        m_aux=batch["m_aux"], enz=batch["enz"],
                        b_pkd=b[0], b_dh=b[1])
            p_pkd, p_dh = out["pkd"].numpy(), out["dh"].numpy()
            o_pkd, o_dh = batch["y_pkd"].numpy(), batch["y_dh"].numpy()
            k_pkd, k_dh = batch["m_pkd"].numpy(), batch["m_dh"].numpy()
            res[name] = {
                "pkd": metrics(p_pkd, o_pkd, k_pkd, st["pkd_mean"]),
                "dh": metrics(p_dh, o_dh, k_dh, st["dh_mean"]),
            }
            # The section 4.4 rule: a structural rung must be scored on the
            # structure-bearing and structure-free test rows separately, and
            # both reported. Cheap enough to always emit, so a pooled-only
            # comparison is never the one on hand.
            if name == "test" and te_hs is not None:
                for sub, sel in (("test_struct", te_hs),
                                 ("test_nostruct", ~te_hs)):
                    res[sub] = {
                        "n_rows": int(sel.sum()),
                        "pkd": metrics(p_pkd, o_pkd, k_pkd * sel,
                                       st["pkd_mean"]),
                        "dh": metrics(p_dh, o_dh, k_dh * sel, st["dh_mean"]),
                    }
        if rung in ("D_physics_learned", "E_physics_dCp", "C_physics_fixed"):
            out = model(te["pair_x"], te[ckey], te["phys"],
                        m_aux=te["m_aux"], enz=te["enz"])
            res["test"]["dCp_mean"] = float(out["dCp"].mean())
            res["test"]["dCp_sd"] = float(out["dCp"].std())
    if verbose:
        t = res["test"]
        print(f"      {rung:18s} {split:15s} seed {seed}  "
              f"pKd RMSE {t['pkd']['rmse']:.3f}  dH RMSE {t['dh']['rmse']:5.2f}"
              f"  (val {best:.4f} @ {best_ep})")
    return res


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def agg(runs: list[dict], target: str, field: str) -> tuple[float, float]:
    v = [r["test"][target][field] for r in runs if field in r["test"][target]]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), 0.0)


# Six configurations, spanning capacity and regularisation. Every rung gets the
# same grid and the same budget: the strong baseline (B) is the rung most
# likely to win on a fair comparison, so under-tuning it would be the easiest
# way to manufacture a physics result.
GRID = [
    dict(hidden=64, dropout=0.2, wd=1e-4, lr=3e-3),
    dict(hidden=64, dropout=0.4, wd=1e-3, lr=3e-3),
    dict(hidden=128, dropout=0.3, wd=1e-3, lr=1e-3),
    dict(hidden=32, dropout=0.1, wd=1e-4, lr=3e-3),
    dict(hidden=128, dropout=0.5, wd=1e-2, lr=1e-3),
    dict(hidden=32, dropout=0.3, wd=1e-3, lr=1e-2),
]


def tune(data: itc_data.ITCData, rung: str, split: str, epochs: int,
         seed: int = 0, lam_grid: list[float] | None = None, **fixed) -> dict:
    """Pick a configuration by VALIDATION loss only.

    Validation rows come from the training conditions (itc_data._carve_val), so
    nothing here sees the held-out temperature, pH or buffer. Test metrics are
    never consulted.

    `fixed` carries settings that are not part of the search -- the enzyme
    random effect among them -- so they are identical across every candidate
    and the comparison stays a comparison of capacity and regularisation.

    `lam_grid` moves `lam_enz` INTO the search, as the cross product with
    GRID. That is the honest way to pick it: section 5.4 read lam_enz=30 off a
    table of test scores, which is selection on the test set. It also puts a
    real question to the tuner -- the validation rows of the enzyme splits
    contain almost none of the held-out enzyme (0 of 176 on
    `enzyme_holdout`), so whether validation loss can find a penalty that
    transfers to an unmeasured enzyme is exactly what is in doubt. Note that
    it widens the on arm's search to 18 candidates against the off arm's 6;
    run the on arm at a fixed lam_enz as well if the asymmetry matters, which
    it does whenever the comparison is the point.
    """
    if lam_grid:
        rest = {k: v for k, v in fixed.items() if k != "lam_enz"}
        cands = [(dict(cfg, lam_enz=float(lam)), rest)
                 for cfg in GRID for lam in lam_grid]
    else:
        cands = [(dict(cfg), fixed) for cfg in GRID]
    best, best_cfg = float("inf"), cands[0][0]
    for cfg, rest in cands:
        r = train_one(data, rung, split, seed, epochs=epochs, **cfg, **rest)
        if r["val_loss"] < best:
            best, best_cfg = r["val_loss"], cfg
    return dict(best_cfg, val_loss=best)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None,
                    help="parquet to train on. Default plbd_itc.parquet is "
                         "ITC-only with ZERO auxiliary rows, which leaves "
                         "the technique-offset and inverse-variance "
                         "machinery unexercised; pass "
                         "data/processed/plbd_merged.parquet for the 8,966 "
                         "TSA rows, or plbd_merged_struct.parquet with "
                         "--struct.")
    ap.add_argument("--struct", action="store_true",
                    help="append the per-pair structural block to pair_x "
                         "(needs plbd_merged_struct.parquet)")
    ap.add_argument("--rungs", nargs="*", default=list(RUNGS))
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=1500)
    ap.add_argument("--no-tune", action="store_true")
    ap.add_argument("--config-from", type=Path, default=None,
                    help="reuse the per-(split|rung) hyperparameters from an "
                         "earlier ladder JSON instead of re-tuning. This is "
                         "how two ladders are made comparable: the only "
                         "variable left is the data. Configs were chosen by "
                         "validation loss on THAT run's table, which is a "
                         "stated limitation, not a hidden one. Falls back to "
                         "tuning for any (split|rung) the file lacks.")
    ap.add_argument("--enz-effect", action="store_true",
                    help="add the per-enzyme random intercept on the "
                         "intrinsic affinity and enthalpy (framework "
                         "components 3 and 4). Closed-form partial pooling, "
                         "refit from residuals during training, zero for any "
                         "enzyme with no training rows -- so a held-out "
                         "enzyme gets the pooled prediction and needs no "
                         "fine-tuning to be served.")
    ap.add_argument("--lam-enz", type=float, default=10.0,
                    help="prior precision for that intercept. Large shrinks "
                         "toward the pooled fit; the shrinkage already scales "
                         "with each enzyme's row count on its own.")
    ap.add_argument("--warmup-enz", type=int, default=300,
                    help="hold the enzyme intercept table at exactly zero "
                         "for this many epochs before the first refresh, and "
                         "do not let the stopping epoch be chosen inside that "
                         "window. Fixes gap (g): with the refresh live from "
                         "epoch 0 the closed-form table re-solves instantly "
                         "while the trunk only takes gradient steps, so the "
                         "offsets take the per-enzyme signal and training "
                         "stalls. Section 5.4 measures it; pass 0 together "
                         "with --enz-select table to reproduce the sections "
                         "5.2 and 5.3 runs, which used the broken path.")
    ap.add_argument("--enz-select", choices=("table", "zero"), default="zero",
                    help="which validation loss picks the stopping epoch. "
                         "'table' reads the enzyme intercepts, which is what "
                         "sections 5.2 and 5.3 did and is measured in the "
                         "wrong regime -- the validation enzymes are all in "
                         "the table and the held-out enzyme's offset is zero. "
                         "'zero' scores validation with the offsets switched "
                         "off, selecting the trunk on its own.")
    ap.add_argument("--tune-lam-enz", type=float, nargs="*", default=None,
                    help="search lam_enz on validation loss instead of "
                         "fixing it, as the cross product with GRID. Only "
                         "meaningful with --enz-effect, and it widens this "
                         "arm's selection budget, so an arm meant to be "
                         "compared against the effect-off arm should use a "
                         "fixed --lam-enz instead.")
    ap.add_argument("--select-lam-loeo", type=float, nargs="*",
                    default=None,
                    help="choose lam_enz by leave-one-enzyme-out over donor "
                         "enzymes instead of by validation loss (framework "
                         "section 5.7, the recommended protocol). Each "
                         "candidate is trained on cells that hold out the "
                         "real target AND a donor, scored on the donor "
                         "alone, and averaged -- so no test label is read. "
                         "Measured at 5 of 6 real cells against validation "
                         "loss's 4 of 6, with a mean miss of +0.009 pKd "
                         "against +0.015. Costs donors x candidates fits per "
                         "(regime, rung), cached across the two carvings of "
                         "a regime and across seeds. Only applies to the "
                         "enzyme splits; any other split keeps --lam-enz.")
    ap.add_argument("--loeo-donors", nargs="*", default=list(loeo.DONORS),
                    help="donor enzymes for --select-lam-loeo. The default "
                         "five are the carbonic anhydrases with enough ITC "
                         "rows to stand in for the target; fewer is cheaper "
                         "and noisier.")
    ap.add_argument("--loeo-seed", type=int, default=0,
                    help="seed for the selection fits, as tune() uses 0.")
    ap.add_argument("--loeo-plain", action="store_true",
                    help="build the donor cells WITHOUT carving a third "
                         "enzyme into validation, reproducing section 5.7's "
                         "plain arm. Measured worse -- 3 of 6 real cells -- "
                         "because a donor cell that chooses its stopping "
                         "epoch in the wrong regime inherits that error. "
                         "Here to reproduce the comparison, not to use.")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "itc_ladder.json")
    args = ap.parse_args()

    print("Loading PLBD ITC data")
    data = itc_data.load(args.data, verbose=True, with_struct=args.struct)

    reuse: dict = {}
    if args.config_from:
        prev = json.loads(args.config_from.read_text(encoding="utf-8"))
        reuse = prev.get("chosen_config", {})
        print(f"  reusing {len(reuse)} configurations from "
              f"{args.config_from} (built on {prev.get('n_rows')} rows, "
              f"with_struct={prev.get('with_struct', False)})")
    splits = args.splits or list(data.splits)
    # Not part of the hyperparameter search: identical for every candidate
    # configuration and every seed, so the ladder stays comparable.
    fixed = {"enz_effect": args.enz_effect, "lam_enz": args.lam_enz,
             "warmup_enz": args.warmup_enz, "enz_select": args.enz_select}
    lam_grid = list(args.tune_lam_enz) if (args.tune_lam_enz
                                           and args.enz_effect) else None
    loeo_lams = (list(args.select_lam_loeo)
                 if (args.select_lam_loeo and args.enz_effect) else None)
    if lam_grid and loeo_lams:
        raise SystemExit("--tune-lam-enz and --select-lam-loeo both choose "
                         "lam_enz; pass one. Section 5.7 recommends "
                         "--select-lam-loeo with --no-tune.")
    if args.select_lam_loeo and not args.enz_effect:
        print("  --select-lam-loeo ignored: there is no lam_enz to choose "
              "without --enz-effect")
    if loeo_lams:
        n_fits = len(args.loeo_donors) * len(loeo_lams)
        print(f"  lam_enz chosen by leave-one-enzyme-out over {loeo_lams}, "
              f"{len(args.loeo_donors)} donors "
              f"({'plain' if args.loeo_plain else 'carved'} cells, "
              f"{n_fits} fits per regime and rung)")
        if not args.no_tune and not args.config_from:
            print("  NOTE section 5.5 measured that tuning the "
                  "configuration makes every zero-shot rung worse on these "
                  "splits; --no-tune is the recommended pairing")
    if lam_grid:
        # it is chosen per (split, rung) instead, and lands in chosen_config
        fixed.pop("lam_enz")
        print(f"  lam_enz searched on validation loss over {lam_grid} "
              f"({len(GRID) * len(lam_grid)} candidates per split and rung)")
    if args.enz_effect:
        _, n_enz_all = enz_codes(data)
        print(f"  enzyme random effect ON: {n_enz_all} enzymes, "
              f"lam_enz={'searched' if lam_grid else format(args.lam_enz, 'g')}"
              f", warmup={args.warmup_enz} epochs, "
              f"stopping epoch selected on the {args.enz_select} "
              f"validation loss")

    all_runs: list[dict] = []
    chosen: dict = {}
    loeo_sel: dict = {}
    t0 = time.time()

    def loeo_lam(split: str, rung: str) -> float | None:
        """The leave-one-enzyme-out penalty for this cell, or None.

        Cached on (regime, rung): the choice depends on which regime the
        split is in and not on which of its two carvings is being run, so
        `enzyme_holdout` and `enzyme_holdout_ve` share one selection and
        one bill. Selection fits run at GRID[0] and the selection seed,
        which is what section 5.7 measured.
        """
        regime = loeo.regime_of(split)
        if regime is None:
            print(f"    lam_enz: {split} holds out no enzyme, so "
                  f"leave-one-enzyme-out has nothing to average; keeping "
                  f"--lam-enz {args.lam_enz:g}")
            return None
        ck = (regime, rung)
        if ck not in loeo_sel:
            def fit(sp, lam):
                return train_one(data, rung, sp, args.loeo_seed,
                                 epochs=args.epochs, **GRID[0],
                                 enz_effect=True, lam_enz=lam,
                                 warmup_enz=args.warmup_enz,
                                 enz_select=args.enz_select)
            loeo_sel[ck] = loeo.select_lam(
                data, rung, regime, loeo_lams, fit, seed=args.loeo_seed,
                donors=tuple(args.loeo_donors),
                carved=not args.loeo_plain, verbose=True)
        return loeo_sel[ck]["lam_enz"]
    for split in splits:
        print(f"\n=== {split} "
              f"(test {int(data.splits[split]['test'].sum())} rows) ===")
        for rung in args.rungs:
            key = f"{split}|{rung}"
            cell = dict(fixed)
            if loeo_lams:
                lam = loeo_lam(split, rung)
                if lam is not None:
                    cell["lam_enz"] = lam
            if args.config_from and key in reuse:
                cfg = dict(reuse[key])
                print(f"    reused {rung:18s} -> "
                      + " ".join(f"{k}={v}" for k, v in cfg.items()
                                 if k != "val_loss"))
            elif args.no_tune:
                cfg = dict(GRID[0])
            else:
                cfg = tune(data, rung, split, args.epochs,
                           lam_grid=lam_grid, **cell)
                print(f"    tuned {rung:18s} -> "
                      + " ".join(f"{k}={v}" for k, v in cfg.items()
                                 if k != "val_loss"))
            chosen[f"{split}|{rung}"] = cfg
            kw = {k: v for k, v in cfg.items() if k != "val_loss"}
            runs = [train_one(data, rung, split, sd, epochs=args.epochs,
                              verbose=True, **kw, **cell)
                    for sd in args.seeds]
            all_runs += runs
            pm, ps = agg(runs, "pkd", "rmse")
            hm, hs = agg(runs, "dh", "rmse")
            sk, _ = agg(runs, "pkd", "skill_vs_train_mean")
            print(f"    -> {rung:18s} pKd RMSE {pm:.3f} +/- {ps:.3f}   "
                  f"dH RMSE {hm:5.2f} +/- {hs:4.2f}   "
                  f"pKd skill vs const {sk:+.3f}")

    # Provenance. Without these three fields two ladder JSONs are not
    # comparable and nothing in the file says why: the table decides whether
    # auxiliary rows exist at all, and --struct changes the feature width.
    out = {"runs": all_runs, "chosen_config": chosen,
           "data_path": str(args.data) if args.data
                        else "data/processed/plbd_itc.parquet (default)",
           "with_struct": bool(args.struct),
           "enz_effect": bool(args.enz_effect),
           "lam_enz": (None if (lam_grid or loeo_lams)
                       else (args.lam_enz if args.enz_effect else None)),
           "lam_enz_grid": lam_grid,
           # section 5.7's protocol: the candidates, the donors, the cells,
           # and the full per-donor table, so a chosen penalty can be
           # audited without rerunning the 15 fits that chose it
           "lam_enz_loeo": loeo_lams,
           "lam_enz_loeo_donors": (list(args.loeo_donors) if loeo_lams
                                   else None),
           "lam_enz_loeo_carved": (not args.loeo_plain) if loeo_lams else None,
           "lam_enz_loeo_seed": args.loeo_seed if loeo_lams else None,
           "lam_enz_loeo_selection": ({f"{r}|{g}": v
                                       for (r, g), v in loeo_sel.items()}
                                      or None),
           "warmup_enz": args.warmup_enz if args.enz_effect else None,
           "enz_select": args.enz_select if args.enz_effect else None,
           "config_from": str(args.config_from) if args.config_from else None,
           "struct_cols": list(data.struct_cols),
           "n_features": int(data.pair_x.shape[1]),
           "n_aux_rows": int(data.m_aux.sum()),
           # The leave-one-enzyme-out donor cells are registered on `data`
           # during selection, but they are scaffolding rather than splits
           # of this experiment: they differ by regime, so leaving them in
           # here makes the two parts of one ladder compare unequal and
           # `merge_ladders` refuses them. Their shapes are recorded per
           # donor under lam_enz_loeo_selection instead, so nothing is lost.
           "stats_by_split": {k: v for k, v in data.stats_by_split.items()
                              if not k.startswith(loeo.PREFIX)},
           "n_rows": data.n,
           "splits": {k: {kk: int(vv.sum()) for kk, vv in v.items()}
                      for k, v in data.splits.items()
                      if not k.startswith(loeo.PREFIX)},
           "straddling_pairs": itc_data.split_integrity(
               data.df, {k: v for k, v in data.splits.items()
                         if not k.startswith(loeo.PREFIX)}),
           "seconds": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}  ({out['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
