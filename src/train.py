"""Train and evaluate the uncertainty ablation ladder.

The claims being tested, after Phase 0 retired the thermodynamic ones:

  1. the predicted sigma is CALIBRATED  (coverage ~ nominal, low ECE)
  2. the predicted sigma RANKS ERRORS   (spearman(sigma, |err|) > 0)
  3. handling censoring properly beats the two usual shortcuts
  4. RMSE in the most-confident quartile is materially better than overall,
     which is the useful form of CatPred's "filter to the low-uncertainty
     quartile and R^2 rises 0.639 -> 0.78" observation

The ladder:

  A  MSE, no conditions, no sigma            baseline
  B  A + (T, pH) as input features           naive conditioning
  C  B + heteroscedastic sigma (Gaussian NLL)  the contribution
  D  C + censored Tobit likelihood           uses the 13% censored rows
  E  D + Dixon-Webb pH layer                 the surviving physics

Censoring is handled three ways for comparison, since this is where the
shortcuts bite: `drop` discards 13% of the data, `naive` treats a bound as an
exact measurement, and `tobit` uses the correct likelihood.

Usage:
    python -I src/train.py data/processed/ki_splits.parquet --max-rows 200000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import calibration as C  # noqa: E402
from features import build_tables, load_protein_embeddings  # noqa: E402
from losses import tobit_nll  # noqa: E402
from model import KiModel, count_params  # noqa: E402

LADDER = {
    "A": dict(use_conditions=False, heteroscedastic=False, use_pH_layer=False,
              censoring="naive"),
    "B": dict(use_conditions=True, heteroscedastic=False, use_pH_layer=False,
              censoring="naive"),
    "C": dict(use_conditions=True, heteroscedastic=True, use_pH_layer=False,
              censoring="naive"),
    "D": dict(use_conditions=True, heteroscedastic=True, use_pH_layer=False,
              censoring="tobit"),
    "E": dict(use_conditions=True, heteroscedastic=True, use_pH_layer=True,
              censoring="tobit"),
}


def collapse_propagated(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One row per (pair, T, pH) for value-propagated pairs.

    46% of multi-publication pairs report an identical pKi under two DOIs
    (PHASE0B_FINDINGS §11). Keeping both duplicates up-weights that pair and
    teaches the sigma head that it is noiseless, which is an artefact of
    citation, not a measurement.
    """
    if "value_propagated" not in df:
        return df, 0
    prop = df["value_propagated"].fillna(False).astype(bool)
    keep = ~prop | ~df.duplicated(subset=["pair_id", "T_K", "pH", "pKi"],
                                  keep="first")
    return df[keep].copy(), int((~keep).sum())


class Batcher:
    def __init__(self, df, seq_tab, seq_idx, lig_tab, lig_idx, device="cpu"):
        self.p_rows = df["sequence"].map(seq_idx).to_numpy()
        self.l_rows = df["smiles"].map(lig_idx).to_numpy()
        self.seq_tab, self.lig_tab = seq_tab, lig_tab
        self.y = df["pKi"].to_numpy(np.float32)
        self.T = df["T_K"].to_numpy(np.float32)
        self.pH = df["pH"].to_numpy(np.float32)
        self.pH_obs = df["pH_observed"].to_numpy(bool)
        self.cdir = (df["censor_dir"].to_numpy(np.int64)
                     if "censor_dir" in df else np.zeros(len(df), np.int64))
        # Enzyme key for component 3. The ISOZYME label is used where the
        # mapping supplied one, because that is the unit the cold-isozyme
        # split holds out: keying on raw sequence would let a second construct
        # of the held-out isozyme keep a non-zero offset, and the whole point
        # of the closed form is that an unmeasured enzyme gets exactly 0.
        # Unmapped rows fall back to their own sequence, each its own level.
        if "isozyme" in df:
            key = df["isozyme"].where(df["isozyme"].notna(),
                                      "seq:" + df["sequence"].astype(str))
        else:
            key = df["sequence"].astype(str)
        self.enz_levels = sorted(key.unique())
        lut = {k: i for i, k in enumerate(self.enz_levels)}
        self.enz = key.map(lut).to_numpy(np.int64)
        self.n_enz = len(self.enz_levels)
        # written by the driver each epoch with leave-one-out offsets; zeros
        # mean "no offset", which is what the warm-up phase wants
        self.enz_off = np.zeros(len(self.y), np.float32)
        self.device = device

    def __len__(self):
        return len(self.y)

    def batch(self, idx):
        p = torch.from_numpy(self.seq_tab[self.p_rows[idx]])
        l = torch.from_numpy(self.lig_tab[self.l_rows[idx]].astype(np.float32))
        return (p, l,
                torch.from_numpy(self.T[idx]),
                torch.from_numpy(self.pH[idx]),
                torch.from_numpy(self.pH_obs[idx]),
                torch.from_numpy(self.y[idx]),
                torch.from_numpy(self.cdir[idx]),
                torch.from_numpy(self.enz[idx]),
                torch.from_numpy(self.enz_off[idx]))


def warmup_loss(out, y, cdir):
    """Censored MSE — stage 1, with the variance head frozen.

    Joint mean/variance training on a censored likelihood collapses: the
    censored term -log Phi(z) SATURATES at log 2 as sigma grows, where a
    Gaussian density keeps paying log sigma. With 13% of rows being
    "inactive at 10 uM" (pKi ~ 5) against a population mean of 7.16, the
    cheapest early move is to inflate sigma rather than learn that inactives
    are weak. Observed directly: model D drove sigma to 7.389 = exp(2), the
    log_var clamp ceiling, giving 100% coverage and R^2 = -0.10.

    This stage removes the escape hatch. A censored row is penalised only when
    the prediction is on the wrong side of its bound, which is the information
    the bound actually carries, and no variance is involved.
    """
    r = out["pKi"] - y
    return torch.where(
        cdir == 0, r**2,
        torch.where(cdir < 0, F.relu(r) ** 2, F.relu(-r) ** 2),
    ).mean()


def loss_fn(out, y, cdir, cfg):
    if not cfg["heteroscedastic"]:
        if cfg["censoring"] == "drop":
            m = cdir == 0
            return F.mse_loss(out["pKi"][m], y[m]) if m.any() else out["pKi"].sum() * 0
        return F.mse_loss(out["pKi"], y)
    if cfg["censoring"] == "tobit":
        return tobit_nll(out["pKi"], y, out["log_var"], cdir).mean()
    if cfg["censoring"] == "drop":
        m = cdir == 0
        if not m.any():
            return out["pKi"].sum() * 0
        return tobit_nll(out["pKi"][m], y[m], out["log_var"][m],
                         torch.zeros_like(cdir[m])).mean()
    return tobit_nll(out["pKi"], y, out["log_var"],
                     torch.zeros_like(cdir)).mean()


def run_epoch(model, b, rows, cfg, opt=None, bs=2048, rng=None, warmup=False,
              enz_mode="off"):
    """enz_mode: "off" no offset, "loo" per-row leave-one-out (training),
    "table" the solved table (validation and test)."""
    train = opt is not None
    model.train(train)
    order = rng.permutation(rows) if train else rows
    tot, n = 0.0, 0
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        p, l, T, pH, pHo, y, cd, ez, eoff = b.batch(idx)
        kw = {}
        if enz_mode == "loo":
            kw["enz_offset"] = eoff
        elif enz_mode == "table":
            kw["enz"] = ez
        with torch.set_grad_enabled(train):
            out = model(p, l, T, pH, pHo, **kw)
            loss = warmup_loss(out, y, cd) if warmup else loss_fn(out, y, cd, cfg)
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        tot += float(loss.detach()) * len(idx)
        n += len(idx)
    return tot / max(n, 1)


@torch.no_grad()
def pooled_residuals(model, b, rows, bs=4096):
    """y - f(x) with the offsets OFF, which is what the closed form needs.

    Feeding it residuals that already contain the offsets makes the solve
    compound them instead of converging.
    """
    model.eval()
    out = np.zeros(len(rows), np.float32)
    for s in range(0, len(rows), bs):
        idx = rows[s:s + bs]
        p, l, T, pH, pHo, y, _, _, _ = b.batch(idx)
        pred = model(p, l, T, pH, pHo)["pKi"]
        out[s:s + len(idx)] = (y - pred).numpy()
    return out


@torch.no_grad()
def predict(model, b, rows, bs=4096, enz_mode="off"):
    model.eval()
    mu, sd = [], []
    for s in range(0, len(rows), bs):
        idx = rows[s:s + bs]
        p, l, T, pH, pHo, _, _, ez, _ = b.batch(idx)
        kw = {"enz": ez} if enz_mode == "table" else {}
        out = model(p, l, T, pH, pHo, **kw)
        mu.append(out["pKi"].numpy())
        sd.append(torch.exp(0.5 * out["log_var"]).numpy())
    return np.concatenate(mu), np.concatenate(sd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?",
                    default=ROOT / "data" / "processed" / "ki_splits.parquet")
    ap.add_argument("--split", default="split_random",
                    help="split_random | split_cold_target | split_scaffold")
    ap.add_argument("--max-rows", type=int, default=200_000)
    ap.add_argument("--protein-emb", type=Path, default=None,
                    help="directory of cached pLM protein embeddings written "
                         "by src/encoders.py (e.g. embeddings/esm2_35M). "
                         "Omit to use the handcrafted descriptors in "
                         "features.py. KI_DATA_SURVEY section 12.5 measured "
                         "those descriptors carrying no biochemical signal "
                         "-- permuting them across sequences costs 0.0004 "
                         "RMSE -- so this flag is the fix for that, not a "
                         "tuning knob.")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=4,
                    help="epochs of censored-MSE with the variance head frozen "
                         "before switching to the full likelihood")
    # Measured best of four configurations (PHASE0B_FINDINGS §15): joint
    # stage 2 with early stopping. Freezing the mean in stage 2 loses on every
    # metric, with or without a dedicated variance trunk - it was tried twice.
    ap.add_argument("--stage2-joint", dest="stage2_sigma_only",
                    action="store_false", default=False,
                    help="train everything in stage 2 and rely on early "
                         "stopping (default; measured best)")
    ap.add_argument("--stage2-sigma-only", dest="stage2_sigma_only",
                    action="store_true",
                    help="freeze the mean in stage 2 and train only the sigma "
                         "path (worse on every metric; for comparison only)")
    ap.add_argument("--models", default="A,B,C,D,E")
    ap.add_argument("--enz-effect", action="store_true",
                    help="add the per-enzyme random intercept (component 3)")
    ap.add_argument("--lam-enz", type=float, default=30.0,
                    help="shrinkage penalty for the enzyme intercept")
    ap.add_argument("--warmup-enz", type=int, default=3,
                    help="epochs to train the trunk before the offsets switch "
                         "on; solving them against an untrained trunk fits the "
                         "offsets to the trunk's initial error, not to real "
                         "between-enzyme differences")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ladder.json")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/splits.py first.",
              file=sys.stderr)
        return 2

    df = pd.read_parquet(args.path)
    df, dropped = collapse_propagated(df)
    print(f"  rows {len(df):,} after collapsing {dropped:,} propagated duplicates")

    df = df[df[args.split].notna()].copy()
    if args.max_rows and len(df) > args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
        print(f"  subsampled to {len(df):,} rows for the ladder")
    else:
        df = df.reset_index(drop=True)

    seq_tab, seq_idx, lig_tab, lig_idx = build_tables(df["sequence"], df["smiles"])
    if args.protein_emb:
        seq_tab, seq_idx = load_protein_embeddings(args.protein_emb,
                                                   df["sequence"])
        mu_p, sd_p = seq_tab.mean(0), seq_tab.std(0)
        sd_p[sd_p < 1e-8] = 1.0
        seq_tab = (seq_tab - mu_p) / sd_p
    print(f"  protein table {seq_tab.shape}   ligand table {lig_tab.shape} "
          f"({lig_tab.nbytes / 1e6:.0f} MB)")

    b = Batcher(df, seq_tab, seq_idx, lig_tab, lig_idx)
    split = df[args.split].to_numpy()
    tr = np.flatnonzero(split == "train")
    va = np.flatnonzero(split == "val")
    te = np.flatnonzero(split == "test")
    if len(va) == 0:
        va = te
    print(f"  train {len(tr):,}  val {len(va):,}  test {len(te):,}")
    print(f"  censored in train: "
          f"{(b.cdir[tr] != 0).mean():.2%}   pH observed: {b.pH_obs[tr].mean():.2%}")

    report = {"config": {k: str(v) for k, v in vars(args).items()},
              "n_rows": int(len(df)), "models": {}}

    for name in args.models.split(","):
        name = name.strip()
        cfg = LADDER[name]
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        model = KiModel(seq_tab.shape[1], lig_tab.shape[1],
                        use_conditions=cfg["use_conditions"],
                        heteroscedastic=cfg["heteroscedastic"],
                        use_pH_layer=cfg["use_pH_layer"],
                        n_enz=b.n_enz if args.enz_effect else 0,
                        lam_enz=args.lam_enz)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        print(f"\n=== model {name}  {cfg}  ({count_params(model):,} params) ===",
              flush=True)
        # Stage 1 freezes the variance head so the mean is learned first; the
        # two-stage ramp the plan prescribes, for the reason warmup_loss
        # documents. Homoscedastic models need no warm-up.
        n_warm = args.warmup if cfg["heteroscedastic"] else 0
        if n_warm and model.head_logvar is not None:
            for p_ in model.variance_parameters():
                p_.requires_grad_(False)

        best, best_state, t0 = float("inf"), None, time.time()
        for ep in range(args.epochs):
            warm = ep < n_warm
            if n_warm and ep == n_warm and model.head_logvar is not None:
                # Stage 2: the mean is trained, so train only the sigma path -
                # its own small trunk plus head, not a bare linear readout.
                # Three configurations were measured (PHASE0B_FINDINGS §14-15):
                # joint-from-scratch collapses sigma to the clamp ceiling;
                # joint stage 2 overfits within two epochs; a LINEAR sigma head
                # on the frozen mean trunk cannot express input-dependent
                # variance at all (sigma span 1.17x, rho 0.03, not monotone).
                # A dedicated sigma trunk has capacity without touching the
                # mean.
                if args.stage2_sigma_only:
                    for p_ in model.parameters():
                        p_.requires_grad_(False)
                for p_ in model.variance_parameters():
                    p_.requires_grad_(True)
                best = float("inf")  # stage-2 losses are not comparable
                n_tr = sum(p_.numel() for p_ in model.parameters()
                           if p_.requires_grad)
                print(f"    -- stage 2: full likelihood, {n_tr:,} trainable "
                      f"parameters --", flush=True)
            # Component 3, one half-step of coordinate descent per epoch:
            # residuals from the pooled model, solve the offsets, then train
            # the trunk against leave-one-out offsets held fixed.
            enz_on = args.enz_effect and ep >= args.warmup_enz
            if enz_on:
                r = pooled_residuals(model, b, tr)
                rt = torch.from_numpy(r)
                et = torch.from_numpy(b.enz[tr])
                model.refresh_offsets(rt, et)
                b.enz_off[:] = 0.0
                b.enz_off[tr] = model.loo_offsets(rt, et).numpy()
            trl = run_epoch(model, b, tr, cfg, opt, rng=rng, warmup=warm,
                            enz_mode="loo" if enz_on else "off")
            val = run_epoch(model, b, va, cfg, None, warmup=warm,
                            enz_mode="table" if enz_on else "off")
            flag = ""
            # With --enz-effect the model only IS the enzyme-effect model from
            # epoch warmup_enz onward, so earlier epochs are not candidates.
            # Without this guard the arm silently degenerates: if validation
            # happens to be lowest at epoch 0, best_state holds a pre-offset
            # model, every lam_enz returns the identical score, and the
            # comparison measures the warm-up rather than the treatment.
            selectable = (not args.enz_effect) or ep >= args.warmup_enz
            if val < best and selectable:
                best, flag = val, "  *"
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            sched.step()
            tag = ""
            if enz_on:
                es = model.enz_summary()
                tag = (f"  b_sd {es['b_sd']:.3f} seen {es['n_seen_in_train']}"
                       f"/{es['n_enz']}")
            print(f"    epoch {ep:2d}{' [warm]' if warm else '       '}  "
                  f"train {trl:8.4f}  val {val:8.4f}{flag}{tag}", flush=True)
        if best_state:
            model.load_state_dict(best_state)

        mu, sd = predict(model, b, te,
                         enz_mode="table" if args.enz_effect else "off")
        rep = C.report(mu, b.y[te], sd)
        rep["enz"] = model.enz_summary()
        # the early-stopping criterion, recorded so lam_enz can be chosen
        # across runs without reading a test score
        rep["val_loss"] = float(best)
        rep["lam_enz"] = float(args.lam_enz) if args.enz_effect else None
        rep["train_seconds"] = round(time.time() - t0, 1)
        rep["protein_features"] = (str(args.protein_emb) if args.protein_emb
                                   else "handcrafted")
        rep["protein_dim"] = int(seq_tab.shape[1])
        rep["censoring"] = cfg["censoring"]
        rep["heteroscedastic"] = cfg["heteroscedastic"]
        report["models"][name] = rep
        print(C.format_report(rep))

    # ---------------- summary table ------------------------------------
    print("\n" + "=" * 92)
    print(f"LADDER on {args.split}   (noise floor sigma ~ 0.44-0.51 pKi)")
    print("=" * 92)
    print(f"{'model':<7}{'RMSE':>8}{'R^2':>8}{'<1log':>8}{'NLL':>9}"
          f"{'cov90':>8}{'ECE':>8}{'sharp':>8}{'sp(sd,err)':>12}{'mono':>7}")
    print("-" * 92)
    for k, r in report["models"].items():
        print(f"{k:<7}{r['rmse']:>8.4f}{r['r2']:>8.4f}"
              f"{r['frac_within_1_log']:>8.1%}{r['nll']:>9.4f}"
              f"{r['coverage_90']:>8.1%}{r['ece']:>8.4f}{r['sharpness']:>8.4f}"
              f"{r['spearman_sigma_error']:>12.4f}"
              f"{str(r['rmse_monotone_in_sigma']):>7}")
    print("-" * 92)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
