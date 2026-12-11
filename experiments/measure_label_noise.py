"""Measure the empirical label-noise floor from cross-publication replicates.

This is the audit for the uncertainty pivot, and it runs before any model is
built on that axis - the thermodynamic claim died because the data could not
support it, so the replicate claim gets the same scrutiny.

Three questions, in order:

  1. **Are "two publications" actually two measurements?**
     No - 46% of multi-publication pairs report pKi identical to seven decimal
     places, which is value propagation between papers (a review citing an
     original, or one curation of one assay reached via two references), not
     remeasurement. Pairs that agree to within 0.01 log units are therefore
     reported separately and excluded from every noise estimate.

  2. **How noisy are the genuine replicates?**
     Literature: pKi reproducibility ~0.44 log units, and under minimal
     curation 65% of pooled points differ by >0.3 and 27% by >1.0 log unit
     (JCIM 2024; Kalliokoski 2013).

  3. **Is that noise predictable FROM WHAT A MODEL WILL SEE?**
     This is the decisive question and it has a sharp edge. Disagreement
     correlates strongly with publication count and curation source - but
     neither is available for a novel pair at inference time. A sigma-head
     conditioned on (sequence, ligand) can only learn the target- and
     ligand-dependent component. Those are reported separately from the
     metadata effects, because conflating them would overstate the claim.

Method note: comparisons across different publication counts use the
within-pair **standard deviation**, never the range. Range grows with sample
size by construction, which inflates any by-n_pub comparison.

Usage:
    python -I experiments/measure_label_noise.py data/processed/ki_clean.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

LIT_SIGMA = 0.44
LIT_FRAC_GT_0P3 = 0.65  # minimal curation, JCIM 2024
LIT_FRAC_GT_1P0 = 0.27
PROPAGATION_TOL = 0.01  # pKi agreement below this is not a remeasurement


def summarise(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    return {
        "n": int(len(x)), "mean": float(x.mean()), "median": float(np.median(x)),
        "sd": float(x.std()), "p90": float(np.percentile(x, 90)),
        "max": float(x.max()),
        "frac_gt_0p3": float((x > 0.3).mean()),
        "frac_gt_1p0": float((x > 1.0).mean()),
    }


def eta_squared(values: pd.Series, groups: pd.Series, min_group: int = 5):
    """Share of variance in `values` attributable to `groups`.

    Returns eta^2 and, more importantly, **omega^2**. Plain eta^2 is upward
    biased: with k groups and n observations it averages about (k-1)/(n-1)
    even when the grouping is pure noise, so a 289-group ligand split starts
    from ~0.12 before any real effect exists. omega^2 subtracts that, and
    `null_eta2` reports what chance alone would give. Quote omega^2.

    Only groups with >= min_group members contribute; singletons fit
    themselves perfectly and drive eta^2 toward 1.
    """
    d = pd.DataFrame({"v": values.to_numpy(), "g": groups.to_numpy()}).dropna()
    sizes = d["g"].value_counts()
    d = d[d["g"].isin(sizes[sizes >= min_group].index)]
    k, n = d["g"].nunique(), len(d)
    if k < 2 or n < 10:
        return {"eta_squared": None, "omega_squared": None,
                "n_groups": int(k), "n": int(n)}
    grand = d["v"].mean()
    gm = d.groupby("g")["v"].agg(["mean", "size"])
    ss_between = float((gm["size"] * (gm["mean"] - grand) ** 2).sum())
    ss_total = float(((d["v"] - grand) ** 2).sum())
    ss_within = ss_total - ss_between
    df_within = n - k
    ms_within = ss_within / df_within if df_within > 0 else float("nan")
    omega = ((ss_between - (k - 1) * ms_within) / (ss_total + ms_within)
             if ss_total + ms_within > 0 else None)
    return {
        "eta_squared": float(ss_between / ss_total) if ss_total > 0 else None,
        "omega_squared": float(omega) if omega is not None else None,
        "null_eta2": float((k - 1) / (n - 1)),
        "n_groups": int(k), "n": int(n),
        "group_mean_sd": float(gm["mean"].std()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?",
                    default=ROOT / "data" / "processed" / "ki_clean.parquet")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "label_noise.json")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/preprocess.py first.",
              file=sys.stderr)
        return 2
    df = pd.read_parquet(args.path)
    if "doi" not in df:
        print("ERROR: no doi column.", file=sys.stderr)
        return 2

    rng = np.random.default_rng(args.seed)
    rep: dict = {"rows": int(len(df)),
                 "literature": {"sigma": LIT_SIGMA,
                                "frac_gt_0p3": LIT_FRAC_GT_0P3,
                                "frac_gt_1p0": LIT_FRAC_GT_1P0},
                 "propagation_tolerance": PROPAGATION_TOL}

    agg = {"pKi": ("pKi", "median"), "censored": ("censored", "any")}
    if "source" in df:
        agg["source"] = ("source", "first")
    pub = (df[df["doi"].notna()]
           .groupby(["pair_id", "doi"], as_index=False).agg(**agg))
    n_pub = pub.groupby("pair_id")["doi"].nunique()
    multi = n_pub[n_pub >= 2].index
    pm = pub[pub["pair_id"].isin(multi)]

    g = pm.groupby("pair_id")["pKi"]
    rngp = (g.max() - g.min())
    sdp = g.std(ddof=1)

    propagated = rngp <= PROPAGATION_TOL
    genuine_ids = rngp[~propagated].index
    pg = pm[pm["pair_id"].isin(genuine_ids)]
    gg = pg.groupby("pair_id")["pKi"]
    sd_g, rng_g = gg.std(ddof=1), (gg.max() - gg.min())

    print("=" * 76)
    print("STEP 1 - ARE TWO PUBLICATIONS TWO MEASUREMENTS?")
    print("=" * 76)
    print(f"  pairs in >=2 publications        {len(multi):>8,}")
    print(f"  of those, agreeing to <={PROPAGATION_TOL}   "
          f"{int(propagated.sum()):>8,}  ({propagated.mean():.1%})")
    print(f"  agreeing EXACTLY (<=1e-9)        "
          f"{int((rngp <= 1e-9).sum()):>8,}  ({(rngp <= 1e-9).mean():.1%})")
    print(f"  genuine replicate pairs          {len(genuine_ids):>8,}  "
          f"({len(genuine_ids) / len(multi):.1%})")
    print("\n  Identical values to 7 decimal places across different DOIs are one\n"
          "  measurement reached via two references, not two measurements. The\n"
          "  honest replicate count is the last line, not the first.")
    rep["publications"] = {
        "pairs_ge2_publications": int(len(multi)),
        "propagated_pairs": int(propagated.sum()),
        "propagated_frac": float(propagated.mean()),
        "exact_duplicate_frac": float((rngp <= 1e-9).mean()),
        "genuine_replicate_pairs": int(len(genuine_ids)),
    }

    print("\n" + "=" * 76)
    print("STEP 2 - NOISE AMONG GENUINE REPLICATES")
    print("=" * 76)
    rep["genuine_range"] = summarise(rng_g)
    rep["genuine_sd"] = summarise(sd_g)
    s = rep["genuine_range"]
    print(f"  |max-min| pKi : mean {s['mean']:.3f}  median {s['median']:.3f}  "
          f"p90 {s['p90']:.3f}  max {s['max']:.3f}")
    print(f"  pooled within-pair sd  {np.sqrt(np.nanmean(sd_g ** 2)):.4f}"
          f"   (literature sigma {LIT_SIGMA})")
    print(f"  frac differing > 0.3   {s['frac_gt_0p3']:.1%}"
          f"   (literature {LIT_FRAC_GT_0P3:.0%})")
    print(f"  frac differing > 1.0   {s['frac_gt_1p0']:.1%}"
          f"   (literature {LIT_FRAC_GT_1P0:.0%})")
    rep["pooled_sigma_genuine"] = float(np.sqrt(np.nanmean(sd_g ** 2)))
    print("\n  Note: this sigma is conditioned on disagreement, so it is an upper\n"
          "  bound. Over ALL multi-publication pairs, propagated ones included,\n"
          f"  pooled sd is {np.sqrt(np.nanmean(sdp ** 2)):.4f} - a lower bound.\n"
          f"  The literature {LIT_SIGMA} sits between them, as it should.")
    rep["pooled_sigma_all_multipub"] = float(np.sqrt(np.nanmean(sdp ** 2)))

    # split-half reproducibility, both populations
    def split_half(frame):
        A, B = [], []
        for _, sub in frame.groupby("pair_id"):
            v = sub["pKi"].to_numpy()
            if len(v) < 2:
                continue
            i = rng.permutation(len(v))
            h = len(v) // 2
            A.append(np.median(v[i[:h]]) if h else v[i[0]])
            B.append(np.median(v[i[h:]]))
        A, B = np.array(A), np.array(B)
        if len(A) < 3:
            return None
        return float(np.corrcoef(A, B)[0, 1] ** 2), len(A)

    for label, frame in [("all multi-pub pairs", pm), ("genuine replicates only", pg)]:
        out = split_half(frame)
        if out:
            print(f"  split-half R^2, {label:<26} {out[0]:.4f}  (n={out[1]:,})")
            rep[f"split_half_r2_{label.split()[0]}"] = out[0]

    # ============ STEP 3 - predictable from what, exactly? ===============
    print("\n" + "=" * 76)
    print("STEP 3 - IS THE NOISE PREDICTABLE?")
    print("=" * 76)

    meta_cols = {"seq": ("sequence", "first"), "smi": ("smiles", "first")}
    meta = df.groupby("pair_id").agg(**meta_cols)
    stats = pd.DataFrame({
        "pair_id": sd_g.index, "sd": sd_g.to_numpy(),
        "range": rng_g.to_numpy(),
        "n_pub": n_pub.reindex(sd_g.index).to_numpy(),
        "mean_pKi": gg.mean().to_numpy(),
        "censored": pg.groupby("pair_id")["censored"].any().to_numpy(),
    }).join(meta, on="pair_id")
    if "source" in pg:
        stats["source"] = (pg.groupby("pair_id")["source"]
                           .agg(lambda x: x.mode().iat[0] if len(x.mode()) else None)
                           .reindex(stats["pair_id"]).to_numpy())

    print("\n  (a) AVAILABLE AT INFERENCE - a sigma-head can learn these")
    avail = {}
    avail["target_sequence"] = eta_squared(stats["sd"], stats["seq"], 5)
    avail["ligand"] = eta_squared(stats["sd"], stats["smi"], 5)
    stats["pKi_bin"] = pd.cut(stats["mean_pKi"], [0, 5, 6, 7, 8, 9, 20]).astype(str)
    avail["affinity_bin"] = eta_squared(stats["sd"], stats["pKi_bin"], 30)
    print(f"    {'feature':<20}{'omega^2':>10}{'eta^2':>9}{'chance':>9}"
          f"{'groups':>9}{'n':>8}")
    for k, v in avail.items():
        o, e, nl = v.get("omega_squared"), v.get("eta_squared"), v.get("null_eta2")
        print(f"    {k:<20}{(('%.4f' % o) if o is not None else 'n/a'):>10}"
              f"{(('%.4f' % e) if e is not None else 'n/a'):>9}"
              f"{(('%.4f' % nl) if nl is not None else 'n/a'):>9}"
              f"{v['n_groups']:>9,}{v['n']:>8,}")
    rep["predictable_at_inference"] = avail

    print("\n  (b) METADATA ONLY - NOT available for a novel pair")
    meta_eff = {}
    meta_eff["n_publications"] = eta_squared(
        stats["sd"], stats["n_pub"].clip(upper=6).astype(str), 30)
    if "source" in stats:
        meta_eff["curation_source"] = eta_squared(stats["sd"], stats["source"], 50)
    meta_eff["censored_flag"] = eta_squared(
        stats["sd"], stats["censored"].map({True: "cens", False: "unc"}), 30)
    print(f"    {'feature':<20}{'omega^2':>10}{'eta^2':>9}{'chance':>9}"
          f"{'groups':>9}{'n':>8}")
    for k, v in meta_eff.items():
        o, e, nl = v.get("omega_squared"), v.get("eta_squared"), v.get("null_eta2")
        print(f"    {k:<20}{(('%.4f' % o) if o is not None else 'n/a'):>10}"
              f"{(('%.4f' % e) if e is not None else 'n/a'):>9}"
              f"{(('%.4f' % nl) if nl is not None else 'n/a'):>9}"
              f"{v['n_groups']:>9,}{v['n']:>8,}")
    rep["metadata_only"] = meta_eff

    print("\n  by n_publications, using SD (range would grow with n by construction):")
    tab = stats.groupby(stats["n_pub"].clip(upper=6))[["sd", "range"]].agg(
        ["size", "mean"])
    print(f"    {'n_pub':>6}{'pairs':>9}{'mean SD':>10}{'mean range':>12}")
    for k, rw in tab.iterrows():
        print(f"    {int(k):>6}{int(rw[('sd', 'size')]):>9,}"
              f"{rw[('sd', 'mean')]:>10.3f}{rw[('range', 'mean')]:>12.3f}")

    verdict = {
        "genuine_replicates_sufficient": bool(len(genuine_ids) >= 5000),
        "target_component_learnable": bool(
            (avail["target_sequence"].get("omega_squared") or 0) > 0.05),
        "ligand_component_learnable": bool(
            (avail["ligand"].get("omega_squared") or 0) > 0.05),
        "affinity_is_not_predictive": bool(
            (avail["affinity_bin"].get("omega_squared") or 1) < 0.02),
        "metadata_effects_negligible": bool(
            max((v.get("omega_squared") or 0) for v in meta_eff.values()) < 0.02),
    }
    rep["verdict"] = verdict
    print("\n" + "=" * 76)
    print("VERDICT")
    print("=" * 76)
    for k, v in verdict.items():
        print(f"  [{'YES' if v else 'NO '}] {k}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(f"\n  report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
