"""Compare two or more ladder JSONs cell by cell.

The ladders differ only in the data they were trained on, because
--config-from pinned the hyperparameters. So a cell-by-cell difference is
attributable to the data, which is the whole point of running them.

Reports, in order: the provenance of each ladder (so a comparison of two
incomparable files is obvious rather than silent), test RMSE per rung x split
for each target, the delta against the first ladder, and -- where a ladder
carries them -- the structure-bearing and structure-free subsets separately,
which is the rule stated in docs/FRAMEWORK.md section 4.4.

Usage:
    python -E -P experiments/compare_ladders.py \
        itc_only=results/itc_ladder.json \
        aux=results/itc_ladder_merged.json \
        aux_struct=results/itc_ladder_struct.json
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Canonical display order. Splits and rungs are DERIVED from the ladders and
# merely ordered by these, rather than taken from them: a hardcoded list
# silently drops any split a ladder carries but the list forgot, which is
# exactly what happened when `enzyme_holdout` and `enzyme_fewshot` were added.
CANON_SPLITS = ("random_pair", "cold_compound", "buffer_holdout", "T_holdout",
                "T_holdout_2temp", "pH_holdout",
                "enzyme_holdout", "enzyme_fewshot")
CANON_RUNGS = ("A_direct", "B_direct_linkage", "C_physics_fixed",
               "D_physics_learned", "E_physics_dCp")
SPLITS: tuple = CANON_SPLITS
RUNGS: tuple = CANON_RUNGS


def present(lads: dict, key: str, canon: tuple) -> tuple:
    """Values of `key` across every run, ordered by `canon`, unknowns last."""
    seen = {r[key] for d in lads.values() for r in d["runs"]}
    return (tuple(c for c in canon if c in seen)
            + tuple(sorted(s for s in seen if s not in canon)))


def cell(runs, rung, split, block, target, field):
    v = [r[block][target][field] for r in runs
         if r["rung"] == rung and r["split"] == split
         and block in r and field in r[block][target]]
    return st.mean(v) if v else None


def paired(a_runs, b_runs, rung, split, block, target, field):
    """Mean of b - a over the seeds both ladders ran, and its spread.

    Pairing on the seed matters at three seeds: the seed-to-seed spread of
    this model is comparable to the effect being measured, and a difference of
    means throws away the pairing that cancels it.
    """
    def by_seed(runs):
        return {r["seed"]: r[block][target][field] for r in runs
                if r["rung"] == rung and r["split"] == split
                and block in r and field in r[block][target]}
    a, b = by_seed(a_runs), by_seed(b_runs)
    both = sorted(set(a) & set(b))
    if not both:
        return None, None, 0
    d = [b[s] - a[s] for s in both]
    return (st.mean(d),
            st.stdev(d) / len(d) ** 0.5 if len(d) > 1 else 0.0, len(d))


def table(name, lads, block, target, field, fmt, base=None):
    print(f"\n{name}")
    head = f"  {'rung':20s}" + "".join(f"{s[:15]:>16s}" for s in SPLITS)
    print(head)
    print("  " + "-" * (18 + 16 * len(SPLITS)))
    for rung in RUNGS:
        line = f"  {rung:20s}"
        for s in SPLITS:
            v = cell(lads, rung, s, block, target, field)
            if v is None:
                line += f"{'-':>16s}"
                continue
            txt = fmt % v
            if base is not None:
                b = cell(base, rung, s, block, target, field)
                if b is not None:
                    txt += f" ({v - b:+.3f})" if abs(v - b) < 100 else ""
            line += f"{txt:>16s}"
        print(line)


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    lads = {}
    for a in sys.argv[1:]:
        label, _, path = a.partition("=")
        p = Path(path or label)
        if not p.exists():
            sys.exit(f"missing {p}")
        lads[label if path else p.stem] = json.loads(
            p.read_text(encoding="utf-8"))

    global SPLITS, RUNGS
    SPLITS = present(lads, "split", CANON_SPLITS)
    RUNGS = present(lads, "rung", CANON_RUNGS)

    print("=" * 78)
    print("PROVENANCE -- are these comparable?")
    print("=" * 78)
    print(f"  {'label':14s} {'rows':>7s} {'aux':>7s} {'feat':>5s} "
          f"{'struct':>7s} {'enz':>7s} {'runs':>5s}  data")
    for k, d in lads.items():
        enz = ("off" if not d.get("enz_effect")
               else f"lam={d.get('lam_enz', '?')}")
        print(f"  {k:14s} {d.get('n_rows', 0):7,d} "
              f"{d.get('n_aux_rows', 0):7,d} {d.get('n_features', 0):5d} "
              f"{str(d.get('with_struct', False)):>7s} {enz:>7s} "
              f"{len(d['runs']):5d}  "
              f"{Path(str(d.get('data_path', '?'))).name}")
    cfgs = {k: d.get("config_from") for k, d in lads.items()}
    print(f"\n  config_from: {cfgs}")
    print("  Hyperparameters are pinned across ladders, so a difference "
          "below is\n  attributable to the data and not to tuning.")

    first = next(iter(lads.values()))["runs"]
    for i, (k, d) in enumerate(lads.items()):
        base = None if i == 0 else first
        tag = "" if i == 0 else "   (delta vs the first ladder)"
        table(f"TEST pKd RMSE -- {k}{tag}", d["runs"], "test", "pkd",
              "rmse", "%.3f", base)
    for i, (k, d) in enumerate(lads.items()):
        base = None if i == 0 else first
        tag = "" if i == 0 else "   (delta vs the first ladder)"
        table(f"TEST dH RMSE kJ/mol -- {k}{tag}", d["runs"], "test", "dh",
              "rmse", "%.2f", base)

    print("\n" + "=" * 78)
    print("MEAN OVER SPLITS (pKd RMSE; lower is better)")
    print("=" * 78)
    print(f"  {'rung':20s}" + "".join(f"{k[:14]:>15s}" for k in lads))
    for rung in RUNGS:
        line = f"  {rung:20s}"
        for k, d in lads.items():
            v = [cell(d["runs"], rung, s, "test", "pkd", "rmse")
                 for s in SPLITS]
            v = [x for x in v if x is not None]
            line += f"{st.mean(v):15.3f}" if v else f"{'-':>15s}"
        print(line)

    # Seed-paired deltas against the first ladder. More sensitive than the
    # difference of means above, and the right test when the two arms share
    # every seed, split and configuration.
    labels = list(lads)
    if len(labels) > 1:
        for k in labels[1:]:
            print("\n" + "=" * 78)
            print(f"SEED-PAIRED DELTA, {k} minus {labels[0]} "
                  "(pKd RMSE; negative favours " + k + ")")
            print("=" * 78)
            print(f"  {'rung':20s}" + "".join(f"{s[:15]:>16s}"
                                              for s in SPLITS))
            for rung in RUNGS:
                line = f"  {rung:20s}"
                for s in SPLITS:
                    m, se, n = paired(lads[labels[0]]["runs"],
                                      lads[k]["runs"], rung, s,
                                      "test", "pkd", "rmse")
                    line += (f"{'-':>16s}" if m is None
                             else f"{f'{m:+.3f}+-{se:.3f}':>16s}")
                print(line)
            print(f"  paired over the seeds both ladders ran; +-se across "
                  "seeds, which at three seeds is indicative only")

    # How far the enzyme intercepts actually moved, where an arm has them.
    for k, d in lads.items():
        rows = [r for r in d["runs"] if r.get("enz")]
        if not rows:
            continue
        print("\n" + "=" * 78)
        print(f"ENZYME RANDOM EFFECT -- {k}")
        print("=" * 78)
        e0 = rows[0]["enz"]
        print(f"  {e0['n_enzymes']} enzymes, lam_enz={e0['lam_enz']:g}")
        print(f"  {'split':18s} {'seen':>5s} {'b_pkd sd':>10s} "
              f"{'b_pkd max':>10s} {'b_dh sd':>9s}")
        for s in SPLITS:
            rs = [r["enz"] for r in rows if r["split"] == s]
            if not rs:
                continue
            print(f"  {s:18s} {rs[0]['n_seen_in_train']:5d} "
                  f"{st.mean([x['b_pkd_sd'] for x in rs]):10.3f} "
                  f"{st.mean([x['b_pkd_absmax'] for x in rs]):10.3f} "
                  f"{st.mean([x['b_dh_sd'] for x in rs]):9.2f}")
        print("  A table that stays near zero means the pooled encoder "
              "already places\n  each enzyme and the random effect is inert.")

    # section 4.4: the structural subsets, where a ladder carries them
    for k, d in lads.items():
        if not any("test_struct" in r for r in d["runs"]):
            continue
        print("\n" + "=" * 78)
        print(f"SECTION 4.4 SUBSETS -- {k}")
        print("=" * 78)
        n_s = {s: next((r["test_struct"]["n_rows"] for r in d["runs"]
                        if r["split"] == s and "test_struct" in r), 0)
               for s in SPLITS}
        print("  structure-bearing test rows per split: "
              + ", ".join(f"{s}={n_s[s]}" for s in SPLITS))
        print("  Six rows is not a measurement; read those columns as "
              "no information.")
        table("  pKd RMSE, structure-bearing rows", d["runs"],
              "test_struct", "pkd", "rmse", "%.3f")
        table("  pKd RMSE, structure-free rows", d["runs"],
              "test_nostruct", "pkd", "rmse", "%.3f")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
