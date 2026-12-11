#!/usr/bin/env python
"""What leave-one-enzyme-out measured, and what it did not fix.

`experiments/loeo_select.py` runs 10 cells per arm, 9 fits each. Each cell
holds out the real target CA IX AND a donor carbonic anhydrase, trains at
three penalties on three rungs, and scores the donor alone -- so no target
label is ever read. Two arms differ in one thing only:

  parts_loeo      validation is carved from the remaining rows, so it holds
                  no unseen enzyme. This is the regime of `enzyme_holdout`
                  and `enzyme_fewshot`.
  parts_loeo_ve   a THIRD enzyme is carved out of training and into
                  validation, held out the way the donor is. This is the
                  regime of `enzyme_holdout_ve` and `enzyme_fewshot_ve`.

That gives three separate questions, answered in three sections below.

A. Does the model beat the constant on an enzyme it has never seen? Five
   donors with 77-323 test rows each answer this far better than CA IX's 20
   or 29 rows can.

B. Can validation loss choose `lam_enz`, and does carving an enzyme into
   validation make it able to? Sections 5.5 and 5.6 could only ask this 6
   times per regime, where chance alone scores 2. Here it is 30 per regime.

C. On the real CA IX cells, which penalty would each protocol have shipped
   -- validation, LOEO, or the test rows that know the answer? All three
   are read at GRID[0], so this compares selection RULES and nothing else.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from math import comb
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.stdout = io.TextIOWrapper(sys.stdout.buffer,
                              encoding="utf-8",
                              errors="replace",
                              line_buffering=True)
sys.path.insert(0, str(ROOT / "src"))

LAMS = (10.0, 30.0, 100.0)
RUNGS = ("A_direct", "B_direct_linkage", "E_physics_dCp")
DONORS = ("CA II", "CA XIII", "CA XII", "CA VII", "CA I")
FAMILIES = ("enzyme_holdout", "enzyme_fewshot")
# {arm: (parts dir, label)}
ARMS = {"plain": ("parts_loeo", "no validation enzyme"),
        "carved": ("parts_loeo_ve", "carved validation enzyme")}
# the reference tables: {carving: (split suffix, parts dir, file pattern)}
REFS = {
    "uncarved": ("", "parts_warm", "w300_zero_lam{lam:g}_{split}.json"),
    "carved": ("_ve", "parts_ve_ref", "on{lam:g}U_{split}.json"),
}


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cells(arm: str) -> dict:
    """{(family, donor, rung, lam): run} -- every fit of one arm."""
    out = {}
    folder = ROOT / "results" / ARMS[arm][0]
    for p in sorted(folder.glob("*.json")):
        for r in (_load(p) or {}).get("runs", []):
            out[(r["family"], r["donor"], r["rung"], r["lam"])] = r
    return out


def averaged(raw: dict) -> dict:
    """{(family, rung, lam): ...} averaged over donors.

    The criterion is RMSE over the donor's OWN constant baseline. The
    donors' baselines run 0.75-0.87 pKd and their label spreads 0.69-1.09,
    so averaging raw RMSE would hand the choice to the widest donor.
    """
    by: dict = {}
    for (fam, donor, rung, lam), r in raw.items():
        by.setdefault((fam, rung, lam), {})[donor] = r
    out = {}
    for k, per in by.items():
        out[k] = dict(n_donors=len(per),
                      ratio=mean(v["rmse"] / v["rmse_const"]
                                 for v in per.values()),
                      rmse=mean(v["rmse"] for v in per.values()),
                      skill=mean(v["skill"] for v in per.values()),
                      per_donor={d: v["rmse"] / v["rmse_const"]
                                 for d, v in per.items()})
    return out


def reference(carving: str) -> dict:
    """{(family, rung, lam): ...} for the real CA IX cells at GRID[0]."""
    suffix, folder, pat = REFS[carving]
    out = {}
    for fam in FAMILIES:
        split = fam + suffix
        for lam in LAMS:
            d = _load(ROOT / "results" / folder
                      / pat.format(lam=lam, split=split))
            if d is None:
                continue
            for rung in RUNGS:
                rs = [r for r in d["runs"] if r["rung"] == rung]
                if not rs:
                    continue
                s0 = [r for r in rs if r["seed"] == 0]
                out[(fam, rung, lam)] = dict(
                    test_rmse=mean(r["test"]["pkd"]["rmse"] for r in rs),
                    test_skill=mean(r["test"]["pkd"]["skill_vs_train_mean"]
                                    for r in rs),
                    n_seeds=len(rs),
                    val_loss=s0[0]["val_loss"] if s0 else None)
    return out


def binom_ge(k: int, n: int, p: float = 1 / 3) -> float:
    """P(X >= k) for X ~ Binomial(n, p): chance is 1 in len(LAMS).

    Reported because the counts are small enough that the reader has to be
    told what chance looks like. 2 of 6 and 10 of 30 ARE chance.
    """
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i)
               for i in range(k, n + 1))


def _pick(table, fam, rung, field):
    got = {l: table[(fam, rung, l)][field] for l in LAMS
           if (fam, rung, l) in table
           and table[(fam, rung, l)][field] is not None}
    return min(got, key=got.get) if len(got) == len(LAMS) else None


def section_a(avg: dict, arm: str) -> None:
    print()
    print("-" * 78)
    print(f"A. DOES IT BEAT THE CONSTANT ON AN UNSEEN ENZYME?  [{arm}: "
          f"{ARMS[arm][1]}]")
    print("-" * 78)
    print("   RMSE / the donor's own constant baseline, averaged over "
          "donors. Below 1.0 beats it.")
    print()
    print(f"   {'family':16s} {'rung':18s}"
          + "".join(f"{f'lam {l:g}':>11s}" for l in LAMS) + "   picks")
    for fam in FAMILIES:
        for rung in RUNGS:
            row = [avg.get((fam, rung, l)) for l in LAMS]
            if not any(row):
                continue
            pick = _pick(avg, fam, rung, "ratio")
            nd = {c["n_donors"] for c in row if c}
            cols = "".join(f"{c['ratio']:11.3f}" if c else f"{'--':>11s}"
                           for c in row)
            tail = ("--" if pick is None else f"lam={pick:g}")
            if nd and nd != {len(DONORS)}:
                tail += f"  [{sorted(nd)} donors]"
            print(f"   {fam:16s} {rung:18s}{cols}   {tail}")
    print()
    print("   per-donor argmin -- does the average hide disagreement?")
    for fam in FAMILIES:
        for rung in RUNGS:
            votes: dict = {}
            for d in DONORS:
                got = {l: avg[(fam, rung, l)]["per_donor"][d]
                       for l in LAMS
                       if (fam, rung, l) in avg
                       and d in avg[(fam, rung, l)]["per_donor"]}
                if len(got) == len(LAMS):
                    b = min(got, key=got.get)
                    votes[b] = votes.get(b, 0) + 1
            if votes:
                print(f"   {fam:16s} {rung:18s} "
                      + "  ".join(f"lam{l:g} x{votes.get(l, 0)}"
                                  for l in LAMS))


def section_b(raws: dict) -> None:
    """Validation against the donor rows, 30 cells per regime."""
    print()
    print("=" * 78)
    print("B. CAN VALIDATION LOSS CHOOSE lam_enz?  30 donor cells per regime")
    print("=" * 78)
    print("   Each cell is a held-out-enzyme problem with a known answer.")
    print("   Chance alone scores 10 of 30.")
    print()
    for arm, raw in raws.items():
        hits, tot, costs, per_fam = 0, 0, [], {}
        for fam in FAMILIES:
            for donor in DONORS:
                for rung in RUNGS:
                    got = {l: raw.get((fam, donor, rung, l))
                           for l in LAMS}
                    if any(v is None for v in got.values()):
                        continue
                    ratio = {l: v["rmse"] / v["rmse_const"]
                             for l, v in got.items()}
                    vl = {l: v["val_loss"] for l, v in got.items()}
                    t = min(ratio, key=ratio.get)
                    v = min(vl, key=vl.get)
                    tot += 1
                    hits += int(v == t)
                    costs.append(ratio[v] - ratio[t])
                    f = per_fam.setdefault(fam, [0, 0])
                    f[0] += int(v == t)
                    f[1] += 1
        if not tot:
            print(f"   {arm:8s} {ARMS[arm][1]:26s} -- no results yet")
            continue
        fams = "; ".join(f"{f.replace('enzyme_', '')} {h} of {n}"
                         for f, (h, n) in per_fam.items())
        print(f"   {arm:8s} {ARMS[arm][1]:26s} {hits:2d} of {tot:2d}"
              f"   p = {binom_ge(hits, tot):.4f}   ({fams})")
        for f, (h, n) in per_fam.items():
            print(f"   {'':8s}   {f.replace('enzyme_', ''):26s} "
                  f"{h:2d} of {n:2d}   p = {binom_ge(h, n):.4f}")
        print(f"   {'':8s} {'':26s} mean cost of a miss "
              f"{mean(costs):+.4f} of baseline, worst {max(costs):+.4f}")


def section_c(avgs: dict) -> None:
    for carving, (_, _, _) in ((k, REFS[k]) for k in REFS):
        ref = reference(carving)
        if not ref:
            continue
        print()
        print("=" * 78)
        print(f"C. THE REAL CA IX CELLS -- {carving} splits, GRID[0]")
        print("=" * 78)
        cols = [("val", "val_loss", ref)] + [
            (f"LOEO-{a[0]}", "ratio", avgs[a]) for a in ARMS if avgs.get(a)]
        head = (f"   {'family':16s} {'rung':18s} {'test':>6s}"
                + "".join(f"{c[0]:>8s}" for c in cols)
                + f"{'rmse@test':>11s}"
                + "".join(f"{'cost ' + c[0]:>12s}" for c in cols))
        print(head)
        tally = {c[0]: [0, []] for c in cols}
        n = 0
        for fam in FAMILIES:
            for rung in RUNGS:
                t = _pick(ref, fam, rung, "test_rmse")
                if t is None:
                    continue
                n += 1
                base = ref[(fam, rung, t)]["test_rmse"]
                picks, costs = [], []
                for name, field, tbl in cols:
                    g = _pick(tbl, fam, rung, field)
                    picks.append(g)
                    if g is None:
                        costs.append(None)
                        continue
                    c = ref[(fam, rung, g)]["test_rmse"] - base
                    costs.append(c)
                    tally[name][0] += int(g == t)
                    tally[name][1].append(c)
                print(f"   {fam:16s} {rung:18s} {t:6g}"
                      + "".join(f"{(g if g else 0):8g}" for g in picks)
                      + f"{base:11.3f}"
                      + "".join(f"{c:+12.3f}" if c is not None
                                else f"{'--':>12s}" for c in costs))
        print()
        for name, (h, cs) in tally.items():
            if cs:
                print(f"   {name:10s} agrees in {h} of {n} cells "
                      f"(p = {binom_ge(h, n):.4f}); "
                      f"mean cost {mean(cs):+.3f} pKd, worst {max(cs):+.3f}")

        print("   (LOEO-p = no validation enzyme in the donor cells, "
              "LOEO-c = carved)")
        print()
        print("   what each would have shipped (3-seed mean test RMSE / "
              "skill vs the constant):")
        for fam in FAMILIES:
            for rung in RUNGS:
                t = _pick(ref, fam, rung, "test_rmse")
                if t is None:
                    continue
                out = ""
                for name, field, tbl in [("test", "test_rmse", ref)] + cols:
                    g = t if name == "test" else _pick(tbl, fam, rung, field)
                    if g is None:
                        continue
                    c = ref[(fam, rung, g)]
                    out += (f"  {name}@{g:g} {c['test_rmse']:.3f}"
                            f"/{c['test_skill']:+.3f}")
                print(f"   {fam:16s} {rung:18s}{out}")


def control() -> None:
    """The donor cell whose training rows ARE `enzyme_holdout_ve`'s.

    Both remove CA IX and CA VII entirely and carve validation from the same
    eligible set with the same seed, so the training masks are identical --
    `tests/test_loeo.py` asserts it. Scoring CA VII's 150 rows instead of CA
    IX's 29 is then the cleanest read on whether zero-shot transfer is
    absent or merely absent on CA IX.
    """
    d = _load(ROOT / "results" / "parts_loeo"
              / "enzyme_holdout.CA_VII.json")
    if d is None:
        return
    print()
    print("=" * 78)
    print("CONTROL: the same training rows as enzyme_holdout_ve, scoring "
          "CA VII")
    print("=" * 78)
    print(f"   train {d['n_train']} (identical to enzyme_holdout_ve), "
          f"test {d['n_test']} CA VII rows against CA IX's 29")
    print()
    print(f"   {'rung':18s} {'lam':>5s} {'rmse':>7s} {'const':>7s} "
          f"{'ratio':>7s} {'skill':>8s}")
    for r in sorted(d["runs"], key=lambda r: (r["rung"], r["lam"])):
        print(f"   {r['rung']:18s} {r['lam']:5g} {r['rmse']:7.3f} "
              f"{r['rmse_const']:7.3f} "
              f"{r['rmse'] / r['rmse_const']:7.3f} {r['skill']:+8.3f}")


def main() -> int:
    raws = {a: cells(a) for a in ARMS}
    avgs = {a: averaged(r) for a, r in raws.items() if r}
    print("=" * 78)
    print("LEAVE-ONE-ENZYME-OUT: FIVE DONOR ENZYMES, 90 FITS PER ARM")
    print("=" * 78)
    for a, r in raws.items():
        print(f"   {a:8s} {ARMS[a][1]:26s} {len(r):3d} of 90 fits")
    for a in ARMS:
        if avgs.get(a):
            section_a(avgs[a], a)
    section_b({a: r for a, r in raws.items() if r})
    section_c(avgs)
    control()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
