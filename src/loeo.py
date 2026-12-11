#!/usr/bin/env python
"""Leave-one-enzyme-out selection of `lam_enz` (framework section 5.7).

`lam_enz` is the one scalar in the random-effect machinery that nothing in
the data chooses for you, and sections 5.5 to 5.7 measured three ways of
choosing it. Validation loss on the enzyme splits is at chance (10 of 30
donor cells, p = 0.57) unless a validation enzyme is carved in, and even
then it only works where the target's intercept is FITTED: 10 of 15 on the
few-shot family, 4 of 15 on the zero-shot one. Leave-one-enzyme-out over
several donors is what works -- 5 of 6 real cells, mean miss +0.009 pKd --
and this module is that protocol.

A **donor cell** holds out the real target AND a donor enzyme, trains, and
scores the donor alone. Three properties make it a replica of the cell whose
penalty is being chosen rather than merely another holdout, and section 5.7
measured what each is worth:

  * the target leaves training too, so the model being judged has never
    seen it. Scoring is on the donor's rows, so no target label is read.
  * the donor is held out the same WAY the target is -- entirely in the
    zero-shot family, keeping the same compound-grouped fraction in the
    few-shot family. A penalty chosen against an intercept of exactly zero
    is not the penalty a fitted intercept wants, which is why the two
    families are selected separately.
  * a THIRD enzyme is carved into validation, so the donor cell chooses its
    own stopping epoch in the right regime. Skipping this is not a detail:
    a donor cell that stops in the wrong regime inherits that error, and
    averaging five of them averages five contaminated numbers. Section 5.7
    measures the cost -- 3 of 6 real cells instead of 5 of 6, and on
    `enzyme_holdout_ve` rung B the difference between shipping skill +0.002
    and shipping -0.170.

The criterion is RMSE over the donor's OWN constant baseline. The donors'
baselines run 0.75-0.87 pKd and their label spreads 0.69-1.09, so averaging
raw RMSE would hand every choice to the widest donor.

`select_lam` takes the fitting function as an argument rather than importing
it, which keeps this module free of a cycle with `train_itc`.
"""
from __future__ import annotations

from statistics import mean

import itc_data

# The carbonic anhydrases with enough ITC rows to stand in for the target:
# CA II 323, CA XIII 226, CA XII 174, CA VII 150, CA I 124. HSP 90
# (`prot49`, 97 rows over 7 compounds) is excluded on purpose -- section 5.3
# found pooling family-conditional, so an HSP 90 donor answers a different
# question, and 7 compounds cannot carry a compound-grouped few-shot split.
# Every other isoform has 33 ITC rows or fewer.
DONORS: tuple[str, ...] = ("CA II", "CA XIII", "CA XII", "CA VII", "CA I")

# Which regime each enzyme split is in. The `_ve` variants share a regime
# with their uncarved twins, so one selection serves both.
REGIME = {"enzyme_holdout": "holdout", "enzyme_holdout_ve": "holdout",
          "enzyme_fewshot": "fewshot", "enzyme_fewshot_ve": "fewshot"}

# Keeps each draw independent: the target uses 11, the `_ve` validation
# enzyme 13, a donor 29, and a donor cell's own validation enzyme 33.
# every donor cell's split name starts with this, which is how
# `train_itc` keeps them out of the provenance block
PREFIX = "loeo|"
DONOR_RNG_OFFSET = 29
VE_RNG_OFFSET = DONOR_RNG_OFFSET + 4


def regime_of(split: str) -> str | None:
    """"holdout", "fewshot", or None for a split with no held-out enzyme."""
    return REGIME.get(split)


def cyclic_val_enzyme(donor: str, pool: tuple[str, ...] = DONORS) -> str:
    """The enzyme after this donor in `pool`, as its validation enzyme.

    Rotating rather than fixing one isoform for every cell keeps the result
    off a single enzyme's idiosyncrasy -- the thing section 5.6 suspected of
    the real `_ve` splits, and the thing this protocol exists to get away
    from.

    `pool` is the full donor roster, NOT the subset a caller is running. A
    two-donor run would otherwise have each donor validate the other and a
    one-donor run would have a donor validate itself, so the shape of the
    cells would change with how many of them you asked for.
    """
    rest = [e for e in pool if e != donor]
    if not rest:
        raise ValueError(f"no validation enzyme available for {donor!r}: "
                         f"the pool {pool!r} holds nothing else")
    if donor in pool:
        i = pool.index(donor)
        return next(c for c in (pool[(i + k) % len(pool)]
                                for k in range(1, len(pool)))
                    if c != donor)
    return rest[0]


def donor_cell(data, regime: str, donor: str, seed: int = 0,
               val_enzyme: str | None = None,
               target: str | None = None) -> str:
    """Register one donor cell on `data` and return its split name.

    With `val_enzyme`, a third enzyme is carved out of training and into
    validation, held out the way the donor is. That is the carved arm, and
    it is the one to use.
    """
    if regime not in ("holdout", "fewshot"):
        raise ValueError(f"regime must be 'holdout' or 'fewshot', got "
                         f"{regime!r}")
    target = target or itc_data.FEWSHOT_ENZYME
    df = data.df
    tgt = itc_data.enzyme_rules(df, target, seed)[regime]
    dn = itc_data.enzyme_rules(df, donor, seed,
                               rng_offset=DONOR_RNG_OFFSET)[regime]
    ve = None
    if val_enzyme:
        if val_enzyme in (donor, target):
            raise ValueError(f"validation enzyme {val_enzyme!r} is already "
                             "the donor or the target")
        ve = itc_data.enzyme_rules(df, val_enzyme, seed,
                                   rng_offset=VE_RNG_OFFSET)[regime]
    name = (f"loeo|{regime}|{donor}"
            + (f"|ve={val_enzyme}" if ve is not None else ""))
    return itc_data.register_split(data, name, tgt | dn, seed,
                                   val_enz=ve, test=dn)


def select_lam(data, rung: str, regime: str, lams, fit,
               seed: int = 0, donors: tuple[str, ...] = DONORS,
               carved: bool = True, verbose: bool = False) -> dict:
    """Choose `lam_enz` for one (regime, rung) by leave-one-enzyme-out.

    `fit(split_name, lam)` must train one model and return `train_one`'s
    result dict. Returns the chosen penalty, the averaged criterion per
    penalty, and the per-donor table -- the last so a caller can see whether
    the donors agreed or the average papered over a split decision. Section
    5.7 found they usually do NOT agree, which is the honest reason this
    protocol beats validation rather than solving the problem: the optimal
    penalty is enzyme-specific, and averaging five enzymes is simply a
    better bet than betting on one.
    """
    lams = [float(x) for x in lams]
    if not lams:
        raise ValueError("no candidate penalties given")
    per_donor: dict = {}
    raw: dict = {}
    cells: dict = {}
    for donor in donors:
        ve = cyclic_val_enzyme(donor) if carved else None
        split = donor_cell(data, regime, donor, seed, ve)
        sp = data.splits[split]
        # recorded here because `train_itc` keeps these cells OUT of its
        # provenance block: they are scaffolding, they differ by regime, and
        # leaving them in makes two parts of one ladder look incomparable
        cells[donor] = dict(split=split, val_enzyme=ve,
                            n_train=int(sp["train"].sum()),
                            n_val=int(sp["val"].sum()),
                            n_test=int(sp["test"].sum()))
        for lam in lams:
            r = fit(split, lam)
            t = r["test"]["pkd"]
            n, const = t.get("n", 0), t.get("rmse_train_mean")
            if n < 2 or not const:
                raise RuntimeError(f"donor {donor!r} scored {n} usable rows")
            per_donor.setdefault(donor, {})[lam] = t["rmse"] / const
            # the ratio is what selects, but keep the two numbers behind it:
            # recovering them from a run log needs the log's line order and
            # that is not something a provenance record should depend on
            raw.setdefault(donor, {})[lam] = dict(
                rmse=float(t["rmse"]), rmse_const=float(const), n=int(n))
            if verbose:
                print(f"      {donor:8s} lam {lam:6g}  "
                      f"rmse {t['rmse']:.3f} / const {const:.3f} = "
                      f"{t['rmse'] / const:.3f}", flush=True)
    ratio = {lam: mean(v[lam] for v in per_donor.values()) for lam in lams}
    best = min(ratio, key=ratio.get)
    votes: dict = {}
    for v in per_donor.values():
        votes[min(v, key=v.get)] = votes.get(min(v, key=v.get), 0) + 1
    if verbose:
        print(f"    LOEO {rung} / {regime}: "
              + "  ".join(f"lam{l:g} {ratio[l]:.4f}" for l in lams)
              + f"  -> lam_enz={best:g} "
              + f"(donors voted {votes.get(best, 0)} of {len(per_donor)})",
              flush=True)
    return dict(lam_enz=best, ratio=ratio, per_donor=per_donor,
                votes=votes, n_donors=len(per_donor), carved=bool(carved),
                n_fits=len(per_donor) * len(lams), cells=cells,
                raw=raw)
