"""Trainable parameter counts, so the capacity claims in the spec are checkable.

The matched-capacity argument for a frozen ligand encoder rests on one fact: a
64-dimensional learned vector is narrower than 504 Morgan bits, so swapping it
in SHRINKS the first trunk layer rather than adding to it. That makes option C
a comparison at lower capacity, not merely equal capacity -- which is a
stronger claim, and worth counting rather than asserting.

d_pair is the concatenated compound + protein width that reaches the trunk:
  Morgan        512 bits + 23 protein descriptors = 535
  frozen L0      64 dims + 23 protein descriptors =  87

The D-MPNN's own size is reported separately because in options A and B it is
trainable and in option C it is not.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from itc_model import ITCModel  # noqa: E402

RUNG = "E_physics_dCp"
D_COND = 7
STATS = {"pkd_mean": 0.0, "pkd_std": 1.0, "dh_mean": 0.0, "dh_std": 1.0}

# A 3-round D-MPNN with 64 hidden units over the standard atom/bond features.
# Counted from the chemprop reference sizing, not from code we have yet; it is
# an estimate and labelled as one wherever it is quoted.
L0_PARAMS_EST = 26_600


def count(d_pair: int) -> tuple[int, int]:
    m = ITCModel(rung=RUNG, d_pair=d_pair, d_cond=D_COND, stats=STATS)
    total = sum(p.numel() for p in m.parameters() if p.requires_grad)
    trunk = sum(p.numel() for p in m.trunk.parameters())
    return total, trunk


def main() -> None:
    rows = [("Morgan 512 + protein 23", 535), ("frozen L0 64 + protein 23", 87)]
    print(f"rung {RUNG}, hidden 64, depth 2\n")
    print(f"{'input':28s} {'d_pair':>7s} {'trainable':>10s} {'of which trunk':>15s}")
    print("-" * 64)
    counts = {}
    for lbl, d in rows:
        total, trunk = count(d)
        counts[lbl] = total
        print(f"{lbl:28s} {d:7d} {total:10,d} {trunk:15,d}")

    morgan = counts["Morgan 512 + protein 23"]
    frozen = counts["frozen L0 64 + protein 23"]
    print(f"\n{'option':28s} {'trainable':>10s}  comparison to today")
    print("-" * 64)
    print(f"{'today (Morgan, no encoder)':28s} {morgan:10,d}  baseline")
    print(f"{'C  pretrain then freeze':28s} {frozen:10,d}  "
          f"{frozen / morgan:.2f}x -- strictly less capacity")
    joint = frozen + L0_PARAMS_EST
    print(f"{'A / B  encoder trains':28s} {joint:10,d}  "
          f"{joint / morgan:.2f}x (L0 estimated at {L0_PARAMS_EST:,})")

    print(f"""
READING
  Option C is the controlled experiment: {frozen:,} trainable against today's
  {morgan:,}, so if the learned representation wins it cannot be because it
  was given more capacity. The narrowing is mechanical -- the first trunk
  layer goes from 535x64 to 87x64.

  Options A and B land near today's count, so raw capacity is not what
  distinguishes them. What distinguishes them is that the input is no longer
  fixed: both the representation and the mapping are fitted from 199 ITC
  compounds, where today only the mapping is.""")


if __name__ == "__main__":
    main()
