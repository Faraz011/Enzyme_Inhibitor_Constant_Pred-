#!/usr/bin/env python
"""Map BindingDB's carbonic anhydrase sequences onto our PLBD isozymes.

Only ONE of BindingDB's 56 CA sequences matches a PLBD sequence byte for byte
(CA II), because the two sources carry different constructs: signal peptides,
expression tags, and mature-vs-precursor numbering all differ. Exact joining
therefore throws away 42,361 of the 58,014 CA rows.

The isozymes are far apart from each other (CA I vs CA II is roughly 60%
identical) while constructs of ONE isozyme are 97%+ identical, so a
nearest-neighbour assignment on sequence identity separates them cleanly, and
the gap between best and second-best match is the evidence that it did.

Identity here is the best UNGAPPED overlap identity: slide the shorter
sequence along the longer one and keep the offset with the most identical
positions, as a fraction of the shorter length. Same-isozyme constructs differ
at the termini, which an offset absorbs, so they score near 1.0; different
isozymes carry internal indels that an ungapped slide cannot absorb, so they
score at or below their true identity. Both errors push in the safe direction.

Do NOT use difflib for this. Its matching blocks are a longest-common-
SUBSEQUENCE, free to match single residues scattered across the whole chain,
and over a 20-letter alphabet that rated CA II against CA VI at 0.981 -- high
enough that the margin rule threw away the 15,653-row CA II block, the one
isozyme we can verify by exact match.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MIN_IDENTITY = 0.90      # assign only above this
MIN_MARGIN = 0.05        # and only if the runner-up is this much worse


def _arr(s: str) -> np.ndarray:
    return np.frombuffer(s.encode("ascii", "replace"), dtype=np.uint8)


def identity(a: str, b: str) -> float:
    """Best ungapped overlap identity, normalised by the shorter sequence."""
    x, y = (_arr(a), _arr(b)) if len(a) >= len(b) else (_arr(b), _arr(a))
    n, m = len(x), len(y)
    if m == 0:
        return 0.0
    best = 0
    for off in range(n - m + 1):
        hits = int(np.count_nonzero(x[off:off + m] == y))
        if hits > best:
            best = hits
            if best == m:
                break
    return best / m


def main() -> int:
    ca = pd.read_parquet(ROOT / "results/cond_all.ca.parquet")
    pl = pd.read_parquet(ROOT / "data/processed/plbd_merged.parquet")

    # a few rows carry an empty string rather than a null; both are useless
    # here and an empty one divides by zero in `identity`
    #
    # CHIMERAS ARE EXCLUDED FROM THE REFERENCE. PLBD carries 82 rows on
    # "chCA IX(6 mut.)", "chCA XII" and "chCA VI": a CA II scaffold with the
    # target isozyme's active-site residues grafted in, so 97-98% identical
    # to CA II by construction. As reference sequences they are poison -- any
    # true CA II query matches a chimera almost as well as CA II itself, the
    # margin rule calls it ambiguous, and the 15,653-row CA II block is lost.
    # The real isozymes sit at 0.08-0.58 from CA II, so once the chimeras are
    # out every margin is wide. (The chimeric PLBD rows stay in the training
    # table; this only decides what BindingDB sequences are compared against.)
    ref = (pl.dropna(subset=["sequence"])
             .loc[lambda d: d.sequence.str.len() > 0]
             .loc[lambda d: ~d.prot_name.str.contains("chCA", case=False, na=False)]
             .drop_duplicates("sequence")[["sequence", "isozyme", "uniprot"]])
    ref = ref[ref.isozyme.notna()]            # HSP 90 rows carry no isozyme
    print(f"  PLBD reference: {len(ref)} sequences, "
          f"{ref.isozyme.nunique()} isozymes")

    q = sorted(x for x in ca.sequence.dropna().unique() if len(x) > 0)
    print(f"  BindingDB CA: {len(q)} sequences to assign\n")

    rows = []
    for s in q:
        # key on the score alone: ties would otherwise compare the isozyme
        # against a missing uniprot (float nan) and raise
        scores = sorted(
            ((identity(s, r.sequence), r.isozyme, r.uniprot) for r in ref.itertuples()),
            key=lambda x: x[0], reverse=True)
        best, iso, uni = scores[0]
        # runner-up from a DIFFERENT isozyme: two constructs of the same
        # isozyme both scoring 0.99 is agreement, not ambiguity
        other = next((x for x in scores if x[1] != iso), (0.0, None, None))
        margin = best - other[0]
        ok = best >= MIN_IDENTITY and margin >= MIN_MARGIN
        rows.append(dict(sequence=s, length=len(s), isozyme=iso if ok else None,
                         uniprot=uni if ok else None, identity=round(best, 4),
                         next_isozyme=other[1], next_identity=round(other[0], 4),
                         margin=round(margin, 4), assigned=ok))

    m = pd.DataFrame(rows)
    n_ca = ca.sequence.value_counts()
    m["rows_in_bindingdb"] = m.sequence.map(n_ca).fillna(0).astype(int)

    print(f"  {'assigned':<9} {'isozyme':<9} {'ident':>6} {'next':<9} {'ident':>6} "
          f"{'margin':>7} {'len':>5} {'rows':>7}")
    for r in m.sort_values("rows_in_bindingdb", ascending=False).itertuples():
        print(f"  {str(r.assigned):<9} {str(r.isozyme):<9} {r.identity:6.3f} "
              f"{str(r.next_isozyme):<9} {r.next_identity:6.3f} {r.margin:7.3f} "
              f"{r.length:5d} {r.rows_in_bindingdb:7d}")

    ok = m[m.assigned]
    print(f"\n  assigned {len(ok)} of {len(m)} sequences, "
          f"covering {int(ok.rows_in_bindingdb.sum()):,} of {len(ca):,} CA rows "
          f"({100 * ok.rows_in_bindingdb.sum() / len(ca):.1f}%)")
    print(f"  isozymes recovered: {sorted(ok.isozyme.unique())}")
    print(f"  PLBD isozymes with no BindingDB match: "
          f"{sorted(i for i in set(ref.isozyme) - set(ok.isozyme) if isinstance(i, str))}")

    out = ROOT / "results/ca_sequence_map.json"
    out.write_text(json.dumps(dict(
        min_identity=MIN_IDENTITY, min_margin=MIN_MARGIN,
        n_query=len(m), n_assigned=int(len(ok)),
        rows_covered=int(ok.rows_in_bindingdb.sum()), rows_total=int(len(ca)),
        by_isozyme=ok.groupby("isozyme").rows_in_bindingdb.sum().to_dict(),
        mapping=[{k: v for k, v in r.items() if k != "sequence"}
                 | {"seq_head": r["sequence"][:30]} for r in rows],
    ), indent=1), encoding="utf-8")
    m.to_parquet(ROOT / "results/ca_sequence_map.parquet", index=False)
    print(f"  wrote {out} and results/ca_sequence_map.parquet")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
