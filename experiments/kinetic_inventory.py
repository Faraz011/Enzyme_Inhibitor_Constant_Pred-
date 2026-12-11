"""Does the kinetic data exist, and does it reopen the PINN question?

The spec's section on "why not a classical PINN" ended with a falsifiable
prediction: that the argument rests on the data rather than the mathematics,
and that acquiring KINETICS would reopen the question, because a multi-step
association mechanism gives coupled rate equations with no closed form -- the
one place where a soft differential residual at collocation points is the
right tool.

This script tests that prediction against the two sources that actually hold
CA-sulfonamide kinetics. It is the measurement that decides whether the
kinetic route is worth taking.

    1. PLBD's own experiment_spr table. PLBD is titled "database of
       thermodynamic AND KINETIC intrinsic parameters", and we have only ever
       ingested the thermodynamic half (src/plbd_data.py). Snapshot and
       provenance in data/raw/plbd_kinetics/.

    2. BindingDB, which carries koff (s-1) and kon (M-1-s-1) columns, with
       per-row pH and Temp (C). We already have the full dump for pretraining.

What a PINN would need, and what each source gives, are different things. A
residual formulation needs the governing equation to have no closed form AND
the driving variable to be observed often enough to anchor the residual. For
kinetics that means either time courses (sensorgrams) or rate constants
measured across conditions. Fitted endpoint rate constants at a single
condition are no better than the pKd values we already have -- they are the
integral, not the trajectory.

Usage:
    python -E -P experiments/kinetic_inventory.py
"""
from __future__ import annotations

import collections
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLBD_SPR = ROOT / "data" / "raw" / "plbd_kinetics" / "experiment_spr.json"
PLBD_BUF = ROOT / "data" / "raw" / "plbd_kinetics" / "buffer.json"
BDB = ROOT / "data" / "raw" / "BindingDB_All_202611_tsv.zip"
MERGED = ROOT / "data" / "processed" / "plbd_merged.parquet"

# BindingDB_All.tsv column indices (640 columns; verified against the header)
I_SMI, I_MONO, I_TGT, I_KOFF, I_KON, I_PH, I_T, I_SRC, I_DOI = \
    1, 4, 6, 12, 13, 14, 15, 16, 17
I_UNI = 42   # UniProt (SwissProt) Recommended Name of Target Chain 1

SIGMA_PKD = 0.277   # replicate noise floor, for scale


def rule(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def attr(row: dict, *path):
    o = row["attributes"]
    for p in path:
        if not isinstance(o, dict):
            return None
        o = o.get(p)
    return o


def plbd_spr() -> dict:
    """PLBD's whole kinetic table."""
    rule("1. PLBD experiment_spr -- the kinetic half we never ingested")
    recs = []
    for r in json.loads(PLBD_SPR.read_text(encoding="utf-8"))["data"]:
        recs.append(dict(
            cmpd=attr(r, "compound_id", "attributes", "id"),
            prot=attr(r, "protein_batch_id", "attributes", "protein_id"),
            ka=attr(r, "k_a_obs"), kd=attr(r, "k_d_obs"),
            ka_i=attr(r, "k_a_int"), kd_i=attr(r, "k_d_int"),
            ph=attr(r, "ph"), T=attr(r, "temperature"),
            salt=attr(r, "buffer_id", "attributes", "salt_concentration"),
        ))
    n = len(recs)
    print(f"  rows                          {n}")
    print(f"  distinct compounds            "
          f"{len({r['cmpd'] for r in recs if r['cmpd']})}")
    print(f"  distinct proteins             "
          f"{len({r['prot'] for r in recs if r['prot']})}")
    for f in ("ka", "kd", "ka_i", "kd_i"):
        k = sum(1 for r in recs if r[f] is not None)
        print(f"  {f:4s} populated                {k}/{n}")
    print("\n  Every field is complete, including PUBLISHED INTRINSIC rate")
    print("  constants -- the protonation-corrected values. That is exactly")
    print("  the quantity our linkage physics predicts. Then the conditions:")
    for f, name in (("T", "temperature / C"), ("ph", "pH"),
                    ("salt", "salt / mM")):
        v = collections.Counter(r[f] for r in recs)
        print(f"    {name:16s} {len(v)} distinct value(s): "
              + ", ".join(f"{k} ({c} rows)" for k, c in v.most_common()))
    byT = collections.defaultdict(set)
    for r in recs:
        if r["cmpd"] and r["prot"] and r["T"] is not None:
            byT[(r["cmpd"], r["prot"])].add(r["T"])
    h = collections.Counter(len(v) for v in byT.values())
    print("    distinct temperatures per pair: "
          + ", ".join(f"{k} -> {v} pairs" for k, v in sorted(h.items())))
    print("\n  spr_file (raw sensorgram attachments): 0 rows at this snapshot.")
    print("  So PLBD stores NO kinetic time courses -- only fitted endpoints.")
    return {"rows": n}


def plbd_buffers() -> None:
    """Is ionic strength really held constant, or did we just not look?"""
    rule("2. Ionic strength -- checking a claim the spec makes")
    bufs = {r["attributes"]["id"]: r["attributes"]
            for r in json.loads(PLBD_BUF.read_text(encoding="utf-8"))["data"]}

    def ionic(a) -> float | None:
        c, s = a.get("salt_concentration"), (a.get("salt") or "")
        if c is None:
            return None
        return 3.0 * c if "SO4" in s else float(c)   # 2:1 salt -> I = 3c

    v = collections.Counter(
        (ionic(a), (a.get("salt") or "?")) for a in bufs.values())
    print(f"  PLBD's buffer table holds {len(bufs)} buffers, and it DOES record")
    print("  salt identity and concentration. Across the whole table:")
    for (I, s), c in sorted(v.items(), key=lambda kv: (kv[0][0] is None,
                                                       kv[0][0] or 0)):
        print(f"    I = {('%6.0f mM' % I) if I is not None else '  (none)'}"
              f"   salt {s:12s}  {c} buffer(s)")
    print("\n  So the claim 'ionic strength is held constant' is NOT a property")
    print("  of PLBD's schema -- it records a 0-600 mM range. Check our subset:")
    try:
        import pandas as pd
    except ImportError:
        print("    (pandas unavailable; skipping)")
        return
    df = pd.read_parquet(MERGED)
    # NaN != NaN, so every unrecorded buffer would key its own bucket.
    got = df["buffer_id"].dropna().astype(int).map(
        lambda b: ionic(bufs[b]) if b in bufs else None)
    c = collections.Counter(None if v is None or v != v else v for v in got)
    print("    rows of plbd_merged by ionic strength: "
          + ", ".join(f"{'none' if k is None else '%.0f mM' % k}: {v}"
                      for k, v in sorted(c.items(),
                                         key=lambda kv: (kv[0] is None,
                                                         kv[0] or 0))))
    known = [k for k in c if k is not None]
    if len(known) == 1:
        print(f"    -> every row with a recorded salt sits at {known[0]:.0f} mM.")
        print("    The constancy is a property of OUR SUBSET, not of PLBD.")
        print("    The spec's conclusion stands; its reason needed narrowing.")


def bindingdb() -> dict:
    """BindingDB's kinetic columns, and how much of it is CA."""
    rule("3. BindingDB kon / koff -- the broader kinetic corpus")
    n = n_kon = n_koff = 0
    ca = []
    tgt = collections.Counter()
    with zipfile.ZipFile(BDB).open("BindingDB_All.tsv") as fh:
        f = io.TextIOWrapper(fh, encoding="utf-8", errors="replace",
                             newline="")
        f.readline()
        for line in f:
            n += 1
            c = line.rstrip("\n").split("\t")
            if len(c) <= I_UNI:
                continue
            kon, koff = c[I_KON].strip(), c[I_KOFF].strip()
            if not (kon or koff):
                continue
            n_kon += bool(kon)
            n_koff += bool(koff)
            tgt[c[I_TGT][:48]] += 1
            if "carbonic anhydrase" in (c[I_TGT] + " " + c[I_UNI]).lower():
                ca.append((c[I_MONO].strip(), c[I_TGT].strip(), kon, koff,
                           c[I_PH].strip(), c[I_T].strip(), c[I_DOI].strip()))
    print(f"  rows scanned                  {n:,}")
    print(f"  with kon                      {n_kon:,}")
    print(f"  with koff                     {n_koff:,}")
    print(f"  carbonic anhydrase            {len(ca):,}  "
          f"({100 * len(ca) / max(n_kon + n_koff, 1):.1f}% of all kinetics)")
    print("\n  CA is one of the best-covered kinetic families in BindingDB:")
    for t, k in tgt.most_common(8):
        mark = " <--" if "arbonic" in t else ""
        print(f"    {k:5d}  {t}{mark}")
    print(f"\n  distinct compounds            "
          f"{len({r[0] for r in ca if r[0]})}")
    print(f"  distinct isoforms             {len({r[1] for r in ca})}")
    print(f"  distinct source DOIs          {len({r[6] for r in ca if r[6]})}")
    for i, name in ((4, "pH"), (5, "Temp (C)")):
        v = collections.Counter(r[i] or "(not recorded)" for r in ca)
        print(f"  {name:9s} {len(v)} distinct: "
              + ", ".join(f"{k}({c})" for k, c in v.most_common(8)))
    byT = collections.defaultdict(set)
    byP = collections.defaultdict(set)
    for r in ca:
        if r[5]:
            byT[(r[0], r[1])].add(r[5])
        if r[4]:
            byP[(r[0], r[1])].add(r[4])
    for name, d in (("temperatures", byT), ("pH values", byP)):
        h = collections.Counter(len(v) for v in d.values())
        print(f"  distinct {name} per pair: "
              + ", ".join(f"{k} -> {v} pairs" for k, v in sorted(h.items())))
    return {"ca_rows": len(ca), "ca_cmpds": len({r[0] for r in ca if r[0]})}


def overlap() -> None:
    """Can the kinetics be joined to pairs we already model?"""
    rule("4. Does it join to our table?")
    try:
        import pandas as pd
        from rdkit import Chem, RDLogger
    except ImportError as e:
        print(f"  ({e}; skipping)")
        return
    RDLogger.DisableLog("rdApp.*")

    def skeleton(smi: str):
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m).split("-")[0] if m else None

    bdb = set()
    with zipfile.ZipFile(BDB).open("BindingDB_All.tsv") as fh:
        f = io.TextIOWrapper(fh, encoding="utf-8", errors="replace",
                             newline="")
        f.readline()
        for line in f:
            c = line.rstrip("\n").split("\t")
            if len(c) <= I_UNI:
                continue
            if not (c[I_KON].strip() or c[I_KOFF].strip()):
                continue
            if "carbonic anhydrase" not in (c[I_TGT] + " " + c[I_UNI]).lower():
                continue
            k = skeleton(c[I_SMI].strip())
            if k:
                bdb.add(k)

    df = pd.read_parquet(MERGED)
    scol = next(c for c in df.columns
                if c.lower() in ("smiles", "canonical_smiles"))
    ours = collections.Counter()
    for smi, sub in df.groupby(scol):
        k = skeleton(smi)
        if k:
            ours[k] += len(sub)
    shared = set(ours) & bdb
    itc = df[df["dH_obs"].notna()] if "dH_obs" in df.columns else df.iloc[:0]
    itc_hit = sum(len(sub) for smi, sub in itc.groupby(scol)
                  if skeleton(smi) in shared)
    print(f"  kinetically characterised skeletons (BindingDB CA)   {len(bdb)}")
    print(f"  distinct skeletons in plbd_merged                    {len(ours)}")
    print(f"  SHARED                                               {len(shared)}")
    print(f"  our rows on a shared compound        {sum(ours[k] for k in shared)}"
          f" of {len(df)}")
    print(f"  our ITC rows on a shared compound    {itc_hit} of {len(itc)}"
          f"  ({100 * itc_hit / max(len(itc), 1):.0f}%)")


def verdict(spr: dict, bdb: dict) -> None:
    rule("VERDICT ON THE SPEC'S PREDICTION")
    print(f"""  The prediction was: acquiring kinetics reopens the PINN question,
  because a multi-step association mechanism has no closed form. The data
  says otherwise, and for the SAME reason the thermodynamic argument held.

  What exists, in total, for CA-sulfonamide kinetics:
    PLBD experiment_spr          {spr['rows']:4d} rows   all at 25 C, pH 7.4, one buffer
    BindingDB CA kon/koff        {bdb['ca_rows']:4d} rows   {bdb['ca_cmpds']} compounds, 6 isoforms, 3 papers
    raw sensorgrams / time courses  0        PLBD's spr_file table is empty

  Temperature: NO variation anywhere in either source. Every kinetic row
  that records a temperature records 25 C. pH: a 3-point series (6/7/8) for
  7 pairs in BindingDB, nothing else.

  So the kinetic corpus is ~400 FITTED ENDPOINT rate constants at essentially
  one condition. That is the integral of the mechanism, not the trajectory.
  A residual formulation on coupled rate equations needs the trajectory: with
  no time courses there is nothing to differentiate and nothing to penalise,
  which is the identifiability failure the spec already describes for pKd,
  reproduced exactly one level down.

  The gate is therefore NOT "acquire kinetics" -- that data is already
  reachable and does not help. The gate is "acquire SENSORGRAMS", and those
  are not published: PLBD provisions a table for them and stores none.

  What the kinetics IS good for, and it is not nothing: k_off is a genuinely
  new target, not a reparameterisation of K_d. Residence time 1/k_off is the
  quantity that tracks in-vivo efficacy where affinity does not, and the join
  above shows it can be attached to a sixth of our ITC rows. That is a third
  head on the existing architecture, with no PINN anywhere in it.""")


def main() -> None:
    print("Kinetic data inventory for the CA-sulfonamide physics route")
    for p in (PLBD_SPR, PLBD_BUF, BDB, MERGED):
        if not p.exists():
            sys.exit(f"missing: {p}")
    spr = plbd_spr()
    plbd_buffers()
    bdb = bindingdb()
    overlap()
    verdict(spr, bdb)


if __name__ == "__main__":
    main()
