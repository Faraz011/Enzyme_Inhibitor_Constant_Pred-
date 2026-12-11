"""Aggregate every ladder-shaped result file: per (file, split, rung) seed-mean
of test pKd RMSE, R2 and skill_vs_train_mean, then report the best cell per split.

R2 is scored against the TEST set's own mean; skill_vs_train_mean against the
TRAIN mean (the only predictor available before seeing the held-out enzyme).
On a held-out enzyme the two disagree sharply -- both are printed on purpose.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

GENERAL = ["random_pair", "cold_compound", "T_holdout", "T_holdout_2temp", "pH_holdout"]
ENZYME = ["enzyme_fewshot", "enzyme_fewshot_ve", "enzyme_holdout", "enzyme_holdout_ve"]


def files():
    yield from sorted(RES.glob("*.json"))
    for d in sorted(RES.glob("parts_*")):
        yield from sorted(d.glob("*.json"))


def load(p):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


# key -> list of per-seed dicts
cells = defaultdict(list)
for p in files():
    d = load(p)
    if not isinstance(d, dict):
        continue
    runs = d.get("runs")
    if not isinstance(runs, list):
        continue
    tag = str(p.relative_to(RES)).replace("\\", "/")
    for r in runs:
        if not isinstance(r, dict):
            continue
        t = (r.get("test") or {}).get("pkd")
        if not isinstance(t, dict) or t.get("rmse") is None:
            continue
        split = r.get("split")
        if isinstance(split, str) and split.startswith("loeo|"):
            continue
        lam = r.get("lam_enz", d.get("lam_enz"))
        cells[(tag, split, r.get("rung"), lam)].append(
            dict(rmse=t["rmse"], r2=t.get("r2"), skill=t.get("skill_vs_train_mean"),
                 base=t.get("rmse_train_mean"), n=t.get("n"), seed=r.get("seed"))
        )

rows = []
for (tag, split, rung, lam), rs in cells.items():
    def m(k):
        v = [x[k] for x in rs if x[k] is not None]
        return mean(v) if v else None
    rows.append(dict(file=tag, split=split, rung=rung, lam=lam, seeds=len(rs),
                     rmse=m("rmse"), r2=m("r2"), skill=m("skill"),
                     base=m("base"), n=rs[0]["n"]))

print(f"{len(rows)} (file, split, rung, lam) cells from {len(set(r['file'] for r in rows))} files\n")

HDR = f"{'split':<20} {'rung':<12} {'RMSE':>7} {'R2':>7} {'skill':>7} {'base':>6} {'n':>5} {'sd':>3} {'lam':>5}  file"


def table(title, rows, key, n=6):
    print("=" * 110)
    print(title)
    print("=" * 110)
    print(HDR)
    for r in sorted(rows, key=key)[:n]:
        lam = "-" if r["lam"] is None else f"{r['lam']:g}"
        r2 = "   n/a" if r["r2"] is None else f"{r['r2']:7.3f}"
        sk = "   n/a" if r["skill"] is None else f"{r['skill']:7.3f}"
        print(f"{r['split']:<20} {r['rung']:<12} {r['rmse']:7.3f} {r2} {sk} "
              f"{r['base']:6.3f} {r['n']:5d} {r['seeds']:3d} {lam:>5}  {r['file']}")
    print()


for sp in GENERAL + ENZYME:
    sub = [r for r in rows if r["split"] == sp]
    if not sub:
        print(f"-- {sp}: no runs\n")
        continue
    table(f"{sp}  --  best 4 by RMSE (of {len(sub)} cells)", sub, lambda r: r["rmse"], 4)
    best_r2 = min(sub, key=lambda r: -(r["r2"] if r["r2"] is not None else -9e9))
    best_rmse = min(sub, key=lambda r: r["rmse"])
    if best_r2 is not best_rmse:
        print(f"   best R2 is a different cell: {best_r2['rung']} lam={best_r2['lam']} "
              f"R2={best_r2['r2']:.3f} RMSE={best_r2['rmse']:.3f}  {best_r2['file']}\n")

print("=" * 110)
print("splits seen anywhere")
print("=" * 110)
for sp in sorted(set(r["split"] for r in rows), key=str):
    sub = [r for r in rows if r["split"] == sp]
    b = min(sub, key=lambda r: r["rmse"])
    r2 = "n/a" if b["r2"] is None else f"{b['r2']:.3f}"
    print(f"{str(sp):<22} cells={len(sub):4d}  best RMSE={b['rmse']:.3f}  R2={r2}  "
          f"base={b['base']:.3f}  n={b['n']}")


# ---------------------------------------------------------------- post-merge only
# itc_ladder.json predates the PLBD merge (1,198 rows) and its splits were
# redefined afterwards, so its cells are not comparable to the current ones.
# Restrict to n_rows == 10,164 for the headline table.
POST = 10164
post = defaultdict(list)
for p in files():
    d = load(p)
    if not isinstance(d, dict) or d.get("n_rows") != POST:
        continue
    if not isinstance(d.get("runs"), list):
        continue
    tag = str(p.relative_to(RES)).replace("\\", "/")
    for r in d["runs"]:
        if not isinstance(r, dict) or str(r.get("split", "")).startswith("loeo|"):
            continue
        t = (r.get("test") or {}).get("pkd")
        if isinstance(t, dict) and t.get("rmse") is not None:
            post[(tag, r["split"], r["rung"])].append(t)

prows = []
for (tag, sp, ru), ts in post.items():
    prows.append(dict(f=tag, sp=sp, ru=ru, seeds=len(ts),
                      rmse=mean(t["rmse"] for t in ts),
                      r2=mean(t["r2"] for t in ts),
                      sk=mean(t["skill_vs_train_mean"] for t in ts),
                      base=mean(t["rmse_train_mean"] for t in ts), n=ts[0]["n"]))

print("=" * 110)
print(f"HEADLINE: best cell per split on the current data only (n_rows = {POST:,})")
print("=" * 110)
print(f"{'split':<20} {'rung':<18} {'RMSE':>6} {'R2':>7} {'skill':>7} {'base':>6} {'n':>4} {'sd':>3}  file")
for sp in sorted(set(r["sp"] for r in prows)):
    sub = [r for r in prows if r["sp"] == sp]
    b = min(sub, key=lambda r: r["rmse"])
    print(f"{b['sp']:<20} {b['ru']:<18} {b['rmse']:6.3f} {b['r2']:+7.3f} {b['sk']:+7.3f} "
          f"{b['base']:6.3f} {b['n']:4d} {b['seeds']:3d}  {b['f']}")
    br = max(sub, key=lambda r: r["r2"])
    if br is not b:
        print(f"{'':<20} {'^ best R2 instead':<18} {br['rmse']:6.3f} {br['r2']:+7.3f} {br['sk']:+7.3f} "
              f"{br['base']:6.3f} {br['n']:4d} {br['seeds']:3d}  {br['ru']} {br['f']}")

print()
print("=" * 110)
print("CA IX adaptation curve (results/ca9_curve.json): RMSE +- se over 30 subsamples,")
print("with R2 implied against the enzyme's own label mean (sd = target_pkd_sd)")
print("=" * 110)
cv = load(RES / "ca9_curve.json")
sd = cv["target_pkd_sd"]
grid = [str(n) for n in cv["n_grid"]]
for regime in ("cold", "warm"):
    meth = [m for m in cv["regimes"][regime] if m != "paired_vs_hier"]
    print(f"-- {regime} start")
    print(f"  {'N':<4}" + "".join(f"{m:>20}" for m in meth))
    for n in grid:
        out = f"  {n:<4}"
        for m in meth:
            e = cv["regimes"][regime][m].get(n)
            out += f"{'-':>20}" if e is None else f"{e['rmse']:.3f} (R2{1 - (e['rmse'] / sd) ** 2:+.2f})".rjust(20)
        print(out)
print(f"\n  own-mean constant = {sd:.3f}   replicate floor = {cv['replicate_floor']}   "
      f"n_itc = {cv['n_itc']}  n_tsa = {cv['n_tsa']}")
print("\n  NOTE: R2/skill on a held-out enzyme is scored against that enzyme's own label")
print("  mean, which is unknown before the measurements exist. Test n is 16-29 rows, and")
print("  docs/FRAMEWORK.md section 5.8 shows cell RMSE moves by a median 0.047 on BLAS")
print("  thread count alone -- do not read the third decimal as a real difference.")
