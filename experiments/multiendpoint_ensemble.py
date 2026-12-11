#!/usr/bin/env python
"""Multi-endpoint fingerprint ensemble, evaluated on unseen enzymes.

This is Section 18.8. The design is STORM's (arXiv:2611.23777) with one
published addition and two deliberate deviations.

WHY THIS SHAPE. Every richer protein representation is closed by measurement:
scaling the PLM 18.6x moved the cold content term by 0.0001 (16.3); pocket
restriction scores -0.018/-0.007/-0.022 against whole-sequence on strict
no-leak tiers even with deposited pockets (18.6); structure does not beat
sequence-only baselines (18.6). Meanwhile six trivial descriptors recover 78%
of our cold R^2 (18.5), so the ligand channel is nearly saturated by cheap
features. What has never been tried here is (a) protein FUNCTION annotations
rather than sequence, and (b) the 1.16M auxiliary non-Ki rows.

THE ADDITION. Section 14.4 measured the Ki-IC50 offset at sd 1.071, which
exceeds our whole model error, so pooling values is ruled out. Boltz-2's
mechanism keeps one head but adds a within-assay pairwise-difference loss: the
Cheng-Prusoff correction is constant inside one assay, so it cancels in the
difference and the auxiliary rows teach chemistry without importing the offset.

DEVIATION 1: pair keys are (assay, endpoint), not (assay). Boltz-2 argues the
correction cancels within an assay; it cancels EXACTLY only when both members
share an endpoint, so we enforce that rather than assume assays are
single-endpoint.

DEVIATION 2: MACCS substitutes Klekota-Roth and the pattern fingerprint
substitutes PubChem keys, because RDKit ships neither. Both are substructure
families, so the diversity argument holds but the published effect size does
not transfer.

LEAKAGE RULE. Auxiliary endpoints are taken ONLY from train-fold proteins.
Using a test protein's IC50 rows at training time would defeat the entire
point of the unseen-enzyme split.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")

import fpstore                                                 # noqa: E402

ENDPOINTS = ["ki", "ic50", "kd", "ec50"]
ID_DIM = 128
ID_ACTIVE = 64
FAMILIES = ["morgan", "fmorgan", "rdkit_path", "atom_pair", "torsion",
            "avalon", "maccs", "pattern"]
PROTEIN_CONFIGS = ["all", "go", "interpro", "id", "blind"]


def exact_multihot(items, vocab: dict) -> np.ndarray:
    """Multi-hot over a vocabulary built from TRAINING proteins only.

    STORM hashes GO and InterPro into 2,048 dims each because its vocabulary is
    large. Ours is not: the training fold carries 5,690 distinct GO terms and
    2,194 InterPro entries, so exact indexing fits and avoids the ~7-terms-per
    -bucket collisions that hashing to 2,048 would force.

    Building the vocabulary from the training fold alone is what keeps this
    leak-free. A term that appears only in held-out proteins is dropped, which
    costs nothing: an unseen term has no trained weight to contribute anyway.
    """
    v = np.zeros(len(vocab) or 1, np.float32)
    for it in items:
        j = vocab.get(it)
        if j is not None:
            v[j] = 1.0
    return v


def id_hash(acc: str, dim: int = ID_DIM, active: int = ID_ACTIVE) -> np.ndarray:
    """Dense random code for an accession: `active` bits set out of `dim`.

    STORM's ID128 with 64 active bits. For an enzyme we have never trained on
    this is uninformative by construction -- that is the point of also running
    the GO-only and InterPro-only configs, which are not.
    """
    v = np.zeros(dim, np.float32)
    rng = np.random.default_rng(int.from_bytes(
        hashlib.blake2b(acc.encode(), digest_size=8).digest(), "little"))
    v[rng.choice(dim, size=active, replace=False)] = 1.0
    return v


class Net(nn.Module):
    """STORM's shared head: 384 - 384 - 192 - 1."""

    def __init__(self, d_in: int):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d_in, 384), nn.ReLU(), nn.BatchNorm1d(384),
            nn.Dropout(0.1),
            nn.Linear(384, 384), nn.ReLU(), nn.BatchNorm1d(384),
            nn.Dropout(0.1),
            nn.Linear(384, 192), nn.ReLU(),
            nn.Linear(192, 1),
        )

    def forward(self, x):
        return self.f(x).squeeze(-1)


def build_vocabs(seqs, uni: dict, ann: dict) -> tuple[dict, dict]:
    """GO and InterPro vocabularies from the given (training) sequences."""
    go_s, ipr_s = set(), set()
    for s in seqs:
        g, i = ann.get(uni.get(s, ""), ([], []))
        go_s.update(g)
        ipr_s.update(i)
    return ({t: j for j, t in enumerate(sorted(go_s))},
            {t: j for j, t in enumerate(sorted(ipr_s))})


def build_protein_block(seqs: np.ndarray, uni: dict, ann: dict, config: str,
                        go_vocab: dict, ipr_vocab: dict) -> np.ndarray:
    """Per-sequence protein features for one of STORM's five configs."""
    parts = []
    for s in seqs:
        acc = uni.get(s, "")
        go, ipr = ann.get(acc, ([], []))
        blocks = []
        if config in ("all", "go"):
            blocks.append(exact_multihot(go, go_vocab))
        if config in ("all", "interpro"):
            blocks.append(exact_multihot(ipr, ipr_vocab))
        if config in ("all", "id"):
            blocks.append(id_hash(acc) if acc else np.zeros(ID_DIM, np.float32))
        parts.append(np.concatenate(blocks) if blocks
                     else np.zeros(1, np.float32))
    return np.stack(parts)


def assay_batches(assay_code: np.ndarray, rows: np.ndarray, batch: int,
                  per_assay: int, rng) -> list[np.ndarray]:
    """Batches that deliberately contain several rows of the same assay.

    The pairwise-difference term only exists for pairs sharing an
    (assay, endpoint) key, so uniform sampling would leave almost every batch
    without a single usable pair.
    """
    order = np.argsort(assay_code[rows], kind="stable")
    srt = rows[order]
    codes = assay_code[srt]
    bounds = np.flatnonzero(np.diff(codes)) + 1
    groups = np.split(srt, bounds)
    rng.shuffle(groups)
    out, cur = [], []
    for g in groups:
        if len(g) > per_assay:
            g = rng.choice(g, per_assay, replace=False)
        cur.append(g)
        if sum(len(x) for x in cur) >= batch:
            out.append(np.concatenate(cur))
            cur = []
    if cur:
        out.append(np.concatenate(cur))
    return out


def pairwise_loss(pred, y, key) -> torch.Tensor:
    """Huber on within-(assay, endpoint) predicted differences.

    Vectorised over the whole batch: a per-group Python loop costs ~64 small
    tensor ops per batch and ~145k per epoch at this data scale, while the
    full pair mask is only batch^2 (262k entries at batch 512) and runs as a
    single fused op.
    """
    same = (key[:, None] == key[None, :])
    iu = torch.triu(same, diagonal=1)
    if not iu.any():
        return pred.new_zeros(())
    a, b = iu.nonzero(as_tuple=True)
    d = (pred[a] - pred[b]) - (y[a] - y[b])
    ad = d.abs()
    # Huber with delta = 1, written directly to avoid building a loss module
    return torch.where(ad <= 1.0, 0.5 * d * d, ad - 0.5).mean()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", type=Path,
                    default=ROOT / "data/processed/multiendpoint.parquet")
    ap.add_argument("--split", type=Path,
                    default=ROOT / "data/processed/cold_cluster_split.json")
    ap.add_argument("--fp-dir", type=Path,
                    default=ROOT / "data/processed/fingerprints")
    ap.add_argument("--annotations", type=Path,
                    default=ROOT / "data/processed/annotations.parquet")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--protein-configs", default=",".join(PROTEIN_CONFIGS))
    ap.add_argument("--ki-only", action="store_true",
                    help="ablation: drop the auxiliary endpoints")
    ap.add_argument("--pair-weight", type=float, default=2.0)
    ap.add_argument("--ligand-prior", action="store_true",
                    help="feed the out-of-fold cross-protein ligand "
                         "prior as two extra input features (18.14)")
    ap.add_argument("--enzyme-level", action="store_true",
                    help="feed the out-of-fold predicted enzyme affinity "
                         "level as one input feature (18.15)")
    ap.add_argument("--levels", type=Path,
                    default=ROOT / "data/processed/enzyme_level.parquet")
    ap.add_argument("--prior-k", type=float, default=1.0,
                    help="shrinkage, fitted at 1.0 on held-out train "
                         "proteins in 18.14")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--per-assay", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path,
                    default=ROOT / "results/multiendpoint_ensemble.json")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(a.seed)
    dev = torch.device(a.device)

    fold = json.loads(a.split.read_text(encoding="utf-8"))
    df = pd.read_parquet(a.table, columns=["smiles", "sequence", "endpoint",
                                           "pvalue", "assay", "uniprot"])
    f = df.sequence.map(fold)
    # pandas returns read-only views; these masks are mutated below
    is_tr = np.array((f == "train").to_numpy(), copy=True)
    is_va = np.array(((f == "val") & (df.endpoint == "ki")).to_numpy(), copy=True)
    is_te = np.array(((f == "test") & (df.endpoint == "ki")).to_numpy(), copy=True)
    if a.ki_only:
        is_tr &= (df.endpoint == "ki").to_numpy()
    keep = is_tr | is_va | is_te
    df = df.loc[keep].reset_index(drop=True)
    is_tr, is_va, is_te = is_tr[keep], is_va[keep], is_te[keep]

    tr = np.flatnonzero(is_tr)
    va = np.flatnonzero(is_va)
    te = np.flatnonzero(is_te)
    if a.max_train and len(tr) > a.max_train:
        tr = rng.choice(tr, a.max_train, replace=False)

    y = np.array(df.pvalue.to_numpy(np.float32), copy=True)
    sd_te = float(y[te].std(ddof=1))
    print(f"  train {len(tr):,}   val {len(va):,}   test {len(te):,}")
    print(f"  test label sd {sd_te:.4f}   (Ki only, unseen protein clusters)")
    ep_tr = df.endpoint.to_numpy()[tr]
    print("  train endpoint mix: " + "  ".join(
        f"{e} {int((ep_tr == e).sum()):,}" for e in ENDPOINTS
        if (ep_tr == e).any()))

    # ---- features -------------------------------------------------------
    lig_idx = pd.read_parquet(a.fp_dir / "ligand_index.parquet").smiles
    pos = pd.Series(np.arange(len(lig_idx)), index=lig_idx.to_numpy())
    l_rows = pos.reindex(df.smiles.to_numpy()).to_numpy()
    missing = np.isnan(l_rows)
    if missing.any():
        print(f"  !! {int(missing.sum()):,} rows have no fingerprint, dropping")
        ok = ~missing
        keep2 = np.flatnonzero(ok)
        remap = -np.ones(len(df), np.int64)
        remap[keep2] = np.arange(len(keep2))
        tr, va, te = remap[tr], remap[va], remap[te]
        tr, va, te = tr[tr >= 0], va[va >= 0], te[te >= 0]
        df = df.loc[ok].reset_index(drop=True)
        y = y[ok]
        l_rows = l_rows[ok]
    l_rows = l_rows.astype(np.int64)

    ann_df = pd.read_parquet(a.annotations)
    ann = {r.uniprot: ([g for g in str(r.go).split(";") if g],
                       [i for i in str(r.interpro).split(";") if i])
           for r in ann_df.itertuples()}
    uni = dict(zip(df.sequence.to_numpy(), df.uniprot.to_numpy()))
    cov = np.mean([uni.get(s, "") in ann for s in df.sequence.to_numpy()[te]])
    print(f"  test rows whose protein has annotations: {100 * cov:.1f}%")

    seq_u = pd.unique(df.sequence.to_numpy())
    s_pos = pd.Series(np.arange(len(seq_u)), index=seq_u)
    s_rows = s_pos.reindex(df.sequence.to_numpy()).to_numpy().astype(np.int64)

    ep_code = np.zeros((len(df), len(ENDPOINTS)), np.float32)
    for j, e in enumerate(ENDPOINTS):
        ep_code[df.endpoint.to_numpy() == e, j] = 1.0

    # ---- cross-protein ligand prior as an input feature (18.14) --------
    # Measured diagnosis: the net underfits ligand identity. For ligands with
    # >=10 training observations a plain shrunk mean beats it (1.3563 vs
    # 1.4104), and 75% of cold-split test variance is ligand-driven. So hand
    # the mean to the net directly and let its capacity go on the
    # structure-driven deviation instead of rediscovering the mean.
    #
    # Leakage control: a TRAIN Ki row contributes its own label to its
    # ligand's mean. For those rows the prior is recomputed leave-one-out,
    # or the net learns to read the label straight off the feature and the
    # feature is worthless at test time, where no such label exists.
    prior_feat = np.zeros((len(df), 2), np.float32)
    if a.ligand_prior:
        src = np.zeros(len(df), bool)
        src[tr] = True
        src &= df.endpoint.to_numpy() == "ki"   # Ki-only prior beats the mix
        n_lig = int(l_rows.max()) + 1
        y64 = y.astype(np.float64)
        tot = np.bincount(l_rows[src], weights=y64[src], minlength=n_lig)[l_rows]
        cnt = np.bincount(l_rows[src], minlength=n_lig).astype(np.float64)[l_rows]
        g0 = float(y64[src].mean())
        tot[src] -= y64[src]          # leave-one-out
        cnt[src] -= 1.0
        mean = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), g0)
        k = a.prior_k
        prior_feat[:, 0] = ((cnt * mean + k * g0) / (cnt + k)) - g0
        prior_feat[:, 1] = np.log1p(cnt)
        cov_te = float((cnt[te] > 0).mean())
        print(f"  ligand prior: k={k}, global mean {g0:.4f}, "
              f"built from {int(src.sum()):,} train Ki rows; "
              f"covers {100 * cov_te:.1f}% of test rows")

    # ---- predicted enzyme affinity level as one input feature (18.15) ---
    # A per-enzyme oracle knowing only each test enzyme's own mean pKi scores
    # R2 +0.4368 on these rows -- the largest single signal in the project,
    # and one a target-blind model cannot express. 18.13 failed to extract it
    # from 5,690 raw GO columns; experiments/enzyme_level.py distils it to one
    # scalar, produced out of fold under cluster-aware folds so that train and
    # test rows get a feature of the SAME quality (R2 0.177 vs 0.170).
    #
    # n_obs is deliberately NOT used: for a test enzyme it counts test-fold
    # rows, which would make the feature transductive.
    level_feat = np.zeros((len(df), 1), np.float32)
    if a.enzyme_level:
        lv = pd.read_parquet(a.levels)
        m = dict(zip(lv.sequence.to_numpy(), lv.level.to_numpy()))
        g0l = float(lv.level.mean())
        vals = np.array([m.get(sq, g0l) for sq in df.sequence.to_numpy()],
                        np.float32)
        hit = np.array([sq in m for sq in df.sequence.to_numpy()])
        level_feat[:, 0] = vals - g0l
        print(f"  enzyme level: covers {100 * hit[te].mean():.1f}% of test "
              f"rows, global {g0l:.4f}, test sd "
              f"{level_feat[te, 0].std():.4f}")

    pair_key = pd.factorize(
        df.assay.astype(str) + "|" + df.endpoint.astype(str))[0]
    assay_code = pd.factorize(df.assay.astype(str))[0]

    huber = nn.HuberLoss(delta=1.0)
    yt = torch.from_numpy(y)
    res = {"test_sd": sd_te, "n_train": int(len(tr)), "n_test": int(len(te)),
           "ki_only": bool(a.ki_only), "pair_weight": a.pair_weight,
           "ligand_prior": bool(a.ligand_prior),
           "prior_k": a.prior_k if a.ligand_prior else None,
           "enzyme_level": bool(a.enzyme_level),
           "arms": {}}
    preds = {}

    fams = [x for x in a.families.split(",") if x]
    cfgs = [x for x in a.protein_configs.split(",") if x]

    go_vocab, ipr_vocab = build_vocabs(
        pd.unique(df.sequence.to_numpy()[tr]), uni, ann)
    print(f"  vocabulary from TRAIN fold: {len(go_vocab):,} GO terms, "
          f"{len(ipr_vocab):,} InterPro entries")

    for cfg in cfgs:
        P = build_protein_block(seq_u, uni, ann, cfg, go_vocab, ipr_vocab)
        Pt = torch.from_numpy(P)
        print(f"\n  protein config {cfg!r}: {P.shape[1]} dims")
        for fam in fams:
            t0 = time.time()
            R = fpstore.FamilyReader(a.fp_dir, fam)
            d_in = (R.width + P.shape[1] + len(ENDPOINTS)
                    + prior_feat.shape[1] + level_feat.shape[1])
            net = Net(d_in).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=a.lr,
                                    weight_decay=1e-4)

            # one reusable buffer: a fresh (batch x width) float32 array per
            # minibatch is the dominant allocation otherwise
            buf = np.zeros((max(a.batch * 2, 4096), R.width), np.float32)

            def feats(idx):
                fp = torch.from_numpy(R.dense(l_rows[idx], buf).copy())
                fp = torch.log1p(fp)
                return torch.cat([fp, Pt[s_rows[idx]],
                                  torch.from_numpy(ep_code[idx]),
                                  torch.from_numpy(prior_feat[idx]),
                                  torch.from_numpy(level_feat[idx])],
                                 1).to(dev)

            def predict(idx, bs=4096):
                net.eval()
                out = np.empty(len(idx), np.float32)
                with torch.no_grad():
                    for i in range(0, len(idx), bs):
                        sl = idx[i:i + bs]
                        out[i:i + bs] = net(feats(sl)).cpu().numpy()
                return out

            best = (np.inf, None)
            for ep in range(a.epochs):
                net.train()
                for b in assay_batches(assay_code, tr, a.batch,
                                       a.per_assay, rng):
                    if len(b) < 8:
                        continue
                    opt.zero_grad()
                    p = net(feats(b))
                    tgt = yt[b].to(dev)
                    loss = huber(p, tgt)
                    if a.pair_weight > 0:
                        k = torch.from_numpy(pair_key[b]).to(dev)
                        loss = loss + a.pair_weight * pairwise_loss(
                            p, tgt, k)
                    loss.backward()
                    opt.step()
                vp = predict(va)
                vr = float(np.sqrt(np.mean((vp - y[va]) ** 2)))
                if vr < best[0]:
                    best = (vr, predict(te))
                print(f"    {fam:<11} {cfg:<9} epoch {ep + 1:>2}  "
                      f"val {vr:.4f}", flush=True)

            tp = best[1]
            rmse = float(np.sqrt(np.mean((tp - y[te]) ** 2)))
            name = f"{fam}|{cfg}"
            preds[name] = tp
            res["arms"][name] = {
                "val": best[0], "test": rmse,
                "r2": 1 - (rmse / sd_te) ** 2,
                "minutes": (time.time() - t0) / 60}
            print(f"    -> {name:<22} test {rmse:.4f}  "
                  f"R2 {res['arms'][name]['r2']:+.4f}  "
                  f"({res['arms'][name]['minutes']:.1f} min)", flush=True)
            del R, net, buf

    # ---- ensemble -------------------------------------------------------
    print()
    seq_te = df.sequence.to_numpy()[te]
    groups = {}
    for i, s in enumerate(seq_te):
        groups.setdefault(s, []).append(i)
    big = [np.asarray(v) for v in groups.values() if len(v) >= 10]
    big = [v for v in big if np.ptp(y[te][v]) > 0]
    print(f"  targets with >=10 test rows and non-constant labels: {len(big)}")

    def report(name, p):
        rmse = float(np.sqrt(np.mean((p - y[te]) ** 2)))
        r2 = 1 - (rmse / sd_te) ** 2
        rs = [spearmanr(p[v], y[te][v]).statistic for v in big
              if np.ptp(p[v]) > 0]
        rs = [r for r in rs if np.isfinite(r)]
        res["arms"][name] = {"test": rmse, "r2": r2,
                             "within_target_rho": float(np.mean(rs)) if rs else None,
                             "n_targets": len(rs)}
        print(f"  {name:<34} test {rmse:.4f}   R2 {r2:+.4f}"
              + (f"   rho {np.mean(rs):+.3f}" if rs else ""))

    for cfg in cfgs:
        sel = [v for k, v in preds.items() if k.endswith("|" + cfg)]
        if len(sel) > 1:
            report(f"ensemble, {cfg}", np.mean(sel, 0))
    if len(preds) > 1:
        report("ensemble, ALL arms", np.mean(list(preds.values()), 0))

    res["targets_ge10"] = len(big)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    np.savez_compressed(a.out.with_suffix(".npz"), y=y[te], **preds)
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
