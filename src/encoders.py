"""Cache frozen ESM-2 and ChemBERTa embeddings — the upgrade from features.py.

`features.py` (Morgan fingerprints + amino-acid composition) exists so the
uncertainty claims can be settled on CPU today. This module is the real
encoder stack from stage2 §5, and it is a deliberate second step because it
needs a CUDA torch build and several GB of weights.

    pip install torch --index-url https://download.pytorch.org/whl/cu124
    pip install transformers

Embeddings are computed **once** over unique sequences and unique ligands, then
cached to .npy. With 3,732 unique sequences and 244,242 unique ligands in the
cleaned table, that is the difference between hours and days.

Sizing note for this machine: the RTX 3050 Laptop has 4 GB of VRAM. ESM-2 650M
in fp16 is ~1.3 GB of weights, which fits, but a 1,022-token sequence with a
large batch will not — hence `--batch-size 1` by default for the protein pass
and a length-sorted order so padding is minimal. 7.57% of sequences exceed the
1,022-token context and are truncated; the count is recorded in the manifest so
it can be reported.

Usage:
    python -I src/encoders.py data/processed/ki_clean.parquet --what ligand
    python -I src/encoders.py data/processed/ki_clean.parquet --what protein
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ESM2_MODEL = "facebook/esm2_t33_650M_UR50D"
CHEMBERTA_MODEL = "DeepChem/ChemBERTa-77M-MLM"
ESM2_CONTEXT = 1022


def require(where: str):
    try:
        import torch  # noqa: F401
        from transformers import AutoModel, AutoTokenizer  # noqa: F401
    except ImportError as e:
        print(f"ERROR: {where} needs torch + transformers ({e}).\n"
              "  pip install torch --index-url "
              "https://download.pytorch.org/whl/cu124\n"
              "  pip install transformers", file=sys.stderr)
        raise SystemExit(2)


def device_report():
    import torch
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"  device: cuda ({name}, {total:.1f} GB)")
        return "cuda"
    print("  device: cpu — this will be slow; a CUDA build is strongly advised")
    return "cpu"


def embed_sequences(seqs, batch_size=1, fp16=True, max_len=ESM2_CONTEXT,
                    model_name=ESM2_MODEL, threads=0):
    """Mean-pooled ESM-2 embeddings over residues, excluding padding.

    `model_name` is selectable because the 650M checkpoint is ~2.5 GB and runs
    for hours on CPU: the smaller t12_35M and t30_150M checkpoints prove the
    wiring and give a first measurement in minutes. Put each model's output in
    its own --out-dir so the caches do not clobber one another.
    """
    require("the protein pass")
    import torch
    from transformers import AutoModel, AutoTokenizer

    if threads:
        torch.set_num_threads(int(threads))
    dev = device_report()
    print(f"  model: {model_name}   torch threads {torch.get_num_threads()}")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name, torch_dtype=torch.float16 if (fp16 and dev == "cuda") else torch.float32)
    model.eval().to(dev)
    dim = model.config.hidden_size

    # length-sorted so batches pad as little as possible
    order = np.argsort([len(s) for s in seqs])
    out = np.zeros((len(seqs), dim), dtype=np.float32)
    truncated = 0
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s:s + batch_size]
            chunk = [seqs[i][:max_len] for i in idx]
            truncated += sum(1 for i in idx if len(seqs[i]) > max_len)
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=max_len)
            enc = {k: v.to(dev) for k, v in enc.items()}
            hs = model(**enc).last_hidden_state  # (B, L, D)
            m = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            out[idx] = pooled.float().cpu().numpy()
            if s % (batch_size * 25) == 0:
                done = s + len(idx)
                rate = done / max(time.time() - t0, 1e-9)
                print(f"    {done:,}/{len(seqs):,}  {rate:.1f}/s  "
                      f"eta {(len(seqs) - done) / max(rate, 1e-9) / 60:.1f} min",
                      flush=True)
    return out, {"dim": int(dim), "truncated": int(truncated),
                 "model": model_name, "seconds": round(time.time() - t0, 1)}


def embed_ligands(smiles, batch_size=256, fp16=True):
    """Mean-pooled ChemBERTa embeddings."""
    require("the ligand pass")
    import torch
    from transformers import AutoModel, AutoTokenizer

    dev = device_report()
    tok = AutoTokenizer.from_pretrained(CHEMBERTA_MODEL)
    model = AutoModel.from_pretrained(
        CHEMBERTA_MODEL,
        torch_dtype=torch.float16 if (fp16 and dev == "cuda") else torch.float32)
    model.eval().to(dev)
    dim = model.config.hidden_size

    out = np.zeros((len(smiles), dim), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(smiles), batch_size):
            chunk = smiles[s:s + batch_size]
            enc = tok(list(chunk), return_tensors="pt", padding=True,
                      truncation=True, max_length=256)
            enc = {k: v.to(dev) for k, v in enc.items()}
            hs = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(hs.dtype)
            pooled = (hs * m).sum(1) / m.sum(1).clamp(min=1)
            out[s:s + len(chunk)] = pooled.float().cpu().numpy()
            if s % (batch_size * 100) == 0:
                rate = (s + len(chunk)) / max(time.time() - t0, 1e-9)
                print(f"    {s + len(chunk):,}/{len(smiles):,}  {rate:.0f}/s",
                      flush=True)
    return out, {"dim": int(dim), "model": CHEMBERTA_MODEL,
                 "seconds": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path", type=Path, nargs="?",
                    default=ROOT / "data" / "processed" / "ki_clean.parquet")
    ap.add_argument("--what", choices=["protein", "ligand", "both"], default="both")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "embeddings")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="0 picks a default per pass (1 protein, 256 ligand)")
    ap.add_argument("--limit", type=int, default=0,
                    help="embed only the first N unique items, for a smoke test")
    ap.add_argument("--model", default=ESM2_MODEL,
                    help="protein checkpoint; the smaller esm2_t12_35M_UR50D "
                         "and esm2_t30_150M_UR50D prove the path in minutes")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch CPU threads (0 = leave torch's default)")
    args = ap.parse_args()

    if not args.path.exists():
        print(f"ERROR: {args.path} not found. Run src/preprocess.py first.",
              file=sys.stderr)
        return 2

    df = pd.read_parquet(args.path, columns=["sequence", "smiles"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.json"
    manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest_path.exists() else {})

    if args.what in ("protein", "both"):
        seqs = list(dict.fromkeys(df["sequence"].dropna()))
        if args.limit:
            seqs = seqs[:args.limit]
        print(f"  {len(seqs):,} unique sequences")
        emb, meta = embed_sequences(seqs, args.batch_size or 1,
                                    model_name=args.model,
                                    threads=args.threads)
        np.save(args.out_dir / "protein.npy", emb)
        (args.out_dir / "protein_keys.json").write_text(
            json.dumps(seqs), encoding="utf-8")
        manifest["protein"] = meta | {"n": len(seqs)}
        print(f"  -> {args.out_dir / 'protein.npy'}  {emb.shape}")

    if args.what in ("ligand", "both"):
        ligs = list(dict.fromkeys(df["smiles"].dropna()))
        if args.limit:
            ligs = ligs[:args.limit]
        print(f"  {len(ligs):,} unique ligands")
        emb, meta = embed_ligands(ligs, args.batch_size or 256)
        np.save(args.out_dir / "ligand.npy", emb)
        (args.out_dir / "ligand_keys.json").write_text(
            json.dumps(ligs), encoding="utf-8")
        manifest["ligand"] = meta | {"n": len(ligs)}
        print(f"  -> {args.out_dir / 'ligand.npy'}  {emb.shape}")

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"  manifest -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
