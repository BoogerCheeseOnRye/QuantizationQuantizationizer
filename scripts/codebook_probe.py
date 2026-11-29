#!/usr/bin/env python3
"""Does a multiscale residual codebook beat the per-tensor one?

The construction is borrowed from HazyResearch/ncm (Next-Concept Modeling),
whose text tokenizer is a *multiscale residual* VQ-VAE: level 0 quantises the
signal, level 1 quantises level 0's residual, and so on, with a learned blend at
each level. The Bat's weight-sharing stage is a single k-means codebook per
tensor. Two things in the NCM design could plausibly transfer:

1. **Residual stages at matched index bits.** Two codebooks of K1 and K2 entries
   cost log2(K1) + log2(K2) bits per weight — the same as one codebook of
   K1*K2 — but store K1 + K2 centroids instead of K1*K2. The reconstruction
   levels are the sumset, which is coarser than a free partition of the data.
   Whether the table saving pays for the coarser partition is measurable.
2. **One global codebook instead of one per tensor.** NCM trains a single
   codebook for the corpus; The Bat fits 169 codebooks for its 169 tensors.
   Each per-tensor table costs 4 bytes per centroid, so the tables are a real
   fraction of a small archive — and a global codebook also gives one index
   distribution to entropy-code instead of 169.

Writes docs/data/codebook.json (and a .js twin for the static pages).

Usage:
    python scripts/codebook_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from example import create_test_model  # noqa: E402
from weight_sharing import CodebookGenerator, HuffmanCoder  # noqa: E402

BITS_PER_FP32 = 32
DATA = ROOT / "docs" / "data"


def weight_tensors(model: torch.nn.Module) -> List[torch.Tensor]:
    """Every *encoded* weight tensor, flattened, in a stable order.

    Only rank-2 tensors: biases and LayerNorm parameters are passthrough in the format --
    they are stored raw, never indexed -- so pooling them into a shared codebook's fit (or
    its reconstruction) measures a scheme the codec does not have. An earlier version of
    this probe did exactly that and reported the global codebook collapsing to 0.818
    cosine; with the raw tensors excluded it is indistinguishable from per-tensor fitting.
    """
    return [
        p.detach().to(torch.float32).reshape(-1)
        for p in model.parameters()
        if p.dim() >= 2
    ]


def huffman_bits(symbols: np.ndarray, alphabet: int) -> Tuple[int, int]:
    """Bits for the coded stream and for its code-length table."""
    coder = HuffmanCoder.from_symbols(symbols.astype(np.int64), alphabet)
    _, nbits = coder.encode(symbols.astype(np.int64))
    return int(nbits), int(coder.lengths.size) * 8


def per_tensor_single(tensors: List[torch.Tensor], k: int) -> Dict[str, object]:
    gen = CodebookGenerator(k)
    bits = table_bits = 0
    rebuilt = []
    for flat in tensors:
        codebook, indices = gen.fit(flat)
        coded, lengths = huffman_bits(indices.reshape(-1).numpy(), k)
        bits += coded
        table_bits += lengths + int(codebook.numel()) * BITS_PER_FP32
        rebuilt.append(gen.reconstruct(codebook, indices))
    return _row(f"per-tensor, 1 stage K={k}", k, 1, bits, table_bits, tensors, rebuilt)


def per_tensor_residual(
    tensors: List[torch.Tensor], k1: int, k2: int
) -> Dict[str, object]:
    gen1, gen2 = CodebookGenerator(k1), CodebookGenerator(k2)
    bits = table_bits = 0
    rebuilt = []
    for flat in tensors:
        cb1, idx1 = gen1.fit(flat)
        first = gen1.reconstruct(cb1, idx1)
        residual = flat - first
        cb2, idx2 = gen2.fit(residual)
        second = gen2.reconstruct(cb2, idx2)
        for indices, k in ((idx1, k1), (idx2, k2)):
            coded, lengths = huffman_bits(indices.reshape(-1).numpy(), k)
            bits += coded
            table_bits += lengths
        table_bits += (int(cb1.numel()) + int(cb2.numel())) * BITS_PER_FP32
        rebuilt.append(first + second)
    return _row(
        f"per-tensor, 2 stages {k1}x{k2}", k1 * k2, 2, bits, table_bits, tensors, rebuilt
    )


def global_codebook(
    tensors: List[torch.Tensor], k: int, stages: int = 1, k2: int = 0
) -> Dict[str, object]:
    """One codebook fitted on a pooled sample of every tensor, used for all."""
    pooled = torch.cat(tensors).to(torch.float32)
    gen = CodebookGenerator(k, max_fit_samples=262144)
    codebook, _ = gen.fit(pooled)
    bits = table_bits = int(codebook.numel()) * BITS_PER_FP32
    rebuilt = []
    if stages == 1:
        for flat in tensors:
            indices = gen.assign(flat, codebook)
            coded, lengths = huffman_bits(indices.numpy(), k)
            bits += coded
            table_bits += lengths
            rebuilt.append(gen.reconstruct(codebook, indices))
        name = f"global, 1 stage K={k}"
    else:
        gen2 = CodebookGenerator(k2, max_fit_samples=262144)
        residuals = []
        firsts = []
        for flat in tensors:
            indices = gen.assign(flat, codebook)
            first = gen.reconstruct(codebook, indices)
            firsts.append((indices, first))
            residuals.append(flat - first)
        codebook2, _ = gen2.fit(torch.cat(residuals))
        table_bits += int(codebook2.numel()) * BITS_PER_FP32
        for (indices, first), residual in zip(firsts, residuals):
            idx2 = gen2.assign(residual, codebook2)
            for idx, alphabet in ((indices, k), (idx2, k2)):
                coded, lengths = huffman_bits(idx.numpy(), alphabet)
                bits += coded
                table_bits += lengths
            rebuilt.append(first + gen2.reconstruct(codebook2, idx2))
        name = f"global, 2 stages {k}x{k2}"
    return _row(name, k * (k2 if stages == 2 else 1), stages, bits, table_bits, tensors, rebuilt)


def global_scaled(tensors: List[torch.Tensor], k: int) -> Dict[str, object]:
    """One global codebook, on per-tensor RMS-normalised weights.

    A global codebook fitted on pooled raw weights is dominated by whichever layer
    has the largest magnitude, so small layers collapse onto one centroid. Storing
    one float32 scale per tensor (4 bytes) puts every layer on the same axis first
    and isolates whether the failure is scale heterogeneity or the sharing itself.
    """
    scales = [float(t.to(torch.float64).pow(2).mean().sqrt()) or 1.0 for t in tensors]
    normalised = [flat / s for flat, s in zip(tensors, scales)]
    pooled = torch.cat(normalised).to(torch.float32)
    gen = CodebookGenerator(k, max_fit_samples=262144)
    codebook, _ = gen.fit(pooled)
    bits = table_bits = int(codebook.numel()) * BITS_PER_FP32 + 4 * len(tensors)
    rebuilt = []
    for flat, scale in zip(normalised, scales):
        indices = gen.assign(flat, codebook)
        coded, lengths = huffman_bits(indices.numpy(), k)
        bits += coded
        table_bits += lengths
        rebuilt.append(gen.reconstruct(codebook, indices) * scale)
    return _row(f"global scaled, 1 stage K={k}", k, 1, bits, table_bits, tensors, rebuilt)


def _row(name, levels, stages, payload_bits, table_bits, originals, rebuilt):
    original = torch.cat(originals)
    approx = torch.cat([r.to(torch.float32) for r in rebuilt])
    total_bits = payload_bits + table_bits
    error = (approx - original).to(torch.float64)
    cosine = float(
        torch.nn.functional.cosine_similarity(
            approx.to(torch.float64), original.to(torch.float64), dim=0
        )
    )
    return {
        "variant": name,
        "stages": stages,
        "levels": levels,
        "index_bits": round(float(np.log2(levels)), 2),
        "total_bytes": int(round(total_bits / 8)),
        "payload_bytes": int(round(payload_bits / 8)),
        "table_bytes": int(round(table_bits / 8)),
        "bits_per_weight": round(total_bits / max(original.numel(), 1), 3),
        "cosine": round(cosine, 6),
        "rmse": float(torch.sqrt((error * error).mean())),
        "compressed_bytes": int(round(total_bits / 8)),
    }


def main() -> int:
    torch.manual_seed(0)
    model = create_test_model("small")
    tensors = weight_tensors(model)
    n_params = sum(int(t.numel()) for t in tensors)
    fp32_bytes = n_params * BITS_PER_FP32 // 8
    print(f"{len(tensors)} tensors, {n_params:,} weights, fp32 {fp32_bytes:,} B")

    rows: List[Dict[str, object]] = []
    for k in (16, 64, 256):
        rows.append(per_tensor_single(tensors, k))
    for k1, k2 in ((4, 4), (8, 8), (16, 16)):
        rows.append(per_tensor_residual(tensors, k1, k2))
    for k in (16, 64, 256):
        rows.append(global_codebook(tensors, k))
    for k1, k2 in ((4, 4), (8, 8), (16, 16)):
        rows.append(global_codebook(tensors, k1, stages=2, k2=k2))
    for k in (16, 64, 256):
        rows.append(global_scaled(tensors, k))

    for row in rows:
        row["ratio"] = round(fp32_bytes / max(int(row["total_bytes"]), 1), 3)
        print(
            f"{row['variant']:<28} {row['levels']:>4} levels  "
            f"{row['index_bits']:>5} bits  {row['total_bytes']:>9,} B  "
            f"{row['ratio']:>6}×  cos {row['cosine']:.5f}  "
            f"tables {row['table_bytes']:>7,} B"
        )

    rms = [float(t.to(torch.float64).pow(2).mean().sqrt()) for t in tensors]
    nonzero = [r for r in rms if r > 0]
    payload = {
        "model": {
            "per_tensor_rms_min_nonzero": round(min(nonzero), 6),
            "per_tensor_rms_max": round(max(rms), 6),
            "per_tensor_rms_ratio": round(max(rms) / min(nonzero), 2),
            "all_zero_tensors": sum(1 for r in rms if r == 0.0),
            "id": "mlp_random",
            "label": "MLP, default initialisation (256-512-512-256)",
            "tensors": len(tensors),
            "weights": n_params,
            "fp32_bytes": fp32_bytes,
        },
        "construction": (
            "Residual stages and global codebooks as in HazyResearch/ncm's "
            "multiscale residual VQ tokenizer: level 1 quantises level 0's residual, "
            "and one codebook may serve every tensor. Bytes are Huffman payload plus "
            "4-byte centroids and code-length tables; no archive header."
        ),
        "rows": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "codebook.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "codebook.js").write_text(
        "window.BAT_CODEBOOK = " + json.dumps(payload) + ";\n"
    )
    print(f"wrote {DATA / 'codebook.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
