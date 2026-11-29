#!/usr/bin/env python3
"""Is codebook sharing bad, or was it the way §5.28 normalised?

Section 5.28 measured one global codebook fitted on raw pooled weights (cosine 0.818) and
one fitted after dividing each *tensor* by its RMS (0.99984), both worse than per-tensor
codebooks at the same bytes. That leaves a gap: a single scalar per tensor cannot undo the
difference between a layer whose weights are spread over [-1, 1] and one whose weights are
spread over [-0.02, 0.02] in a different *shape*. Deep Compression's scheme — one codebook
for the whole model plus a per-channel scale — normalises each output channel separately,
which the codec already does for ternary mode and does not do for codebook mode.

So this probe compares three constructions at matched codebook size:

1. **per-tensor**: the shipped codebook mode, signed k-means per tensor, no scales;
2. **global + per-tensor scale**: §5.28's best attempt, one scalar per tensor;
3. **global + per-channel scale**: one codebook for the model, one fp16 scale per output
   channel, which is the Deep Compression construction.

Bytes are counted the way the format stores them: per-layer Huffman payload, one codebook
table per table actually stored, and 2 bytes per scale where scales are stored.

Writes docs/data/shared_codebook.json (and a .js twin).

Usage:
    python scripts/shared_codebook_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from example import create_test_model  # noqa: E402
from weight_sharing import CodebookGenerator, HuffmanCoder  # noqa: E402

DATA = ROOT / "docs" / "data"
BITS_PER_FP32 = 32
SCALE_BYTES = 2  # fp16 scales, as §5.30 stores them


def huffman_bits(symbols: np.ndarray, alphabet: int) -> Tuple[int, int]:
    coder = HuffmanCoder.from_symbols(symbols.astype(np.int64), alphabet)
    _, nbits = coder.encode(symbols.astype(np.int64))
    return int(nbits), int(coder.lengths.size) * 8


def weights(model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    out = {}
    for name, tensor in model.state_dict().items():
        tensor = tensor.detach().float()
        if tensor.dim() >= 2:
            out[name] = tensor.reshape(tensor.shape[0], -1)
    return out


def per_tensor(w: Dict[str, torch.Tensor], k: int) -> Dict[str, object]:
    gen = CodebookGenerator(k)
    payload = tables = 0
    rebuilt = {}
    for name, tensor in w.items():
        codebook, indices = gen.fit(tensor)
        coded, lengths = huffman_bits(indices.reshape(-1).numpy(), k)
        payload += coded
        tables += lengths + int(codebook.numel()) * BITS_PER_FP32
        rebuilt[name] = gen.reconstruct(codebook, indices)
    return summarise(f"per-tensor, K={k}", w, rebuilt, payload, tables, 0)


def global_scaled(w: Dict[str, torch.Tensor], k: int, per_channel: bool) -> Dict[str, object]:
    if per_channel:
        scales = {name: tensor.abs().amax(dim=1).clamp_min(1e-12) for name, tensor in w.items()}
        normalised = {name: w[name] / scales[name][:, None] for name in w}
    else:
        scales = {name: tensor.pow(2).mean().sqrt().clamp_min(1e-12) for name, tensor in w.items()}
        normalised = {name: w[name] / scales[name] for name in w}

    gen = CodebookGenerator(k, max_fit_samples=262144)
    pooled = torch.cat([t.reshape(-1) for t in normalised.values()])
    codebook, _ = gen.fit(pooled)

    payload = tables = 0
    rebuilt = {}
    scale_bytes = 0
    for name, tensor in normalised.items():
        indices = gen.assign(tensor.reshape(-1), codebook)
        coded, lengths = huffman_bits(indices.numpy(), k)
        payload += coded
        tables += lengths
        scale = scales[name]
        scale_bytes += int(scale.numel()) * SCALE_BYTES
        values = gen.reconstruct(codebook, indices).reshape(tensor.shape)
        rebuilt[name] = values * (scale[:, None] if per_channel else scale)
    tables += int(codebook.numel()) * BITS_PER_FP32
    label = f"global {'per-channel' if per_channel else 'per-tensor'} scale, K={k}"
    return summarise(label, w, rebuilt, payload, tables, scale_bytes)


def summarise(label, originals, rebuilt, payload_bits, table_bits, scale_bytes):
    flat_o = torch.cat([t.reshape(-1) for t in originals.values()]).double()
    flat_r = torch.cat([t.reshape(-1).float() for t in rebuilt.values()]).double()
    total_bits = payload_bits + table_bits + scale_bytes * 8
    cosine = torch.nn.functional.cosine_similarity(flat_r, flat_o, dim=0).item()
    rmse = float(torch.sqrt(((flat_r - flat_o) ** 2).mean()))
    return {
        "variant": label,
        "codebook_size": None,
        "total_bytes": int(round(total_bits / 8)),
        "payload_bytes": int(round(payload_bits / 8)),
        "table_bytes": int(round(table_bits / 8)),
        "scale_bytes": int(scale_bytes),
        "bits_per_weight": round(total_bits / flat_o.numel(), 3),
        "cosine": round(cosine, 6),
        "rmse": rmse,
    }


def main() -> int:
    torch.manual_seed(0)
    model = create_test_model("small")
    w = weights(model)
    fp32_bytes = 4 * sum(int(t.numel()) for t in w.values())

    rows: List[Dict[str, object]] = []
    for k in (16, 64, 256):
        rows.append(per_tensor(w, k))
        rows.append(global_scaled(w, k, per_channel=False))
        rows.append(global_scaled(w, k, per_channel=True))

    for row in rows:
        row["ratio"] = round(fp32_bytes / max(int(row["total_bytes"]), 1), 2)
        print(
            f"{row['variant']:<34} {row['total_bytes']:>8,} B  {row['ratio']:6.2f}x  "
            f"cos {row['cosine']:.5f}  rmse {row['rmse']:.6f}  "
            f"(tables {row['table_bytes']:>5,}, scales {row['scale_bytes']:>5,})"
        )

    payload = {
        "model": {"id": "mlp_random", "weights": 524_288, "fp32_bytes": fp32_bytes},
        "construction": (
            "one codebook for the model, weights divided by a scale first: per channel "
            "(Deep Compression's construction) or per tensor (§5.28). Bytes include the "
            "Huffman payload, every codebook table stored and 2 bytes per stored scale."
        ),
        "rows": rows,
    }
    (DATA / "shared_codebook.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "shared_codebook.js").write_text(
        "window.BAT_SHARED = " + json.dumps(payload) + ";\n"
    )
    print(f"wrote {DATA / 'shared_codebook.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
