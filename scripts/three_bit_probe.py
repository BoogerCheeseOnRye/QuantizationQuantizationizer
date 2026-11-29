#!/usr/bin/env python3
"""Three bits, and whether a stock kernel can eat them.

§5.37 conceded four bits to the integer format and left one case open: below four bits no stock
format has levels to spare, so that is where a k-means codebook should win. This probe tests the
claim at 3 bits, and tests the second half of it too — what happens at inference time.

Three-bit weights can be packed into a 3-bit-per-weight stream and unpacked at load into int8, which
a stock INT8 kernel consumes. That is a *loading* trick rather than a compute trick: 2.67x smaller at
rest, int8 in use, one unpack per layer per process. Whether it is worth doing is a measurement of
unpack cost against the GEMM it feeds, and that is what this script reports.

Usage:
    python scripts/three_bit_probe.py
Writes docs/data/three_bit.json (and a .js twin).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import DigitMLP, accuracy, dataset, train  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
GROUP = 32
REPEATS = 25


def timeit(fn, repeats: int = REPEATS) -> float:
    fn()
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - started)
    return best


def groupwise_int3(weight: torch.Tensor, group: int = GROUP) -> Tuple[torch.Tensor, int]:
    """Symmetric 3-bit: 8 levels (-4..3 scaled), one fp16 scale per group of 32."""
    flat = weight.reshape(-1)
    pad = (-flat.numel()) % group
    if pad:
        flat = torch.cat([flat, torch.zeros(pad)])
    blocks = flat.reshape(-1, group)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-8) / 3.5
    codes = torch.round(blocks / scales.unsqueeze(1)).clamp(-4, 3)
    restored = (codes * scales.unsqueeze(1)).reshape(-1)[: weight.numel()].reshape(weight.shape)
    packed_bytes = (codes.numel() * 3 + 7) // 8 + scales.numel() * 2
    return restored, int(packed_bytes)


def pack_3bit(codes: np.ndarray) -> np.ndarray:
    """Pack signed 3-bit values (-4..3) into a byte stream, 8 values per 3 bytes."""
    unsigned = (codes.astype(np.int16) + 4).astype(np.uint8)  # 0..7
    flat = unsigned.reshape(-1)
    pad = (-flat.size) % 8
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    groups = flat.reshape(-1, 8).astype(np.uint16)
    words = np.zeros(groups.shape[0], dtype=np.uint32)
    for index in range(8):
        words |= groups[:, index].astype(np.uint32) << (3 * index)  # 24 bits used
    out = np.empty((words.size, 3), dtype=np.uint8)
    out[:, 0] = words & 0xFF
    out[:, 1] = (words >> 8) & 0xFF
    out[:, 2] = (words >> 16) & 0xFF
    return out.reshape(-1)


def unpack_3bit(packed: np.ndarray, count: int) -> np.ndarray:
    words = (packed.reshape(-1, 3).astype(np.uint32) << np.array([0, 8, 16], dtype=np.uint32)).sum(axis=1)
    out = np.empty((words.size, 8), dtype=np.uint8)
    for index in range(8):
        out[:, index] = (words >> (3 * index)) & 0x7
    return out.reshape(-1)[:count].astype(np.int16) - 4


def quantise_state(state: Dict[str, torch.Tensor]) -> Tuple[Dict[str, torch.Tensor], int]:
    out, total = {}, 0
    for name, tensor in state.items():
        if tensor.dim() >= 2 and tensor.numel() >= 64:
            restored, used = groupwise_int3(tensor)
            out[name] = restored
            total += used
        else:
            out[name] = tensor.clone()
            total += tensor.numel() * 4
    return out, total


def cosine(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor]) -> float:
    left = torch.cat([a[k].float().reshape(-1) for k in a])
    right = torch.cat([b[k].float().reshape(-1) for k in b])
    return float(torch.nn.functional.cosine_similarity(left, right, dim=0))


def main() -> int:
    torch.set_num_threads(1)
    data = dataset()
    model = train(data, 3, seed=0)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    baseline = accuracy(model, data["x_test"], data["y_test"])
    fp32_bytes = sum(v.numel() * 4 for v in state.values())
    print(f"baseline {baseline:.4f}, fp32 {fp32_bytes:,} B")

    quality = []

    compressor = ModelCompressor(mode="codebook", codebook_size=8)
    artifact = compressor.compress(state)["artifact"]
    restored = compressor.decompress(artifact)
    clone = DigitMLP()
    clone.load_state_dict({k: v.float() for k, v in restored.items()})
    codebook_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
    quality.append({
        "scheme": "k-means codebook, 8 entries (this paper)",
        "bits_per_weight": 3.0,
        "archive_bytes": int(codebook_bytes),
        "ratio": round(fp32_bytes / codebook_bytes, 2),
        "accuracy": round(accuracy(clone, data["x_test"], data["y_test"]), 4),
        "cosine": round(cosine(restored, state), 5),
        "note": "3-bit indices, Huffman-coded, codebook shared per tensor",
    })
    print(f"  codebook 8   {codebook_bytes:>8,} B  acc {quality[-1]['accuracy']:.4f}")

    quantised, size = quantise_state(state)
    clone = DigitMLP()
    clone.load_state_dict(quantised)
    quality.append({
        "scheme": f"groupwise int3, group {GROUP} (8 levels)",
        "bits_per_weight": 3.0,
        "archive_bytes": int(size),
        "ratio": round(fp32_bytes / size, 2),
        "accuracy": round(accuracy(clone, data["x_test"], data["y_test"]), 4),
        "cosine": round(cosine(quantised, state), 5),
        "note": "3 bits + one fp16 scale per group; consumable only after unpacking to int8",
    })
    print(f"  groupwise 3  {size:>8,} B  acc {quality[-1]['accuracy']:.4f}")

    # ---- packing cost and what it buys at inference --------------------------
    features, outputs = 1024, 768
    weight = torch.randn(outputs, features) * 0.05
    codes = torch.round(weight / (weight.abs().amax() / 3.5)).clamp(-4, 3).numpy()
    packed = pack_3bit(codes)
    unpacked = unpack_3bit(packed, codes.size)
    assert np.array_equal(unpacked.reshape(codes.shape), codes), "3-bit packing is not lossless"

    pack_seconds = timeit(lambda: pack_3bit(codes), 10)
    unpack_seconds = timeit(lambda: unpack_3bit(packed, codes.size), 10)

    activation = torch.randn(256, features)
    dense = torch.nn.Linear(features, outputs, bias=False)
    with torch.no_grad():
        dense.weight.copy_(weight)
    int8_weight = torch.round(weight / (weight.abs().amax() / 127.0)).clamp(-127, 127)
    dynamic = torch.ao.nn.quantized.dynamic.Linear(features, outputs, dtype=torch.qint8)
    dynamic.set_weight_bias(
        torch.quantize_per_channel(int8_weight, torch.full((outputs,), weight.abs().amax() / 127.0),
                                   torch.zeros(outputs, dtype=torch.int64), 0, torch.qint8), None)

    with torch.no_grad():
        fp32_seconds = timeit(lambda: dense(activation))
        int8_seconds = timeit(lambda: dynamic(activation))

    flops = 2 * activation.shape[0] * features * outputs
    packing = {
        "shape": [outputs, features],
        "pack_ms": round(pack_seconds * 1000, 2),
        "unpack_ms": round(unpack_seconds * 1000, 2),
        "packed_bytes": int(packed.nbytes),
        "int8_bytes": int(int8_weight.numel()),
        "storage_factor": round(int8_weight.numel() / packed.nbytes, 2),
        "fp32_ms": round(fp32_seconds * 1000, 3),
        "int8_ms": round(int8_seconds * 1000, 3),
        "int8_speedup": round(fp32_seconds / int8_seconds, 2),
        "fp32_gflops": round(flops / fp32_seconds / 1e9, 1),
        "inferences_to_amortise": int(round(unpack_seconds / int8_seconds + 1)),
        "threads": 1,
    }
    print(f"  pack {packing['pack_ms']} ms, unpack {packing['unpack_ms']} ms, "
          f"int8 {packing['int8_ms']} ms vs fp32 {packing['fp32_ms']} ms "
          f"= {packing['int8_speedup']}x")

    payload = {
        "task": "MNIST 784-128-10, 3 epochs, seed 0; weight shape 768x1024",
        "baseline_accuracy": round(baseline, 4),
        "fp32_bytes": int(fp32_bytes),
        "quality": quality,
        "packing": packing,
    }
    (DATA / "three_bit.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "three_bit.js").write_text("window.BAT_THREE_BIT = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'three_bit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
