#!/usr/bin/env python3
"""The industry format against this one, at the same 4 bits per weight.

Groupwise integer quantisation is what every deployment stack actually consumes: a scale (and often
a zero point) per group of 32–128 weights, integer codes, and an INT8/INT4 GEMM that already exists
in cuBLAS-class libraries and in PyTorch's CPU kernels. This paper has spent 37 sections on k-means
codebooks and Huffman coding without once asking whether the standard format is better at the same
bit width, or whether its speed advantage is real on a machine we can measure.

Both questions here:

  quality   codebook-16 vs groupwise int4 vs per-tensor int4, same classifier, same 4 bits,
            accuracy after round-trip and bytes on disk.
  speed     a stock dynamic-INT8 linear layer against fp32 BLAS, on this CPU, best of N.

Usage:
    python scripts/groupwise_probe.py
Writes docs/data/groupwise.json (and a .js twin).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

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


def groupwise_int4(weight: torch.Tensor, group: int = GROUP) -> Tuple[torch.Tensor, int]:
    """Symmetric 4-bit with one fp16 scale per group of `group` weights, row-major."""
    flat = weight.reshape(-1)
    pad = (-flat.numel()) % group
    if pad:
        flat = torch.cat([flat, torch.zeros(pad)])
    blocks = flat.reshape(-1, group)
    scales = blocks.abs().amax(dim=1).clamp_min(1e-8) / 7.0
    codes = torch.round(blocks / scales.unsqueeze(1)).clamp(-8, 7)
    restored = (codes * scales.unsqueeze(1)).reshape(-1)[: weight.numel()].reshape(weight.shape)
    bytes_used = (codes.numel() * 4 + 7) // 8 + scales.numel() * 2
    return restored, int(bytes_used)


def per_channel_int8(weight: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """The format the dynamic-INT8 kernel below actually consumes: one fp32 scale per row."""
    if weight.dim() < 2:
        return per_tensor_int4(weight)
    rows = weight.reshape(weight.shape[0], -1)
    scales = rows.abs().amax(dim=1).clamp_min(1e-8) / 127.0
    codes = torch.round(rows / scales.unsqueeze(1)).clamp(-127, 127)
    restored = (codes * scales.unsqueeze(1)).reshape(weight.shape)
    return restored, int(codes.numel() + scales.numel() * 4)


def per_tensor_int4(weight: torch.Tensor) -> Tuple[torch.Tensor, int]:
    scale = weight.abs().max().clamp_min(1e-8) / 7.0
    codes = torch.round(weight / scale).clamp(-8, 7)
    bytes_used = (codes.numel() * 4 + 7) // 8 + 4
    return codes * scale, int(bytes_used)


def quantise_state(state: Dict[str, torch.Tensor], scheme: str) -> Tuple[Dict[str, torch.Tensor], int]:
    out, total = {}, 0
    for name, tensor in state.items():
        if tensor.dim() >= 2 and tensor.numel() >= 64:
            if scheme == "groupwise":
                restored, used = groupwise_int4(tensor)
            elif scheme == "channel_int8":
                restored, used = per_channel_int8(tensor)
            else:
                restored, used = per_tensor_int4(tensor)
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

    rows = []

    # --- this paper's format -------------------------------------------------
    compressor = ModelCompressor(mode="codebook", codebook_size=16)
    artifact = compressor.compress(state)["artifact"]
    restored = compressor.decompress(artifact)
    clone = DigitMLP()
    clone.load_state_dict({k: v.float() for k, v in restored.items()})
    codebook_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
    rows.append({
        "scheme": "k-means codebook, 16 entries (this paper)",
        "bits_per_weight": 4.0,
        "archive_bytes": int(codebook_bytes),
        "ratio": round(fp32_bytes / codebook_bytes, 2),
        "accuracy": round(accuracy(clone, data["x_test"], data["y_test"]), 4),
        "cosine": round(cosine(restored, state), 5),
        "note": "Huffman-coded indices; the codebook is shared by the whole tensor",
    })
    print(f"  codebook 16      {codebook_bytes:>8,} B  acc {rows[-1]['accuracy']:.4f}")

    # --- the industry format -------------------------------------------------
    for scheme, label, bits in (("groupwise", f"groupwise int4, group {GROUP} (industry)", 4.0),
                                ("per_tensor", "per-tensor int4", 4.0),
                                ("channel_int8", "per-channel int8 (what INT8 kernels eat)", 8.0)):
        quantised, size = quantise_state(state, scheme)
        clone = DigitMLP()
        clone.load_state_dict(quantised)
        rows.append({
            "scheme": label,
            "bits_per_weight": bits,
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "accuracy": round(accuracy(clone, data["x_test"], data["y_test"]), 4),
            "cosine": round(cosine(quantised, state), 5),
            "note": ("4 bits + one fp16 scale per group" if scheme == "groupwise"
                     else "8 bits + one fp32 scale per output row" if scheme == "channel_int8"
                     else "4 bits + one fp32 scale for the tensor"),
        })
        print(f"  {label:<32} {size:>8,} B  acc {rows[-1]['accuracy']:.4f}")

    # --- speed: a stock INT8 linear against fp32, on this CPU ----------------
    features, outputs = 1024, 768
    activation = torch.randn(256, features)
    weight = torch.randn(outputs, features) * 0.05
    bias = torch.zeros(outputs)

    dense = torch.nn.Linear(features, outputs, bias=True)
    with torch.no_grad():
        dense.weight.copy_(weight)
        dense.bias.copy_(bias)
    dynamic = torch.ao.nn.quantized.dynamic.Linear(features, outputs, dtype=torch.qint8)
    dynamic.set_weight_bias(
        torch.quantize_per_channel(
            weight, torch.ones(outputs), torch.zeros(outputs, dtype=torch.int64),
            0, torch.qint8),
        bias)

    with torch.no_grad():
        fp32_seconds = timeit(lambda: dense(activation))
        int8_seconds = timeit(lambda: dynamic(activation))

    flops = 2 * activation.shape[0] * features * outputs
    speed = {
        "shape": [256, features, outputs],
        "fp32_ms": round(fp32_seconds * 1000, 3),
        "int8_ms": round(int8_seconds * 1000, 3),
        "speedup": round(fp32_seconds / int8_seconds, 2),
        "fp32_gflops": round(flops / fp32_seconds / 1e9, 1),
        "int8_gflops": round(flops / int8_seconds / 1e9, 1),
        "threads": 1,
    }
    print(f"  stock dynamic-INT8 linear: {speed['int8_ms']} ms vs fp32 {speed['fp32_ms']} ms "
          f"= {speed['speedup']}x")

    payload = {
        "task": "MNIST 784-128-10, 3 epochs, seed 0; orbit shapes 256x1024 by 1024x768",
        "baseline_accuracy": round(baseline, 4),
        "fp32_bytes": int(fp32_bytes),
        "quality": rows,
        "speed": speed,
    }
    (DATA / "groupwise.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "groupwise.js").write_text("window.BAT_GROUPWISE = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'groupwise.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
