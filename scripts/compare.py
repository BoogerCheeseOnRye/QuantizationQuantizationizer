#!/usr/bin/env python3
"""Compare quantisation levels and storage architectures on the same weights.

Every row is measured here, on the same two models and the same metric, so the
comparison is like-for-like: reconstructed weights give cosine and RMSE, and
payload accounting gives bits per weight and a ratio against FP32. The rows
correspond to published schemes -- fixed-width integer quantisation, Deep
Compression-style codebooks with Huffman coding, sparse CSR storage, low-rank
factorisation -- but the numbers are this repository's measurements, not the
other papers' benchmarks.

Payload accounting, per row, over every tensor in the state dict:

* quantised rows: ``n * bits`` for the codes, plus 32 bits per channel scale,
  plus the code-length table when Huffman coding is used;
* verbatim tensors (biases, LayerNorm): 32 bits per element in every row, as in
  the main tables, so the rows stay comparable to Tables 1 and 2;
* sparse rows: 16-bit values plus 32-bit indices per surviving weight;
* low-rank rows: 32-bit factors.

The container overhead of the ``.thebat`` format is excluded, which makes these
ratios slightly better than the archive ratios in Table 1.

Usage:
    python scripts/compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analysis import cosine_similarity, rmse  # noqa: E402
from make_report import build_models  # noqa: E402
from quantization import UniformQuantizer, flatten_out_channels  # noqa: E402
from weight_sharing import HuffmanCoder, ModelCompressor  # noqa: E402

SPARSE_SPARSITY = 0.9
LOW_RANK = 16


def encoded_names(state) -> List[str]:
    compressor = ModelCompressor()
    return [name for name, t in state.items() if compressor._should_encode(t)]


class Accumulator:
    """Weighted aggregate of cosine, squared error and stored bits."""

    def __init__(self) -> None:
        self.numel = 0
        self.sq_err = 0.0
        self.cos = 0.0
        self.bits = 0.0
        self.nonzero_fraction = 0.0

    def add(self, rebuilt: torch.Tensor, original: torch.Tensor, bits: float) -> None:
        n = int(original.numel())
        self.numel += n
        self.bits += bits
        self.cos += cosine_similarity(rebuilt, original) * n
        self.sq_err += (rmse(rebuilt, original) ** 2) * n
        self.nonzero_fraction += float((rebuilt != 0).float().mean().item()) * n

    def result(self) -> Dict[str, float]:
        numel = max(self.numel, 1)
        bits_per_weight = self.bits / numel
        return {
            "cosine": self.cos / numel,
            "rmse": (self.sq_err / numel) ** 0.5,
            "bits_per_weight": bits_per_weight,
            "ratio": 32.0 / bits_per_weight,
            "nonzero_fraction": self.nonzero_fraction / numel,
        }


def raw_bits(state, names: List[str]) -> float:
    """Bits for the tensors every scheme stores verbatim."""
    return float(sum(state[name].numel() for name in state if name not in names) * 32)


def uniform_row(state, names, bits: int, huffman: bool) -> Dict[str, float]:
    quantizer = UniformQuantizer(bits)
    acc = Accumulator()
    alphabet = 2 ** bits
    for name in names:
        weight = state[name].detach().to(torch.float32)
        codes, scale = quantizer.quantize_tensor(weight)
        rebuilt = quantizer.dequantize(codes, scale)
        if bits == 1:
            # {-1, +1} -> {0, 1}; the general shift would leave the alphabet.
            levels = ((flatten_out_channels(codes) + 1) // 2).to(torch.int64).numpy()
        else:
            levels = (flatten_out_channels(codes) + quantizer.qmax).to(torch.int64).numpy()
        if huffman:
            coder = HuffmanCoder.from_symbols(levels, alphabet)
            _, nbits = coder.encode(levels)
            payload = float(nbits) + float(len(coder.lengths) * 8)
        else:
            payload = float(levels.size * bits)
        acc.add(rebuilt, weight, payload + float(scale.numel() * 32))
    acc.bits += raw_bits(state, names)
    result = acc.result()
    result["scheme"] = f"int{bits}" + (" + Huffman" if huffman else "")
    return result


def compressor_row(state, names, label: str, **config) -> Dict[str, float]:
    compressor = ModelCompressor(**config)
    artifact = compressor.compress(state)["artifact"]
    rebuilt = compressor.decompress(artifact)
    acc = Accumulator()
    for name in state:
        acc.add(rebuilt[name], state[name], float(artifact["layers"][name].get("payload_bits", 0)))
    result = acc.result()
    result["scheme"] = label
    return result


def sparse_row(state, names, sparsity: float = SPARSE_SPARSITY) -> Dict[str, float]:
    acc = Accumulator()
    for name in names:
        weight = state[name].detach().to(torch.float32)
        flat = flatten_out_channels(weight)
        kept = max(1, int(round((1.0 - sparsity) * flat.numel())))
        threshold = torch.topk(flat.abs().reshape(-1), kept).values.min()
        mask = flat.abs() >= threshold
        # Values are stored as FP16, indices as int32, the usual CSR-style pair.
        stored = (flat * mask).to(torch.float16).to(torch.float32)
        rebuilt = stored.reshape(weight.shape)
        bits = float(kept * (16 + 32))
        acc.add(rebuilt, weight, bits)
    acc.bits += raw_bits(state, names)
    result = acc.result()
    result["scheme"] = f"sparse {int(sparsity * 100)}% (fp16 + int32)"
    return result


def low_rank_row(state, names, rank: int = LOW_RANK) -> Dict[str, float]:
    acc = Accumulator()
    for name in names:
        weight = state[name].detach().to(torch.float32)
        flat = flatten_out_channels(weight)
        u, s, vh = torch.linalg.svd(flat, full_matrices=False)
        r = min(rank, flat.shape[0], flat.shape[1])
        rebuilt = ((u[:, :r] * s[:r]) @ vh[:r]).reshape(weight.shape)
        bits = float(r * (flat.shape[0] + flat.shape[1]) * 32)
        acc.add(rebuilt, weight, bits)
    acc.bits += raw_bits(state, names)
    result = acc.result()
    result["scheme"] = f"low-rank r={rank}"
    return result


def reference_row(state, names, dtype: torch.dtype, label: str) -> Dict[str, float]:
    acc = Accumulator()
    width = 32 if dtype == torch.float32 else 16
    for name in names:
        weight = state[name].detach().to(torch.float32)
        rebuilt = weight.to(dtype).to(torch.float32)
        acc.add(rebuilt, weight, float(weight.numel() * width))
    acc.bits += raw_bits(state, names)
    result = acc.result()
    result["scheme"] = label
    return result


def model_rows(state) -> List[Dict[str, float]]:
    names = encoded_names(state)
    rows = [
        reference_row(state, names, torch.float32, "FP32 (baseline)"),
        reference_row(state, names, torch.float16, "FP16"),
    ]
    for bits in (8, 4, 3, 2, 1):
        rows.append(uniform_row(state, names, bits, huffman=False))
        rows.append(uniform_row(state, names, bits, huffman=True))
    rows.append(compressor_row(state, names, "ternary + Huffman (this repo)", threshold=0.1))
    rows.append(
        compressor_row(
            state, names, "codebook K=16 + Huffman (this repo)", mode="codebook", codebook_size=16
        )
    )
    rows.append(sparse_row(state, names))
    rows.append(low_rank_row(state, names))
    return rows


def main() -> int:
    payload: Dict[str, object] = {
        "generated_by": "scripts/compare.py",
        "accounting": "payload bits, container excluded",
        "models": [],
    }
    for entry in build_models():
        state = entry["model"].state_dict()
        rows = model_rows(state)
        payload["models"].append(
            {"id": entry["id"], "label": entry["label"], "params": entry["params"], "rows": rows}
        )

    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "comparison.js").write_text(
        "window.BAT_COMPARISON = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )

    for model in payload["models"]:
        print(f"\n== {model['id']} ({model['params']:,} params) ==")
        print(f"{'scheme':<36}{'bits/w':>8}{'ratio':>8}{'cosine':>9}{'rmse':>10}")
        for row in model["rows"]:
            print(
                f"{row['scheme']:<36}{row['bits_per_weight']:>8.2f}"
                f"{row['ratio']:>7.2f}x{row['cosine']:>9.4f}{row['rmse']:>10.5f}"
            )
    print("\nwrote docs/data/comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
