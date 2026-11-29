#!/usr/bin/env python3
"""Does a Hamming-coded bit-plane buy rate, and does it beat entropy coding?

Any-Rate [27] serves 2-8 bits from one checkpoint in half-bit steps by restricting some
bit-planes of the quantised weights to extended Hamming codewords in 8-weight blocks: the
four parity positions of an (8,4) codeword are determined by the four information positions,
so that plane costs 0.5 bits per weight instead of 1. The weights are adjusted to the nearest
codeword, which perturbs the least significant level of about half of them.

Two questions are separable, and only the second is usually asked:

1. Does the half-bit construction land above the chord between the integer rates? If the
   rate-distortion curve is convex, an intermediate rate should beat linear interpolation.
2. Does it beat what entropy coding already buys at the same rate on this data? That is the
   comparison a format that already ships a Huffman coder has to make, and it is the one the
   reference design does not address.

This probe answers both on the three encoded tensors of the 526k MLP, with per-channel scales
(the codec's convention) and with every uncoded plane actually Huffman-coded, so the bits per
weight here are rates a coder could achieve rather than idealised plane counts.

Writes docs/data/bitplanes.json (and a .js twin).

Usage:
    python scripts/bitplane_probe.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from example import create_test_model  # noqa: E402
from quantization import OneBitQuantizer  # noqa: E402
from weight_sharing import HuffmanCoder  # noqa: E402

DATA = ROOT / "docs" / "data"
SCALE_BYTES = 2  # fp16 scales, as §5.30 stores them
TABLE_BYTES = 2  # code lengths for a 2-symbol alphabet, padded to bytes


def hamming_codebook() -> torch.Tensor:
    """All sixteen (8,4) extended Hamming codewords, minimum distance 4."""
    words = []
    for message in itertools.product([0, 1], repeat=4):
        m = torch.tensor(message, dtype=torch.int64)
        parity = torch.stack([
            m[0] ^ m[1] ^ m[2],
            m[0] ^ m[1] ^ m[3],
            m[0] ^ m[2] ^ m[3],
            m[1] ^ m[2] ^ m[3],
        ])
        words.append(torch.cat([m, parity]))
    return torch.stack(words)


CODEBOOK = hamming_codebook()


def huffman_bits(symbols: torch.Tensor, alphabet: int) -> int:
    values = symbols.reshape(-1).to(torch.int64).numpy()
    coder = HuffmanCoder.from_symbols(values, alphabet)
    _, nbits = coder.encode(values)
    return int(nbits)


def encoded_tensors() -> Dict[str, torch.Tensor]:
    torch.manual_seed(0)
    model = create_test_model("small")
    return {
        name: tensor.detach().float()
        for name, tensor in model.state_dict().items()
        if tensor.dim() >= 2
    }


def uniform_planes(weight: torch.Tensor, bits: int, coded_plane: bool) -> Tuple[torch.Tensor, int, int]:
    """Uniform symmetric quantiser; optionally halve the low plane with a Hamming code."""
    rows = weight.reshape(weight.shape[0], -1)
    levels = (1 << (bits - 1)) - 1
    scale = rows.abs().amax(dim=1).clamp_min(1e-12) / levels
    offset = 1 << (bits - 1)
    q = torch.round(rows / scale[:, None]).to(torch.int64) + offset
    q = q.clamp(0, (1 << bits) - 1)

    if coded_plane:
        for row in q:
            blocks = row[: row.numel() - row.numel() % 8].reshape(-1, 8)
            for block in blocks:
                distance = (CODEBOOK ^ (block & 1)).sum(dim=1)
                codeword = CODEBOOK[int(distance.argmin())]
                differs = (block & 1) != codeword
                block[differs] = (block[differs] + 1).clamp(0, (1 << bits) - 1)

    payload = 0
    for bit in range(bits):
        plane = (q >> bit) & 1
        if bit == 0 and coded_plane:
            payload += plane.numel() // 8 * 4  # four information bits per codeword
        else:
            payload += huffman_bits(plane, 2) + TABLE_BYTES * 8
    payload += int(scale.numel()) * SCALE_BYTES * 8

    values = (q - offset).to(torch.float32) * scale[:, None]
    return values.reshape(weight.shape), payload, 0


def ternary(weight: torch.Tensor, threshold: float) -> Tuple[torch.Tensor, int, int]:
    quantizer = OneBitQuantizer(threshold=threshold)
    codes, scale = quantizer.quantize_tensor(weight)
    values = codes * scale.reshape(-1, *([1] * (weight.dim() - 1)))
    payload = huffman_bits(codes + 1, 3) + TABLE_BYTES * 8
    payload += int(scale.numel()) * SCALE_BYTES * 8
    return values, payload, 0


def summarise(label: str, originals: Dict[str, torch.Tensor], rebuilt: Dict[str, torch.Tensor],
              payload_bits: int, extra_bits: int = 0) -> Dict[str, object]:
    flat_o = torch.cat([t.reshape(-1) for t in originals.values()]).double()
    flat_r = torch.cat([t.reshape(-1) for t in rebuilt.values()]).double()
    total = payload_bits + extra_bits
    cosine = torch.nn.functional.cosine_similarity(flat_r, flat_o, dim=0).item()
    rmse = float(torch.sqrt(((flat_r - flat_o) ** 2).mean()))
    return {
        "scheme": label,
        "bits_per_weight": round(total / flat_o.numel(), 3),
        "payload_bits": int(payload_bits),
        "extra_bits": int(extra_bits),
        "cosine": round(cosine, 5),
        "rmse": rmse,
    }


def main() -> int:
    tensors = encoded_tensors()
    fp32_bytes = 4 * sum(int(t.numel()) for t in tensors.values())
    rows: List[Dict[str, object]] = []

    for threshold in (0.1, 0.2):
        rebuilt, bits, extra = {}, 0, 0
        for name, tensor in tensors.items():
            values, payload, tail = ternary(tensor, threshold)
            rebuilt[name] = values
            bits += payload
            extra += tail
        rows.append(summarise(f"ternary τ = {threshold} + Huffman", tensors, rebuilt, bits, extra))

    for bits in (2, 3, 4):
        for coded in (False, True):
            rebuilt, total, extra = {}, 0, 0
            for name, tensor in tensors.items():
                values, payload, tail = uniform_planes(tensor, bits, coded)
                rebuilt[name] = values
                total += payload
                extra += tail
            label = f"int{bits}" + (" + Hamming plane" if coded else "") + " + Huffman"
            rows.append(summarise(label, tensors, rebuilt, total, extra))

    for row in rows:
        row["ratio"] = round(fp32_bytes / (row["payload_bits"] / 8), 2)
        print(
            f"{row['scheme']:<34}{row['bits_per_weight']:>7.3f} bits/w  "
            f"cos {row['cosine']:.5f}  rmse {row['rmse']:.6f}  {row['ratio']:6.2f}x"
        )

    payload = {
        "model": {"id": "mlp_random", "weights": sum(t.numel() for t in tensors.values())},
        "construction": (
            "Symmetric uniform quantisation with one max-abs scale per output channel; every "
            "uncoded bit-plane is Huffman-coded and its code-length table and the fp16 scales "
            "are counted. The Hamming variant snaps the low plane of each 8-weight block to "
            "the nearest (8,4) extended Hamming codeword and stores four information bits per "
            "block, 0.5 bits per weight."
        ),
        "rows": rows,
    }
    (DATA / "bitplanes.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "bitplanes.js").write_text("window.BAT_BITPLANES = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'bitplanes.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
