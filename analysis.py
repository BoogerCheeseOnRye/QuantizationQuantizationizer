"""Analytic quantities used to check the compressor against its theory.

Everything here is independent of the codec: the functions operate on the
original weights and on the codes/scales stored in an archive, so comparing the
two paths is a genuine cross-check rather than a tautology.

Symbols follow ``docs/paper.html``:

    s_i      per-output-channel scale
    q        ternary codes in {-1, 0, +1}
    H(X)     Shannon entropy of the code alphabet in bits/symbol
"""
from __future__ import annotations

import math
from typing import Dict, Mapping, Sequence

import numpy as np
import torch

from quantization import BITS_PER_FP32, flatten_out_channels
from weight_sharing import ModelCompressor


def rmse(original: torch.Tensor, rebuilt: torch.Tensor) -> float:
    """Root-mean-square error between two tensors of equal shape."""
    difference = rebuilt.to(torch.float64) - original.to(torch.float64)
    return float(torch.sqrt(difference.pow(2).mean()))


def cosine_similarity(original: torch.Tensor, rebuilt: torch.Tensor) -> float:
    """Cosine similarity, with identical-zero tensors defined as 1.0.

    A zero tensor has no direction, so plain cosine is undefined. Reporting 0.0
    there is misleading when the tensor was reproduced exactly (for example a
    LayerNorm bias initialised to zero), so exact equality wins.
    """
    left = original.to(torch.float64).reshape(-1)
    right = rebuilt.to(torch.float64).reshape(-1)
    denominator = float(left.norm() * right.norm())
    if denominator == 0.0:
        return 1.0 if torch.equal(left, right) else 0.0
    return float(torch.dot(left, right)) / denominator


def channel_optimal_scale(
    weight: torch.Tensor, ternary: torch.Tensor
) -> torch.Tensor:
    """Least-squares optimal scale for a fixed ternary support and sign pattern.

    Minimising ``||w - s q||^2`` over ``s`` gives ``s* = (q . w) / (q . q)``.
    Channels whose codes are all zero keep their mean magnitude as the scale
    (their reconstruction is zero either way).
    """
    flat_weight = flatten_out_channels(weight).to(torch.float64)
    flat_codes = flatten_out_channels(ternary).to(torch.float64)
    numerator = (flat_codes * flat_weight).sum(dim=1)
    denominator = (flat_codes * flat_codes).sum(dim=1)
    mean_magnitude = flat_weight.abs().mean(dim=1)
    scale = torch.where(
        denominator > 0,
        numerator / denominator.clamp(min=1e-30),
        mean_magnitude,
    )
    return torch.clamp(scale, min=1e-8).to(torch.float32)


def ternary_squared_error(
    weight: torch.Tensor, ternary: torch.Tensor, scale: torch.Tensor
) -> float:
    """Sum of squared reconstruction errors implied by ``(q, s)``."""
    flat_weight = flatten_out_channels(weight).to(torch.float64)
    flat_codes = flatten_out_channels(ternary).to(torch.float64)
    residual = flat_weight - scale.to(torch.float64).reshape(-1, 1) * flat_codes
    return float(residual.pow(2).sum())


def ternary_rmse(
    weight: torch.Tensor, ternary: torch.Tensor, scale: torch.Tensor
) -> float:
    numel = int(weight.numel())
    if numel == 0:
        return 0.0
    return math.sqrt(ternary_squared_error(weight, ternary, scale) / numel)


def scale_ablation(
    weight: torch.Tensor, ternary: torch.Tensor, scale: torch.Tensor
) -> Dict[str, float]:
    """Compare the stored scale with the least-squares optimum for the same codes."""
    optimal = channel_optimal_scale(weight, ternary)
    used = ternary_rmse(weight, ternary, scale)
    best = ternary_rmse(weight, ternary, optimal)
    return {
        "rmse_stored": used,
        "rmse_least_squares": best,
        "improvement_percent": (1.0 - best / used) * 100.0 if used > 0 else 0.0,
    }


def entropy(symbols, alphabet_size: int) -> float:
    """Empirical Shannon entropy in bits/symbol."""
    values = np.asarray(symbols).astype(np.int64).reshape(-1)
    if values.size == 0:
        return 0.0
    counts = np.bincount(values, minlength=int(alphabet_size)).astype(np.float64)
    probabilities = counts[counts > 0] / counts.sum()
    return float(-(probabilities * np.log2(probabilities)).sum())


def entropy_bounds(symbols, alphabet_size: int) -> Dict[str, float]:
    """Huffman rate sandwich ``n H(X) <= L < n (H(X) + 1)`` for a symbol stream."""
    values = np.asarray(symbols).astype(np.int64).reshape(-1)
    count = int(values.size)
    h = entropy(values, alphabet_size)
    return {
        "symbols": count,
        "entropy_bits": h,
        "lower_bound_bits": count * h,
        "upper_bound_bits": count * (h + 1.0),
    }


def bit_budget(artifact: Mapping) -> Dict[str, int]:
    """Break an archive's measured size into its components, in bits.

    ``codes`` counts whole bytes of Huffman payload (so it includes the padding
    of the final byte); ``container`` is the remainder, i.e. zip/PyTorch
    serialization overhead plus metadata such as names and shapes.
    """
    codes = scales = codebooks = tables = raw = 0
    for layer in artifact["layers"].values():
        kind = layer["kind"]
        if kind == "raw":
            tensor = layer["tensor"]
            raw += int(tensor.numel()) * int(tensor.element_size()) * 8
            continue
        codes += int(layer["data"].numel()) * 8
        tables += int(layer["code_lengths"].numel()) * 8
        if "scale" in layer:
            scales += int(layer["scale"].numel()) * BITS_PER_FP32
        if "codebook" in layer:
            codebooks += int(layer["codebook"].numel()) * BITS_PER_FP32

    payload = codes + scales + codebooks + tables + raw
    total = ModelCompressor.artifact_bytes(artifact) * 8
    return {
        "codes": codes,
        "scales": scales,
        "codebooks": codebooks,
        "code_length_tables": tables,
        "raw_tensors": raw,
        "container": max(total - payload, 0),
        "total": total,
    }


def code_length_histogram(artifact: Mapping) -> Dict[int, int]:
    """How many symbols have each Huffman code length, across an archive."""
    histogram: Dict[int, int] = {}
    for layer in artifact["layers"].values():
        if layer["kind"] == "raw":
            continue
        lengths = np.asarray(layer["code_lengths"]).reshape(-1)
        for length in lengths:
            value = int(length)
            if value > 0:
                histogram[value] = histogram.get(value, 0) + 1
    return dict(sorted(histogram.items()))


def huffman_efficiency(
    symbols: Sequence[int], nbits: int, alphabet_size: int
) -> Dict[str, float]:
    """Achieved Huffman rate versus the entropy bounds for one layer."""
    bounds = entropy_bounds(symbols, alphabet_size)
    count = max(bounds["symbols"], 1)
    bounds["achieved_bits"] = float(nbits)
    bounds["achieved_bits_per_symbol"] = nbits / count
    bounds["gap_to_entropy_percent"] = (
        (nbits / count) / bounds["entropy_bits"] - 1.0
    ) * 100.0 if bounds["entropy_bits"] > 0 else 0.0
    return bounds
