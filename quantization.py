"""1-bit (ternary) quantization and structured block pruning.

Weights are reduced to {-1, 0, +1} with one FP32 scale per output channel.
``dequantize`` turns the ternary codes back into an approximate weight tensor,
so the quantizer can be used as a real (lossy) codec instead of only producing
statistics.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

CONV_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
QUANTIZABLE_TYPES = (nn.Linear,) + CONV_TYPES

# Ratio between fixed-width FP32 weights and the ternary representation.
BITS_PER_FP32 = 32


def is_compressible(module: nn.Module) -> bool:
    """True for layers whose weight is a plain matrix with an output dimension."""
    return isinstance(module, QUANTIZABLE_TYPES) and module.weight is not None


def flatten_out_channels(weight: torch.Tensor) -> torch.Tensor:
    """View a weight as ``(out_channels, rest)``; dim 0 is always the output dim."""
    if weight.dim() < 2:
        return weight.reshape(1, -1)
    return weight.reshape(weight.shape[0], -1)


def _ternary_entropy(codes: torch.Tensor) -> float:
    """Entropy of the ternary alphabet in bits/weight (ideal coder bound)."""
    counts = torch.bincount((codes.reshape(-1) + 1).to(torch.int64), minlength=3).double()
    total = counts.sum()
    if total.item() == 0:
        return 0.0
    probs = counts[counts > 0] / total
    return float(-(probs * torch.log2(probs)).sum().item())


class OneBitQuantizer:
    """Extreme quantization: weights to {-1, 0, 1} with per-channel scaling."""

    def __init__(self, threshold: float = 0.1):
        """
        Args:
            threshold: Relative magnitude cut-off for zeroing weights, as a
                fraction of the largest normalized magnitude in the layer.
                0 keeps every weight at +/-1.
        """
        if not 0.0 <= threshold < 1.0:
            raise ValueError(f"threshold must be in [0, 1), got {threshold}")
        self.threshold = float(threshold)

    def compute_scale(self, weight: torch.Tensor) -> torch.Tensor:
        """Per-output-channel scale: mean |w| over the channel, clamped away from 0."""
        flat = flatten_out_channels(weight).to(torch.float32)
        scale = flat.abs().mean(dim=1)
        return torch.clamp(scale, min=1e-8)

    def quantize_tensor(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize a weight tensor.

        Returns:
            ternary: float tensor with values in {-1, 0, 1}, same shape as ``weight``
            scale: float tensor of shape ``(out_channels,)``
        """
        shape = weight.shape
        flat = flatten_out_channels(weight).to(torch.float32)
        scale = torch.clamp(flat.abs().mean(dim=1), min=1e-8)

        normalized = flat / scale.unsqueeze(1)
        abs_norm = normalized.abs()

        # Threshold is relative to this layer's largest normalized magnitude.
        max_val = abs_norm.max().clamp(min=1e-8)
        cut = self.threshold * max_val

        ternary = torch.sign(normalized)
        ternary = torch.where(abs_norm < cut, torch.zeros_like(ternary), ternary)
        return ternary.reshape(shape), scale

    def dequantize(self, ternary: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Reconstruct weights as ``ternary * per-channel scale``."""
        flat = flatten_out_channels(ternary).to(torch.float32)
        if scale.numel() != flat.shape[0]:
            raise ValueError(
                f"scale has {scale.numel()} entries but the tensor has {flat.shape[0]} channels"
            )
        return (flat * scale.reshape(-1, 1)).reshape(ternary.shape)

    def quantize_layer(self, layer: nn.Module) -> Dict[str, object]:
        """Quantize a single layer's weight and return the codes and metadata."""
        if not is_compressible(layer):
            return {}
        weight = layer.weight.data
        ternary, scale = self.quantize_tensor(weight)
        return {
            "quantized": ternary,
            "scale": scale,
            "original_shape": tuple(weight.shape),
            "sparsity": float((ternary == 0).float().mean().item()),
            "bits_per_weight": _ternary_entropy(ternary),
        }

    def compress_statistics(self, quantized: torch.Tensor) -> Dict[str, float]:
        """Ideal (entropy-bound) size of a ternary tensor, in bits per weight."""
        sparse_ratio = float((quantized == 0).float().mean().item())
        bits = _ternary_entropy(quantized)
        return {
            "sparsity": sparse_ratio,
            "original_bits_per_weight": float(BITS_PER_FP32),
            "ideal_bits_per_weight": bits,
            "ideal_compression_ratio": BITS_PER_FP32 / max(bits, 0.05),
        }


class StructuredPruner:
    """Structured pruning: drop whole blocks of output channels by saliency."""

    def __init__(self, block_size: int = 8):
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        self.block_size = int(block_size)

    def block_saliency(self, weight: torch.Tensor) -> torch.Tensor:
        """L2 norm of each block of ``block_size`` output channels."""
        flat = flatten_out_channels(weight).to(torch.float32)
        out, rest = flat.shape
        n_blocks = (out + self.block_size - 1) // self.block_size
        padded = n_blocks * self.block_size
        if padded != out:
            flat = torch.cat([flat, flat.new_zeros(padded - out, rest)], dim=0)
        blocks = flat.reshape(n_blocks, self.block_size, rest)
        return blocks.norm(p=2, dim=(1, 2))

    def block_mask(self, weight: torch.Tensor, prune_ratio: float) -> torch.Tensor:
        """Boolean mask over output channels: True = keep.

        At least one block is always kept so a layer never collapses entirely.
        """
        if not 0.0 <= prune_ratio < 1.0:
            raise ValueError(f"prune_ratio must be in [0, 1), got {prune_ratio}")
        saliency = self.block_saliency(weight)
        n_blocks = saliency.numel()
        out = flatten_out_channels(weight).shape[0]

        if prune_ratio <= 0.0 or n_blocks <= 1:
            keep_blocks = torch.ones(n_blocks, dtype=torch.bool, device=saliency.device)
        else:
            keep_count = int(round((1.0 - prune_ratio) * n_blocks))
            keep_count = max(1, min(keep_count, n_blocks))
            cutoff = torch.topk(saliency, keep_count).values.min()
            keep_blocks = saliency >= cutoff

        return keep_blocks.repeat_interleave(self.block_size)[:out]

    def prune_by_saliency(self, weight: torch.Tensor, prune_ratio: float) -> torch.Tensor:
        """Zero the lowest-saliency blocks of output channels."""
        if prune_ratio <= 0.0:
            return weight
        flat = flatten_out_channels(weight).to(torch.float32)
        mask = self.block_mask(weight, prune_ratio)
        return (flat * mask.unsqueeze(1)).reshape(weight.shape)


def apply_1bit_quantization(model: nn.Module, threshold: float = 0.1) -> Dict[str, object]:
    """Quantize every linear/conv layer of ``model`` in place.

    Note: this is lossy. Use :class:`weight_sharing.ModelCompressor` to produce
    a reversible archive with stored scales.
    """
    quantizer = OneBitQuantizer(threshold=threshold)
    layers: Dict[str, Dict[str, float]] = {}
    total_sparsity = 0.0
    total_bits = 0.0
    count = 0

    for name, module in model.named_modules():
        if not is_compressible(module):
            continue
        result = quantizer.quantize_tensor(module.weight.data)
        ternary, scale = result
        module.weight.data = quantizer.dequantize(ternary, scale).to(module.weight.dtype)

        sparsity = float((ternary == 0).float().mean().item())
        bits = _ternary_entropy(ternary)
        layers[name] = {
            "sparsity": sparsity,
            "ideal_bits_per_weight": bits,
            "ideal_compression_ratio": BITS_PER_FP32 / max(bits, 0.05),
        }
        total_sparsity += sparsity
        total_bits += bits
        count += 1

    stats: Dict[str, object] = {"layers": layers, "num_layers": count}
    if count:
        stats["avg_sparsity"] = total_sparsity / count
        stats["avg_ideal_bits_per_weight"] = total_bits / count
        stats["avg_compression_ratio"] = BITS_PER_FP32 / max(total_bits / count, 0.05)
    else:
        stats["avg_sparsity"] = 0.0
        stats["avg_ideal_bits_per_weight"] = 0.0
        stats["avg_compression_ratio"] = 0.0
    return stats


class UniformQuantizer:
    """Symmetric uniform n-bit quantisation with one scale per output channel.

    ``bits = 1`` is the sign quantiser: every weight becomes +1 or -1 and the
    scale is the channel's mean magnitude. ``bits >= 2`` uses
    ``2**bits`` levels in ``[-(2**(bits-1) - 1), 2**(bits-1) - 1]`` with a
    per-channel step of ``amax / (2**(bits-1) - 1)``. This is the fixed-width
    baseline the ternary and codebook paths are compared against; it is lossy
    and has no archive format of its own.
    """

    def __init__(self, bits: int = 4):
        if not 1 <= int(bits) <= 16:
            raise ValueError(f"bits must be in [1, 16], got {bits}")
        self.bits = int(bits)
        self.levels = 2 ** self.bits
        self.qmax = max(1, 2 ** (self.bits - 1) - 1)

    def compute_scale(self, weight: torch.Tensor) -> torch.Tensor:
        """Per-output-channel step: peak magnitude over the channel, or mean |w| at 1 bit."""
        flat = flatten_out_channels(weight).to(torch.float32)
        if self.bits == 1:
            return torch.clamp(flat.abs().mean(dim=1), min=1e-8)
        return torch.clamp(flat.abs().amax(dim=1) / self.qmax, min=1e-8)

    def quantize_tensor(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return integer levels (as floats) and the per-channel scale."""
        shape = weight.shape
        flat = flatten_out_channels(weight).to(torch.float32)
        scale = self.compute_scale(weight)
        normalized = flat / scale.unsqueeze(1)

        if self.bits == 1:
            codes = torch.where(
                normalized >= 0, torch.ones_like(normalized), -torch.ones_like(normalized)
            )
        else:
            codes = torch.round(normalized).clamp(-self.qmax, self.qmax)
        return codes.reshape(shape), scale

    def dequantize(self, codes: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Reconstruct weights as ``codes * per-channel scale``."""
        flat = flatten_out_channels(codes).to(torch.float32)
        if scale.numel() != flat.shape[0]:
            raise ValueError(
                f"scale has {scale.numel()} entries but the tensor has {flat.shape[0]} channels"
            )
        return (flat * scale.reshape(-1, 1)).reshape(codes.shape)
