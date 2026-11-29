"""A Weissman-style score for lossy compression.

The Weissman score compares ``r / r_ref``, but a lossy codec can buy any ratio by
throwing weights away, so raw ratio rewards destroying the model. This module replaces
the ratio term with a *distortion-matched* one: it asks how many bytes the reference
compressor needs to reach the candidate's error, and divides that by the candidate's
archive size. A gain of 1 is parity at equal fidelity; 2 means half the bytes for the
same error; 0.5 means the reference wins.

    W_D = alpha * G(D) * log10(T_ref + 1) / log10(T + 1)

with ``G(D) = bytes_ref(D) / bytes_candidate`` and ``T`` the total encode + decode time.
The structure is Weissman's; the ratio is the honest part, and the time term is kept so
a codec cannot win by being slow.

The reference family here is uniform symmetric quantisation at 2-8 bits per tensor
followed by gzip -9, which is the thing a practitioner would actually ship. Its
(distortion, bytes) points are interpolated in log-log space to the candidate's
distortion.
"""
from __future__ import annotations

import gzip
import math
from typing import Iterable, Sequence, Tuple

import numpy as np
import torch


def pack_codes(codes: np.ndarray, bits: int) -> bytes:
    """Pack unsigned ``bits``-wide codes into a big-endian bitstream.

    ``np.packbits`` cannot be applied to the codes directly: it treats any nonzero value
    as 1, which silently compresses a 4-bit code stream as if it were binary.
    """
    codes = codes.astype(np.int64).reshape(-1)
    shifts = np.arange(bits - 1, -1, -1, dtype=np.int64)
    stream = ((codes[:, None] >> shifts) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(stream, bitorder="big").tobytes()


def uniform_quantise(weight: torch.Tensor, bits: int) -> Tuple[torch.Tensor, bytes]:
    """Symmetric per-tensor uniform quantisation; returns weights and packed payload."""
    if bits < 1:
        raise ValueError("need at least 1 bit for a signed uniform quantiser")
    flat = weight.detach().to(torch.float32).reshape(-1)
    if flat.numel() == 0:
        return flat.clone(), b""

    # Full ``2**bits`` levels over the tensor's range, which is what an asymmetric
    # uniform quantiser does and what a practitioner would ship. A symmetric code with
    # a dead level is both worse in RMSE and not the standard baseline.
    qmax = int(2 ** bits - 1)
    low = float(flat.min().item())
    high = float(flat.max().item())
    step = (high - low) / qmax
    if step == 0.0:
        # A constant tensor (LayerNorm's ones, an all-zero bias) reconstructs exactly at
        # any bit width; it must not be turned into zeros.
        return flat.clone(), b""

    codes = torch.round((flat - low) / step).clamp(0, qmax)
    rebuilt = (codes * step + low).to(torch.float32)
    header = np.array([low, step], dtype=np.float32).tobytes()
    return rebuilt, pack_codes(codes.to(torch.int64).numpy(), bits) + header


def reference_point(weight: torch.Tensor, bits: int) -> Tuple[float, int]:
    """(rmse, gzip bytes) for one reference setting."""
    rebuilt, payload = uniform_quantise(weight, bits)
    flat = weight.detach().to(torch.float32).reshape(-1)
    rmse = float(torch.sqrt(torch.mean((flat - rebuilt) ** 2)).item())
    return rmse, len(gzip.compress(payload, 9))


def reference_curve(weight: torch.Tensor, bits_range: Iterable[int] = range(2, 9)):
    """(rmse, gzip bytes) points for the reference family, coarse to fine."""
    points = [reference_point(weight, bits) for bits in bits_range]
    return [(rmse, size) for rmse, size in points]


def prune_tensor(weight: torch.Tensor, fraction: float) -> torch.Tensor:
    """Zero the smallest-magnitude ``fraction`` of a tensor."""
    if fraction <= 0:
        return weight.detach().to(torch.float32).clone()
    flat = weight.detach().to(torch.float32).reshape(-1)
    keep = int(round(flat.numel() * (1.0 - min(max(fraction, 0.0), 0.999))))
    if keep <= 0:
        return torch.zeros_like(flat)
    threshold = float(flat.abs().kthvalue(flat.numel() - keep + 1).values.item())
    return torch.where(flat.abs() >= threshold, flat, torch.zeros_like(flat))


def reference_points(weight: torch.Tensor, bits_range: Iterable[int] = range(1, 9),
                     prunes: Sequence[float] = (0.0, 0.5, 0.75, 0.9, 0.95)):
    """(rmse, gzip bytes, label) for quantisation x pruning combinations."""
    out = []
    for fraction in prunes:
        pruned = prune_tensor(weight, fraction)
        for bits in bits_range:
            rmse, size = reference_point(pruned, bits)
            out.append((rmse, size, f'{bits}-bit, prune {fraction:g}'))
    return out


def envelope(points: Sequence[Tuple[float, float]]):
    """Cheapest bytes that reach each distortion level or better.

    A baseline grid is not itself a curve: 4-bit beats 2-bit on both size and error, and
    pruning beats quantisation at high distortion. A candidate should be compared with
    the best point at its own fidelity, so the frontier is the running minimum of bytes
    as fidelity improves.
    """
    cleaned = sorted((max(d, 1e-12), b) for d, b in points)
    frontier = []
    best = float("inf")
    for distortion, size in cleaned:
        if size < best:
            best = size
            frontier.append((distortion, size))
    return frontier


def bytes_at_distortion(points: Sequence[Tuple[float, float]], distortion: float):
    """Cheapest reference bytes that reach ``distortion`` or better.

    This is a step lookup over the measured grid rather than an interpolation: the
    baseline is claimed only where it was actually run at that fidelity, and the answer is
    the best *measured* point, so a candidate cannot gain from a curve fitted between
    settings that were never compressed. ``None`` means no baseline point was accurate
    enough, which is a result in itself.
    """
    qualifying = [size for rmse, size in points if rmse <= distortion]
    return min(qualifying) if qualifying else None


def lossy_weissman(gain: float, seconds: float, reference_seconds: float,
                   alpha: float = 1.0, shift: float = 1.0) -> float:
    """W_D = alpha * gain * log10(T_ref + 1) / log10(T + 1)."""
    denominator = math.log10(seconds + shift)
    if denominator <= 0:
        return float("nan")
    return alpha * gain * math.log10(reference_seconds + shift) / denominator
