"""Tests for the lossy Weissman score helpers.

The failure modes these guard are the ones found while building it: a code packer that
silently treats multi-bit codes as bits, a quantiser that turns a constant tensor into
zeros, and an envelope that answers for a fidelity the baseline never reached.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from lossy_score import (
    bytes_at_distortion,
    envelope,
    lossy_weissman,
    pack_codes,
    prune_tensor,
    uniform_quantise,
)


def test_pack_codes_keeps_every_bit():
    codes = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    packed = pack_codes(codes, 3)
    assert len(packed) == 3  # 24 bits
    bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))
    wide = bits.reshape(-1, 3)
    rebuilt = (wide * (1 << np.arange(2, -1, -1))).sum(axis=1)
    assert np.array_equal(rebuilt, codes)


def test_uniform_quantise_improves_with_more_bits():
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(4096, generator=generator) * 0.02
    errors = []
    for bits in range(1, 9):
        rebuilt, payload = uniform_quantise(weight, bits)
        errors.append(float(torch.sqrt(torch.mean((weight - rebuilt) ** 2))))
        assert len(payload) <= 4 * weight.numel()
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-3


def test_constant_tensor_is_not_zeroed():
    weight = torch.ones(64)
    rebuilt, payload = uniform_quantise(weight, 4)
    assert torch.equal(rebuilt, weight)
    assert payload == b""


def test_prune_tensor_keeps_the_largest_values():
    weight = torch.tensor([0.1, -3.0, 0.2, 2.5])
    pruned = prune_tensor(weight, 0.5)
    assert sorted(pruned.abs().tolist()) == [0.0, 0.0, 2.5, 3.0]


def test_bytes_at_distortion_is_a_step_over_measured_points():
    points = [(0.001, 5000), (0.01, 2000), (0.1, 800)]
    assert bytes_at_distortion(points, 0.05) == 2000  # 0.01 qualifies, 0.1 does not
    assert bytes_at_distortion(points, 0.01) == 2000
    assert bytes_at_distortion(points, 0.5) == 800
    assert bytes_at_distortion(points, 0.0005) is None  # nothing that accurate


def test_envelope_only_moves_when_a_point_is_cheaper():
    points = [(0.5, 100), (0.1, 100), (0.01, 900), (0.2, 50)]
    frontier = envelope(points)
    assert frontier == [(0.01, 900), (0.2, 50)] or frontier == [(0.01, 900), (0.1, 100), (0.2, 50)]
    assert all(b <= a for (_, a), (_, b) in zip(frontier, frontier[1:]))


def test_lossy_weissman_matches_the_formula():
    gain = 2.0
    expected = gain * math.log10(0.5 + 1) / math.log10(2.0 + 1)
    assert lossy_weissman(gain, 2.0, 0.5) == expected
    # A faster codec at the same gain scores higher; parity gain gives parity score.
    assert lossy_weissman(gain, 0.5, 0.5) > lossy_weissman(gain, 2.0, 0.5)
    assert math.isclose(lossy_weissman(1.0, 0.7, 0.7), 1.0)
