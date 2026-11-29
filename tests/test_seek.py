"""Tests for random access: symbol checkpoints and partial layer decoding.

A Huffman stream is not self-synchronising, so seeking needs recorded boundaries.
These tests pin the two things that can go wrong: a checkpoint that points at the
wrong bit, and a slice that silently returns the wrong weights (which is easy to do by
mixing up flat order and channel scales).
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from weight_sharing import HuffmanCoder, ModelCompressor


def make_state(rows=96, cols=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(rows, cols, generator=generator) * 0.02}


def test_slices_match_the_full_decode():
    state = make_state()
    compressor = ModelCompressor(threshold=0.2, checkpoint_every=64)
    artifact = compressor.compress(state)["artifact"]
    full = compressor.decompress(artifact)["w"].reshape(-1)

    for start, stop in [(0, 10), (127, 200), (1000, 1001), (0, full.numel()), (5119, 5184)]:
        got = compressor.decompress_slice(artifact, "w", start, stop)
        assert torch.equal(got, full[start:stop]), (start, stop)


def test_slices_match_without_checkpoints():
    state = make_state()
    compressor = ModelCompressor(threshold=0.2)
    artifact = compressor.compress(state)["artifact"]
    assert "checkpoints" not in artifact["layers"]["w"]
    full = compressor.decompress(artifact)["w"].reshape(-1)
    assert torch.equal(compressor.decompress_slice(artifact, "w", 900, 1500), full[900:1500])


def test_codebook_slices_match():
    state = make_state()
    compressor = ModelCompressor(mode="codebook", codebook_size=8, checkpoint_every=128)
    artifact = compressor.compress(state)["artifact"]
    full = compressor.decompress(artifact)["w"].reshape(-1)
    assert torch.equal(compressor.decompress_slice(artifact, "w", 77, 777), full[77:777])


def test_checkpoints_cost_a_small_number_of_bytes():
    state = make_state(256, 256)
    plain = ModelCompressor(threshold=0.2).compress(state)["artifact"]
    seekable = ModelCompressor(threshold=0.2, checkpoint_every=1024).compress(state)["artifact"]

    overhead = ModelCompressor.artifact_bytes(seekable) - ModelCompressor.artifact_bytes(plain)
    weights = 256 * 256
    assert overhead > 0
    assert overhead < 0.01 * 4 * weights  # under 1% of the float32 size
    points = seekable["layers"]["w"]["checkpoints"]
    assert points.shape[1] == 2 and points.shape[0] == weights // 1024


def test_checkpoints_land_on_symbol_boundaries():
    rng = np.random.default_rng(0)
    freqs = rng.integers(1, 200, size=64)
    coder = HuffmanCoder.from_frequencies(freqs)
    symbols = rng.choice(64, size=4096, p=freqs / freqs.sum())

    data, nbits, points = coder.encode_checkpointed(symbols, every=500)
    assert np.array_equal(coder.decode(data, nbits, 4096), symbols)
    for index, bit in points:
        tail = coder.decode(data, nbits, 4096 - index, bit_offset=bit)
        assert np.array_equal(tail, symbols[index:])


def test_raw_layers_slice_and_sparse_layers_refuse():
    state = {"w": torch.randn(32, 32), "b": torch.randn(4)}
    compressor = ModelCompressor(threshold=0.2)
    artifact = compressor.compress(state)["artifact"]
    bias = compressor.decompress(artifact)["b"].reshape(-1)
    assert torch.equal(compressor.decompress_slice(artifact, "b", 1, 3), bias[1:3])

    sparse = ModelCompressor(mode="sparse", sparsity=0.5).compress(state)["artifact"]
    with pytest.raises(ValueError, match="sparse"):
        compressor.decompress_slice(sparse, "w", 0, 4)


def test_out_of_range_slices_raise():
    state = make_state()
    compressor = ModelCompressor(threshold=0.2, checkpoint_every=256)
    artifact = compressor.compress(state)["artifact"]
    with pytest.raises(ValueError, match="outside"):
        compressor.decompress_slice(artifact, "w", 10, 5)
    with pytest.raises(ValueError, match="outside"):
        compressor.decompress_slice(artifact, "w", 0, 10**6)
