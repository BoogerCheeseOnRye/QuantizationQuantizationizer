"""Tests for the decoding fast path.

The decoder keeps a packed ``symbol << 5 | length`` table and walks the bitstream in
chunks, so the properties worth pinning are that it agrees with a plain reference
decoder, that a chunk boundary in the middle of the stream changes nothing, and that
malformed streams still raise instead of returning short output.
"""
from __future__ import annotations

import numpy as np
import pytest

from weight_sharing import HuffmanCoder


def reference_decode(coder, data, nbits, count):
    """The straightforward two-lookup-per-symbol decoder, kept as an oracle."""
    bits = np.unpackbits(np.asarray(data, dtype=np.uint8).reshape(-1))
    padded = np.concatenate([bits[:nbits], np.zeros(coder.max_length, np.uint8)])
    windows = np.zeros(nbits, dtype=np.int64)
    for offset in range(coder.max_length):
        windows = (windows << 1) | padded[offset : offset + nbits].astype(np.int64)
    out = np.empty(count, dtype=np.int64)
    position = 0
    for index in range(count):
        window = windows[position]
        out[index] = coder._lut_symbol[window]
        position += coder._lut_length[window]
    return out


def make_stream(size=5000, seed=0):
    rng = np.random.default_rng(seed)
    freqs = rng.integers(1, 500, size=256)
    coder = HuffmanCoder.from_frequencies(freqs)
    symbols = rng.choice(256, size=size, p=freqs / freqs.sum())
    data, nbits = coder.encode(symbols)
    return coder, symbols, data, nbits


@pytest.mark.parametrize("size", [1, 7, 999, 5000])
def test_matches_the_reference_decoder(size):
    coder, symbols, data, nbits = make_stream(size)
    got = coder.decode(data, nbits, size)
    assert np.array_equal(got, symbols)
    assert np.array_equal(got, reference_decode(coder, data, nbits, size))


def test_chunk_boundaries_do_not_change_the_result():
    coder, symbols, data, nbits = make_stream(3000)
    expected = coder.decode(data, nbits, 3000)
    original = HuffmanCoder._CHUNK
    try:
        for chunk in (1, 2, 7, 13, 64):
            HuffmanCoder._CHUNK = chunk
            assert np.array_equal(coder.decode(data, nbits, 3000), expected), chunk
    finally:
        HuffmanCoder._CHUNK = original


def test_truncated_stream_raises():
    coder, symbols, data, nbits = make_stream(1000)
    with pytest.raises(ValueError, match="exhausted"):
        coder.decode(data, nbits, 1000 + 5)


def test_invalid_code_raises():
    # An incomplete code: symbol 0 gets the single bit 0, symbol 1 has no code at all.
    coder = HuffmanCoder(np.array([1, 0]))
    bad = np.zeros(1, dtype=np.uint8)
    bad[0] = 0b10000000  # first bit is 1, which this code never assigns
    with pytest.raises(ValueError, match="invalid code"):
        coder.decode(bad, 1, 1)


def test_packed_table_is_cached_and_agrees_with_the_lut():
    coder, _, _, _ = make_stream(100)
    table = coder._packed_table()
    assert table is coder._packed_table()
    for window, entry in enumerate(table):
        symbol, length = coder._lut_symbol[window], coder._lut_length[window]
        if symbol < 0:
            assert entry < 0
        else:
            assert entry >> 5 == symbol and entry & 31 == length
