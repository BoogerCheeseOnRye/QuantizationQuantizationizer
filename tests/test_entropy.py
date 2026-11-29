import numpy as np
import pytest

from weight_sharing import (
    EntropyCoder,
    HuffmanCoder,
    code_lengths_from_frequencies,
)


def test_entropy_of_uniform_binary():
    assert EntropyCoder.entropy([0, 1, 0, 1]) == pytest.approx(1.0)


def test_entropy_of_single_symbol_and_empty():
    assert EntropyCoder.entropy([3, 3, 3]) == pytest.approx(0.0)
    assert EntropyCoder.entropy([]) == 0.0


def test_estimate_compression_reports_savings():
    symbols = np.array([0] * 90 + [1] * 10)
    result = EntropyCoder.estimate_compression(symbols, codebook_bits=8)
    assert result["uniform_bits"] == 8
    assert 0 < result["entropy_bits"] < 8
    assert result["savings_percent"] > 0


def test_huffman_roundtrip_on_skewed_data():
    rng = np.random.default_rng(0)
    symbols = rng.choice(4, size=5000, p=[0.7, 0.2, 0.07, 0.03])
    coder = HuffmanCoder.from_symbols(symbols, 4)

    data, nbits = coder.encode(symbols)
    decoded = coder.decode(data, nbits, len(symbols))

    assert np.array_equal(decoded, symbols)
    assert nbits == coder.encoded_bits(symbols)
    # Huffman is within one bit of the entropy bound per symbol on average.
    average = nbits / len(symbols)
    assert EntropyCoder.entropy(symbols) <= average < EntropyCoder.entropy(symbols) + 1


def test_huffman_roundtrip_single_symbol_alphabet():
    symbols = np.zeros(100, dtype=np.int64)
    coder = HuffmanCoder.from_symbols(symbols, 1)
    data, nbits = coder.encode(symbols)
    assert np.array_equal(coder.decode(data, nbits, 100), symbols)


def test_huffman_roundtrip_byte_padding_and_long_runs():
    symbols = np.array([0] * 1000 + [1] + [2] * 3, dtype=np.int64)
    coder = HuffmanCoder.from_symbols(symbols, 3)
    data, nbits = coder.encode(symbols)
    assert data.size == (nbits + 7) // 8  # at most one byte of tail padding
    assert np.array_equal(coder.decode(data, nbits, len(symbols)), symbols)


def test_huffman_roundtrip_random_alphabet():
    rng = np.random.default_rng(7)
    symbols = rng.integers(0, 16, size=2048)
    coder = HuffmanCoder.from_symbols(symbols, 16)
    data, nbits = coder.encode(symbols)
    assert np.array_equal(coder.decode(data, nbits, len(symbols)), symbols)


def test_huffman_empty_input():
    coder = HuffmanCoder.from_frequencies([1, 1])
    data, nbits = coder.encode(np.array([], dtype=np.int64))
    assert nbits == 0 and data.size == 0
    assert coder.decode(data, nbits, 0).size == 0


def test_huffman_rejects_unseen_symbol():
    coder = HuffmanCoder.from_symbols(np.array([0, 1]), 2)
    with pytest.raises(ValueError):
        coder.encode(np.array([2]))


def test_canonical_codes_satisfy_kraft_equality():
    freqs = np.array([50, 20, 15, 10, 5], dtype=np.float64)
    lengths = code_lengths_from_frequencies(freqs)
    kraft = float((2.0 ** -lengths.astype(np.float64)).sum())
    assert kraft == pytest.approx(1.0)


def test_code_lengths_respect_limit():
    # Highly skewed frequencies would make a deep tree without flattening.
    freqs = np.array([2.0**k for k in range(20)], dtype=np.float64)
    lengths = code_lengths_from_frequencies(freqs, max_length=16)
    assert int(lengths.max()) <= 16
    assert (lengths[freqs > 0] > 0).all()


def test_decode_detects_truncated_stream():
    symbols = np.array([0, 1, 1, 0, 1, 0, 0, 1] * 10, dtype=np.int64)
    coder = HuffmanCoder.from_symbols(symbols, 2)
    data, nbits = coder.encode(symbols)
    with pytest.raises(ValueError):
        coder.decode(data, nbits, len(symbols) + 50)
