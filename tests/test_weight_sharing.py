import numpy as np
import pytest
import torch

from weight_sharing import (
    CodebookGenerator,
    EntropyCoder,
    HuffmanCoder,
    StructuredWeightSharing,
)


def test_codebook_keeps_sign_of_weights():
    """Regression: the old codebook was built from |weights| and lost signs."""
    data = torch.cat([torch.full((100,), -2.0), torch.full((100,), 2.0)])
    codebook, indices = CodebookGenerator(codebook_size=2).fit(data.reshape(20, 10))

    assert codebook.min() < 0 < codebook.max()
    rebuilt = codebook.reshape(-1)[indices]
    assert torch.allclose(rebuilt.reshape(-1), data, atol=0.3)


def test_codebook_error_decreases_with_more_entries():
    torch.manual_seed(0)
    weight = torch.randn(32, 32)
    errors = []
    for size in (2, 8, 32):
        codebook, indices = CodebookGenerator(size, iterations=15).fit(weight)
        rebuilt = codebook.reshape(-1)[indices]
        errors.append(float((weight - rebuilt).abs().mean()))
    assert errors[0] > errors[1] > errors[2]


def test_codebook_indices_are_in_range_and_shaped():
    torch.manual_seed(0)
    weight = torch.randn(8, 12)
    codebook, indices = CodebookGenerator(codebook_size=4).fit(weight)

    assert codebook.shape == (4,)
    assert indices.shape == weight.shape
    assert int(indices.min()) >= 0
    assert int(indices.max()) < 4


def test_codebook_handles_constant_tensor():
    weight = torch.full((10, 10), 0.25)
    codebook, indices = CodebookGenerator(codebook_size=8).fit(weight)
    rebuilt = codebook.reshape(-1)[indices]
    assert rebuilt.shape == weight.shape
    assert torch.allclose(rebuilt, weight, atol=1e-3)


def test_codebook_handles_empty_tensor():
    codebook, indices = CodebookGenerator(codebook_size=4).fit(torch.zeros(0, 3))
    assert codebook.shape == (4,)
    assert indices.numel() == 0


def test_codebook_size_validation():
    with pytest.raises(ValueError):
        CodebookGenerator(codebook_size=1)
    with pytest.raises(ValueError):
        CodebookGenerator(codebook_size=1024)


def test_weight_sharing_layer_roundtrip():
    torch.manual_seed(0)
    weight = torch.randn(16, 24)
    sharer = StructuredWeightSharing(codebook_size=16)
    comp = sharer.compress_layer(weight)

    layer = {
        "code_lengths": comp["code_lengths"],
        "data": comp["data"],
        "nbits": comp["nbits"],
        "codebook": comp["codebook"],
        "shape": tuple(weight.shape),
        "numel": weight.numel(),
    }
    rebuilt = sharer.decompress_layer(layer)

    assert rebuilt.shape == weight.shape
    cosine = torch.nn.functional.cosine_similarity(
        weight.reshape(-1), rebuilt.reshape(-1), dim=0
    )
    assert float(cosine) > 0.95
    assert comp["compressed_bits"] < comp["original_bits"]
    assert comp["bits_per_weight"] < 32


def test_weight_sharing_entropy_analysis_is_consistent():
    torch.manual_seed(0)
    sharer = StructuredWeightSharing(codebook_size=8)
    comp = sharer.compress_layer(torch.randn(32, 32))

    analysis = comp["entropy_analysis"]
    assert analysis["uniform_bits"] == pytest.approx(np.log2(8))
    assert 0 <= analysis["entropy_bits"] <= analysis["uniform_bits"] + 1e-6

    indices = comp["indices"].reshape(-1).numpy()
    coder = HuffmanCoder.from_symbols(indices, 8)
    data, nbits = coder.encode(indices)
    assert np.array_equal(coder.decode(data, nbits, indices.size), indices)
    assert nbits / indices.size >= analysis["entropy_bits"] - 1e-6


def test_entropy_coder_huffman_helper_matches_constructor():
    symbols = np.array([0, 0, 0, 1, 2, 1])
    coder = EntropyCoder.huffman(symbols, 3)
    data, nbits = coder.encode(symbols)
    assert np.array_equal(coder.decode(data, nbits, symbols.size), symbols)
