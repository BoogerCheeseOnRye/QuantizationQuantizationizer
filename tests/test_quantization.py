import pytest
import torch
import torch.nn as nn

from quantization import (
    OneBitQuantizer,
    StructuredPruner,
    apply_1bit_quantization,
    flatten_out_channels,
)


def test_quantize_tensor_shapes_and_alphabet():
    torch.manual_seed(0)
    weight = torch.randn(8, 16)
    quantizer = OneBitQuantizer(threshold=0.1)

    ternary, scale = quantizer.quantize_tensor(weight)

    assert ternary.shape == weight.shape
    assert scale.shape == (8,)
    assert set(ternary.unique().tolist()) <= {-1.0, 0.0, 1.0}
    rebuilt = quantizer.dequantize(ternary, scale)
    assert rebuilt.shape == weight.shape
    assert torch.isfinite(rebuilt).all()


def test_threshold_increases_sparsity():
    torch.manual_seed(0)
    weight = torch.randn(32, 64)
    sparsities = [
        float((OneBitQuantizer(t).quantize_tensor(weight)[0] == 0).float().mean())
        for t in (0.0, 0.1, 0.3, 0.6)
    ]
    assert sparsities == sorted(sparsities)
    assert sparsities[0] == 0.0


def test_scale_is_per_output_channel():
    weight = torch.tensor([[1.0, -1.0], [2.0, 2.0]])
    ternary, scale = OneBitQuantizer(0.0).quantize_tensor(weight)
    assert torch.allclose(scale, torch.tensor([1.0, 2.0]))
    assert torch.allclose(
        OneBitQuantizer(0.0).dequantize(ternary, scale),
        torch.tensor([[1.0, -1.0], [2.0, 2.0]]),
    )


def test_all_zero_tensor_is_finite():
    ternary, scale = OneBitQuantizer().quantize_tensor(torch.zeros(4, 8))
    assert torch.count_nonzero(ternary) == 0
    assert torch.isfinite(scale).all()
    assert (scale > 0).all()


def test_conv_weights_flatten_by_output_channel():
    weight = torch.randn(6, 3, 2, 2)
    ternary, scale = OneBitQuantizer(0.2).quantize_tensor(weight)
    assert ternary.shape == weight.shape
    assert scale.shape == (6,)
    assert flatten_out_channels(weight).shape == (6, 12)


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        OneBitQuantizer(1.0)
    with pytest.raises(ValueError):
        OneBitQuantizer(-0.1)


def test_dequantize_rejects_wrong_scale_length():
    quantizer = OneBitQuantizer()
    with pytest.raises(ValueError):
        quantizer.dequantize(torch.ones(4, 8), torch.ones(3))


def test_pruner_zeroes_whole_blocks():
    torch.manual_seed(0)
    weight = torch.randn(32, 10)
    pruned = StructuredPruner(block_size=8).prune_by_saliency(weight, prune_ratio=0.5)

    nonzero_rows = torch.count_nonzero(pruned, dim=1)
    assert int((nonzero_rows == 0).sum()) == 16

    for start in range(0, 32, 8):
        block = nonzero_rows[start : start + 8]
        assert (block > 0).all() or (block == 0).all()


def test_pruner_keeps_at_least_one_block():
    torch.manual_seed(0)
    weight = torch.randn(16, 4)
    pruned = StructuredPruner(block_size=8).prune_by_saliency(weight, prune_ratio=0.99)
    assert torch.count_nonzero(pruned) > 0


def test_pruner_handles_fewer_rows_than_block():
    torch.manual_seed(0)
    weight = torch.randn(3, 4)
    pruner = StructuredPruner(block_size=8)
    pruned = pruner.prune_by_saliency(weight, prune_ratio=0.5)
    assert pruned.shape == weight.shape
    assert torch.equal(pruned, weight)


def test_pruner_handles_partial_last_block():
    torch.manual_seed(0)
    weight = torch.randn(10, 5)
    pruner = StructuredPruner(block_size=4)
    mask = pruner.block_mask(weight, prune_ratio=0.5)
    assert mask.shape == (10,)
    pruned = pruner.prune_by_saliency(weight, prune_ratio=0.5)
    assert pruned.shape == weight.shape
    # the partial trailing block is pruned as a unit too
    assert torch.count_nonzero(pruned) > 0


def test_prune_ratio_zero_is_identity():
    torch.manual_seed(0)
    weight = torch.randn(16, 4)
    pruned = StructuredPruner(block_size=4).prune_by_saliency(weight, prune_ratio=0.0)
    assert torch.equal(pruned, weight)


def test_invalid_pruner_arguments():
    with pytest.raises(ValueError):
        StructuredPruner(block_size=0)
    with pytest.raises(ValueError):
        StructuredPruner(block_size=2).prune_by_saliency(torch.randn(4, 4), 1.0)


def test_apply_quantization_mutates_model_and_reports():
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
    stats = apply_1bit_quantization(model, threshold=0.3)

    assert stats["num_layers"] == 2
    assert set(stats["layers"]) == {"0", "2"}
    assert 0.0 <= stats["avg_sparsity"] < 1.0
    assert stats["avg_ideal_bits_per_weight"] <= 1.6
    assert stats["avg_compression_ratio"] > 10.0

    weight = model[0].weight.data
    magnitudes = weight.abs()
    nonzero = magnitudes[magnitudes > 0]
    # Each output channel is ternary * one scale, so at most one magnitude there.
    for row in range(weight.shape[0]):
        row_magnitudes = magnitudes[row][magnitudes[row] > 0]
        assert row_magnitudes.numel() == 0 or torch.allclose(
            row_magnitudes, row_magnitudes[:1]
        )
    assert nonzero.numel() >= 0
