"""Tests for Huffman-coding the sparse value stream (opt-in, paper section 5.26)."""
from __future__ import annotations

import pytest
import torch

from weight_sharing import ModelCompressor


def make_state(rows=384, cols=256, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {"w": torch.randn(rows, cols, generator=generator) * 0.02,
            "b": torch.zeros(cols)}


def sparse_layers(artifact):
    return [layer for layer in artifact["layers"].values() if layer.get("kind") == "sparse"]


def test_default_archive_is_unchanged():
    """The option must be off by default and leave the stored fields where they were."""
    artifact = ModelCompressor(mode="sparse", sparsity=0.9).compress(make_state())["artifact"]
    layer = sparse_layers(artifact)[0]
    assert "values" in layer
    assert "value_data" not in layer
    keys = list(layer)
    assert keys.index("scale") + 1 == keys.index("values"), keys


def test_coded_archive_stores_the_stream_coded():
    artifact = ModelCompressor(
        mode="sparse", sparsity=0.9, code_values=True
    ).compress(make_state())["artifact"]
    layer = sparse_layers(artifact)[0]
    assert "values" not in layer
    for key in ("value_data", "value_nbits"):
        assert key in layer
    # one table for the whole archive, not one per layer
    assert "value_lengths" in artifact
    assert "value_lengths" not in layer
    assert int(layer["nnz"]) > 0


def test_coded_and_plain_decode_to_the_same_weights():
    state = make_state()
    plain = ModelCompressor(mode="sparse", sparsity=0.9)
    coded = ModelCompressor(mode="sparse", sparsity=0.9, code_values=True)
    a = plain.decompress(plain.compress(state)["artifact"])
    b = coded.decompress(coded.compress(state)["artifact"])
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_coding_saves_bytes_and_bits():
    state = make_state()
    plain = ModelCompressor(mode="sparse", sparsity=0.9)
    coded = ModelCompressor(mode="sparse", sparsity=0.9, code_values=True)
    plain_artifact = plain.compress(state)["artifact"]
    coded_artifact = coded.compress(state)["artifact"]
    assert ModelCompressor.artifact_bytes(coded_artifact, "zip") < \
        ModelCompressor.artifact_bytes(plain_artifact, "zip")
    plain_bits = sum(layer["payload_bits"] for layer in sparse_layers(plain_artifact))
    coded_bits = sum(layer["payload_bits"] for layer in sparse_layers(coded_artifact))
    assert coded_bits < plain_bits


def test_round_trip_through_every_container(tmp_path):
    state = make_state()
    compressor = ModelCompressor(mode="sparse", sparsity=0.9, code_values=True)
    artifact = compressor.compress(state)["artifact"]
    reference = compressor.decompress(artifact)
    for container in ("zip", "packed", "deflate"):
        path = tmp_path / f"coded-{container}.thebat"
        compressor.save(artifact, path, container=container)
        loaded = ModelCompressor.load(path)
        rebuilt = compressor.decompress(loaded)
        assert all(torch.equal(reference[k], rebuilt[k]) for k in reference), container


def test_coding_values_in_another_mode_is_a_no_op():
    """`code_values` only touches the sparse path."""
    state = make_state()
    plain = ModelCompressor(threshold=0.2)
    coded = ModelCompressor(threshold=0.2, code_values=True)
    a = plain.compress(state)["artifact"]
    b = coded.compress(state)["artifact"]
    assert ModelCompressor.artifact_bytes(a, "zip") == ModelCompressor.artifact_bytes(b, "zip")


def test_empty_sparse_stream_is_handled():
    """A tensor with no survivors still round-trips (keep is at least one weight)."""
    state = {"w": torch.zeros(8, 8), "b": torch.zeros(8)}
    compressor = ModelCompressor(mode="sparse", sparsity=0.9, code_values=True)
    artifact = compressor.compress(state)["artifact"]
    out = compressor.decompress(artifact)
    assert torch.allclose(out["w"], state["w"])


def test_a_small_archive_stays_raw_when_coding_would_cost_more():
    """The 256-byte table must not make a small archive bigger."""
    small = {"w": torch.randn(64, 64, generator=torch.Generator().manual_seed(3)) * 0.02}
    plain = ModelCompressor(mode="sparse", sparsity=0.9)
    coded = ModelCompressor(mode="sparse", sparsity=0.9, code_values=True)
    plain_artifact = plain.compress(small)["artifact"]
    coded_artifact = coded.compress(small)["artifact"]
    layer = sparse_layers(coded_artifact)[0]
    assert "values" in layer and "value_data" not in layer
    assert ModelCompressor.artifact_bytes(coded_artifact, "zip") == \
        ModelCompressor.artifact_bytes(plain_artifact, "zip")


def test_bad_sparsity_still_raises():
    with pytest.raises(ValueError):
        ModelCompressor(mode="sparse", sparsity=1.0)
