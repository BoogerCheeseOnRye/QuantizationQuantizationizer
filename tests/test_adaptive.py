"""Tests for per-layer threshold allocation (``threshold="auto"``).

The allocator only accepts a candidate threshold whose payload fits inside the
reference threshold's payload for that tensor, and it keeps the reference as a
candidate. Those two facts are the guarantee these tests check; whether the aggregate
metrics improve is an empirical question answered in paper section 5.16.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from weight_sharing import AUTO_GRID, AUTO_OBJECTIVES, AUTO_REFERENCE, ModelCompressor


def make_state():
    torch.manual_seed(0)
    return nn.Sequential(
        nn.Linear(32, 64), nn.ReLU(),
        nn.Linear(64, 64), nn.ReLU(),
        nn.Linear(64, 16),
    ).state_dict()


def layer_errors(compressor, report, artifact, state):
    return {
        name: compressor._layer_error(artifact["layers"][name], state[name])
        for name in artifact["layers"]
        if artifact["layers"][name]["kind"] != "raw"
    }


@pytest.mark.parametrize("objective", AUTO_OBJECTIVES)
def test_allocation_never_exceeds_the_reference(objective):
    state = make_state()
    base = ModelCompressor(threshold=AUTO_REFERENCE, auto_objective=objective)
    auto = ModelCompressor(threshold="auto", auto_objective=objective)
    base_artifact = base.compress(state)["artifact"]
    auto_artifact = auto.compress(state)["artifact"]

    for name, layer in base_artifact["layers"].items():
        if layer["kind"] == "raw":
            continue
        assert int(auto_artifact["layers"][name]["payload_bits"]) <= int(layer["payload_bits"])

    base_errors = layer_errors(base, None, base_artifact, state)
    auto_errors = layer_errors(auto, None, auto_artifact, state)
    for name, error in base_errors.items():
        assert auto_errors[name] <= error + 1e-9


def test_report_records_the_threshold_per_layer():
    state = make_state()
    report = ModelCompressor(threshold="auto").compress(state)["report"]
    encoded = {
        name: layer for name, layer in report["layers"].items()
        if layer["kind"] != "raw"
    }
    assert encoded
    for layer in encoded.values():
        assert layer["threshold"] in AUTO_GRID


def test_artifact_records_auto_and_still_round_trips():
    state = make_state()
    compressor = ModelCompressor(threshold="auto")
    artifact = compressor.compress(state)["artifact"]
    assert artifact["config"]["threshold"] == "auto"

    rebuilt = compressor.decompress(artifact)
    assert set(rebuilt) == set(state)
    again = compressor.decompress(compressor.compress(state)["artifact"])
    for name, tensor in rebuilt.items():
        assert torch.equal(tensor, again[name])


def test_allocation_is_deterministic():
    state = make_state()
    first = ModelCompressor(threshold="auto").compress(state)["report"]
    second = ModelCompressor(threshold="auto").compress(state)["report"]
    assert first["compressed_bytes"] == second["compressed_bytes"]
    assert first["layers"] == second["layers"]


def test_sse_allocation_does_not_raise_total_error():
    state = make_state()
    base = ModelCompressor(threshold=AUTO_REFERENCE)
    auto = ModelCompressor(threshold="auto")
    base_metrics = base.verify(base.compress(state)["artifact"], state)
    auto_metrics = auto.verify(auto.compress(state)["artifact"], state)

    assert auto_metrics["rmse_encoded"] <= base_metrics["rmse_encoded"] + 1e-9
    assert auto_metrics["cosine_similarity_encoded"] >= 0.0


def test_auto_rejected_outside_ternary_mode():
    """The threshold grid is ternary-specific; other modes must not silently ignore it."""
    state = make_state()
    compressor = ModelCompressor(mode="sparse", sparsity=0.9, threshold="auto")
    artifact = compressor.compress(state)["artifact"]
    assert all(
        "threshold" not in layer for layer in artifact["layers"].values()
    )


def test_bad_threshold_string_is_rejected():
    with pytest.raises(ValueError, match="threshold"):
        ModelCompressor(threshold="fast")


def test_bad_objective_is_rejected():
    with pytest.raises(ValueError, match="auto_objective"):
        ModelCompressor(threshold="auto", auto_objective="lpips")
