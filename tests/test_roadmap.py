"""Tests for the roadmap features: sparse-index mode, stored least-squares
scales, and delta patches.

These cover the claims the paper makes in Sections 5.11-5.13, so a regression in
the codec shows up as a failing test rather than a stale table.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from weight_sharing import ModelCompressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "roadmap.json"
JS = ROOT / "docs" / "data" / "roadmap.js"


def make_state():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).state_dict()


# -- sparse-index coding ---------------------------------------------------
def test_sparse_roundtrip_is_deterministic():
    state = make_state()
    for sparsity in (0.8, 0.95):
        compressor = ModelCompressor(mode="sparse", sparsity=sparsity)
        artifact = compressor.compress(state)["artifact"]
        rebuilt = compressor.decompress(artifact)
        second = compressor.decompress(compressor.compress(state)["artifact"])
        assert set(rebuilt) == set(state)
        for name, tensor in rebuilt.items():
            assert tensor.shape == state[name].shape
            assert torch.equal(tensor, second[name])


def test_sparse_ratio_grows_with_sparsity():
    state = make_state()
    ratios = [
        ModelCompressor(mode="sparse", sparsity=sparsity).compress(state)["report"]["ratio"]
        for sparsity in (0.8, 0.9, 0.95)
    ]
    assert ratios == sorted(ratios)


def test_sparse_keeps_the_largest_weights():
    state = make_state()
    compressor = ModelCompressor(mode="sparse", sparsity=0.9)
    rebuilt = compressor.decompress(compressor.compress(state)["artifact"])

    weight = state["0.weight"]
    keep = max(1, int(round(0.1 * weight.numel())))
    assert int((rebuilt["0.weight"] != 0).sum().item()) == keep

    magnitudes = weight.reshape(-1).abs()
    kept = magnitudes[rebuilt["0.weight"].reshape(-1) != 0]
    assert float(kept.min()) >= float(torch.topk(magnitudes, keep).values.min()) - 1e-6


def test_sparse_rejects_out_of_range_sparsity():
    with pytest.raises(ValueError):
        ModelCompressor(mode="sparse", sparsity=1.0)


# -- least-squares scales --------------------------------------------------
def test_ls_scale_lowers_rmse_at_identical_size():
    state = make_state()
    mean = ModelCompressor(threshold=0.3, scale="mean")
    ls = ModelCompressor(threshold=0.3, scale="ls")
    artifact_mean = mean.compress(state)["artifact"]
    artifact_ls = ls.compress(state)["artifact"]

    assert ls.verify(artifact_ls, state)["rmse_encoded"] <= mean.verify(
        artifact_mean, state
    )["rmse_encoded"]
    assert ModelCompressor.artifact_bytes(artifact_ls) == ModelCompressor.artifact_bytes(
        artifact_mean
    )


def test_ls_scale_is_the_mean_scale_when_nothing_is_zeroed():
    """Corollary 1: at tau = 0 the least-squares scale is mean |w|."""
    state = make_state()
    mean = ModelCompressor(threshold=0.0, scale="mean")
    ls = ModelCompressor(threshold=0.0, scale="ls")
    rmse_mean = mean.verify(mean.compress(state)["artifact"], state)["rmse_encoded"]
    rmse_ls = ls.verify(ls.compress(state)["artifact"], state)["rmse_encoded"]
    assert rmse_ls == pytest.approx(rmse_mean, rel=1e-9, abs=1e-12)


def test_bad_scale_rule_is_rejected():
    with pytest.raises(ValueError):
        ModelCompressor(scale="median")


# -- delta patches ---------------------------------------------------------
def _base_artifact():
    compressor = ModelCompressor(threshold=0.1)
    state = make_state()
    return compressor, state, compressor.compress(state)["artifact"]


def test_patch_stores_the_edit_and_leaves_other_tensors_alone():
    compressor, _, artifact = _base_artifact()
    name = "0.weight"
    base = compressor._decode_layer(artifact["layers"][name]).reshape(-1)
    indices = torch.tensor([0, 3, 7])
    values = base[indices] + 0.25

    patch = ModelCompressor.make_patch(artifact, {name: (indices, values)})
    patched = ModelCompressor.apply_patch(artifact, patch)
    after = compressor._decode_layer(patched["layers"][name]).reshape(-1)

    assert not torch.equal(after[indices], base[indices])
    # Every value moved in the requested direction, up to the channel scale.
    assert bool((after[indices] > base[indices]).all())
    for other, layer in patched["layers"].items():
        if other == name or layer.get("kind") == "raw":
            continue
        assert torch.equal(layer["data"], artifact["layers"][other]["data"])
        assert torch.equal(layer["code_lengths"], artifact["layers"][other]["code_lengths"])


def test_patch_is_rejected_on_a_different_archive():
    compressor, _, artifact = _base_artifact()
    patch = ModelCompressor.make_patch(artifact, {"0.weight": ([0], [0.5])})
    other = make_state()
    other["0.weight"] = other["0.weight"] + 1.0
    with pytest.raises(ValueError, match="different archive"):
        ModelCompressor.apply_patch(compressor.compress(other)["artifact"], patch)


def test_patch_rejects_unknown_tensor():
    _, _, artifact = _base_artifact()
    with pytest.raises(KeyError):
        ModelCompressor.make_patch(artifact, {"not_a_tensor": ([0], [1.0])})


def test_patch_save_and_load(tmp_path):
    _, _, artifact = _base_artifact()
    patch = ModelCompressor.make_patch(artifact, {"0.weight": ([1, 2], [0.1, -0.1])})
    path = tmp_path / "edits.patch"
    written = ModelCompressor.save_patch(patch, path)

    assert written == path.stat().st_size
    loaded = ModelCompressor.load_patch(path)
    patched = ModelCompressor.apply_patch(artifact, loaded)
    assert set(patched["layers"]) == set(artifact["layers"])


# -- generated data --------------------------------------------------------
def test_roadmap_data_matches_the_claims():
    data = json.loads(DATA.read_text())
    assert [model["id"] for model in data["models"]] == ["mlp_random", "mlp_trained"]
    for model in data["models"]:
        sparse = model["sparse"]
        assert [row["sparsity"] for row in sparse] == [0.90, 0.95, 0.97, 0.99]
        ratios = [row["ratio"] for row in sparse]
        assert ratios == sorted(ratios)
        assert all(row["deterministic"] for row in sparse)

        for row in model["scales"]:
            assert row["ls"]["rmse"] <= row["mean"]["rmse"]
            assert row["ls"]["archive_bytes"] == row["mean"]["archive_bytes"]

        patches = model["patches"]["rows"]
        assert patches[0]["edits"] == 1
        assert [row["patch_bytes"] for row in patches] == sorted(
            row["patch_bytes"] for row in patches
        )
        assert patches[0]["patch_bytes"] < model["patches"]["rows"][-1]["layer_bytes"]


def test_js_twin_matches_json():
    prefix = "window.BAT_ROADMAP = "
    text = JS.read_text()
    assert text.startswith(prefix)
    assert json.loads(text[len(prefix) :].strip().rstrip(";")) == json.loads(DATA.read_text())
