"""The fp16 side-channel option: smaller archives, same weights, opt-in only."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from example import create_test_model  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402


def _model_state():
    torch.manual_seed(0)
    model = create_test_model("small")
    return {k: v.detach().clone().float() for k, v in model.state_dict().items()}


def test_default_archive_is_unchanged_by_the_new_option():
    """Published byte counts depend on this: no config key, no bytes."""
    state = _model_state()
    plain = ModelCompressor(mode="ternary", threshold=0.2).compress(state)
    explicit = ModelCompressor(mode="ternary", threshold=0.2, side_dtype="fp32").compress(state)
    assert "side_dtype" not in plain["artifact"]["config"]
    assert ModelCompressor.artifact_bytes(plain["artifact"]) == ModelCompressor.artifact_bytes(
        explicit["artifact"]
    )


def test_fp16_side_channels_are_smaller_and_keep_the_weights():
    state = _model_state()
    sizes = {}
    for side in ("fp32", "fp16"):
        compressor = ModelCompressor(mode="sparse", sparsity=0.95, side_dtype=side)
        artifact = compressor.compress(state)["artifact"]
        sizes[side] = ModelCompressor.artifact_bytes(artifact)
        metrics = compressor.verify(artifact, state)
        sizes[f"cosine_{side}"] = metrics["cosine_similarity_encoded"]
        sizes[f"state_{side}"] = compressor.decompress(artifact)

    assert sizes["fp16"] < sizes["fp32"] * 0.95
    assert abs(sizes["cosine_fp16"] - sizes["cosine_fp32"]) < 1e-4
    for name, tensor in sizes["state_fp32"].items():
        other = sizes["state_fp16"][name]
        assert tensor.dtype == torch.float32 and other.dtype == torch.float32
        # Codes are untouched; what moves is the fp16 rounding of the scale they multiply
        # (encoded layers) or of the tensor itself (passthrough).
        tolerance = 1e-2 if tensor.dim() >= 2 else 1e-3
        assert torch.allclose(tensor, other, rtol=tolerance, atol=1e-6), name


def test_half_precision_is_recorded_and_upcast_on_decode():
    state = _model_state()
    compressor = ModelCompressor(mode="codebook", codebook_size=16, side_dtype="fp16")
    artifact = compressor.compress(state)["artifact"]
    assert artifact["config"]["side_dtype"] == "fp16"
    assert any(layer.get("stored_dtype") == "float16" for layer in artifact["layers"].values())
    rebuilt = compressor.decompress(artifact)
    assert all(t.dtype == torch.float32 for t in rebuilt.values())
