"""The optional arithmetic coder: same codes, fewer bytes, archive version 3."""

import numpy as np
import pytest
import torch

from weight_sharing import ModelCompressor, RansCoder


def small_model(seed: int = 0) -> dict:
    generator = torch.Generator().manual_seed(seed)
    return {
        "layers.0.weight": torch.randn(64, 32, generator=generator) * 0.1,
        "layers.0.bias": torch.randn(64, generator=generator) * 0.1,
        "layers.2.weight": torch.randn(16, 64, generator=generator) * 0.1,
        "layers.2.bias": torch.randn(16, generator=generator) * 0.1,
    }


def test_the_range_coder_round_trips_exactly():
    symbols = np.random.default_rng(0).integers(0, 3, size=5000)
    freqs = RansCoder.frequencies(symbols, 3)
    assert int(freqs.sum()) == RansCoder.SCALE
    assert int((freqs > 0).sum()) == 3
    stream = RansCoder.encode(symbols, freqs)
    assert np.array_equal(RansCoder.decode(stream, symbols.size, freqs), symbols)


def test_a_rans_archive_holds_the_same_codes_in_fewer_bytes():
    state = small_model()
    # τ = 0.5 makes one symbol dominate, which is where a prefix code overpays.
    huffman = ModelCompressor(
        mode="ternary", threshold=0.5, container="packed"
    ).compress(state)["artifact"]
    rans = ModelCompressor(
        mode="ternary", threshold=0.5, container="packed", entropy="rans"
    ).compress(state)["artifact"]

    assert huffman["version"] == 2 and rans["version"] == 3
    assert rans["config"]["entropy"] == "rans"
    assert "entropy" not in huffman["config"], "the default must not change the header"

    left = ModelCompressor(mode="ternary").decompress(huffman)
    right = ModelCompressor(mode="ternary").decompress(rans)
    assert all(torch.equal(left[name], right[name]) for name in left), (
        "the two coders store the same codes, so the weights must match bit for bit"
    )
    assert ModelCompressor.artifact_bytes(rans, "packed") < ModelCompressor.artifact_bytes(
        huffman, "packed"
    )


def test_a_nearly_uniform_alphabet_prefers_huffman():
    """The tax is proportional to skew: at τ = 0 the format should not switch."""
    state = small_model()
    huffman = ModelCompressor(mode="ternary", threshold=0.0, container="packed").compress(
        state
    )["artifact"]
    rans = ModelCompressor(
        mode="ternary", threshold=0.0, container="packed", entropy="rans"
    ).compress(state)["artifact"]
    assert ModelCompressor.artifact_bytes(rans, "packed") >= ModelCompressor.artifact_bytes(
        huffman, "packed"
    ) - 32, "an even alphabet cannot pay for the frequency table"


def test_rans_records_no_checkpoints_because_it_cannot_seek():
    state = small_model()
    artifact = ModelCompressor(mode="ternary", threshold=0.1,
                               entropy="rans").compress(state)["artifact"]
    with pytest.raises(ValueError, match="rANS"):
        ModelCompressor(mode="ternary").decompress_slice(artifact, "layers.0.weight", 0, 8)
    for layer in artifact["layers"].values():
        assert "checkpoints" not in layer


def test_rans_is_refused_where_it_is_not_implemented():
    with pytest.raises(ValueError, match="sparse"):
        ModelCompressor(mode="sparse", entropy="rans")
    with pytest.raises(ValueError, match="seek"):
        ModelCompressor(entropy="rans", checkpoint_every=64)
    with pytest.raises(ValueError, match="entropy must be"):
        ModelCompressor(entropy="arithmetic")


def test_rans_archives_patch_and_round_trip_in_every_container(tmp_path):
    state = small_model()
    artifact = ModelCompressor(mode="ternary", threshold=0.1,
                               entropy="rans").compress(state)["artifact"]
    base = ModelCompressor(mode="ternary").decompress(artifact)["layers.0.weight"].reshape(-1)
    # Copy a value the codec already stores within the same output channel (indices 0
    # and 5 sit in one row), so the edit is exactly representable after re-encoding.
    patch = ModelCompressor.make_patch(artifact, {"layers.0.weight": ([0], [float(base[5])])})
    patched = ModelCompressor.apply_patch(artifact, patch)
    assert patched["version"] == 3, "a patch must not silently downgrade the archive"

    restored = ModelCompressor(mode="ternary").decompress(patched)
    flat = restored["layers.0.weight"].reshape(-1)
    # Re-encoding refits the channel scale, so the edit snaps to the codec's resolution.
    step = float(torch.as_tensor(artifact["layers"]["layers.0.weight"]["scale"]).max())
    assert abs(float(flat[0]) - float(base[5])) <= step + 1e-6

    for container in ("packed", "deflate", "zip"):
        path = tmp_path / f"archive_{container}.thebat"
        written = ModelCompressor.save(patched, path, container=container)
        assert written == path.stat().st_size
        again = ModelCompressor(mode="ternary").decompress(ModelCompressor.load(path))
        assert all(torch.equal(restored[name], again[name]) for name in again)
