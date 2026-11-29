"""Tests for the deflated container.

The risk with a third container is a loader that guesses wrong and hands back an
archive that is subtly not the one written, so these tests pin the magic-byte sniffing,
byte-exact sizes, and that the deflated form is never larger than the packed one.
"""
from __future__ import annotations

import torch

from weight_sharing import (
    DEFLATE_MAGIC,
    PACKED_MAGIC,
    ModelCompressor,
    pack_artifact,
    pack_deflated,
    unpack_artifact,
    unpack_deflated,
)


def make_state(rows=64, cols=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        "w": torch.randn(rows, cols, generator=generator) * 0.02,
        "b": torch.zeros(cols),
    }


def test_round_trip_matches_the_packed_artifact():
    artifact = ModelCompressor(threshold=0.2).compress(make_state())["artifact"]
    deflated = pack_deflated(artifact)
    assert deflated.startswith(DEFLATE_MAGIC)
    assert not deflated.startswith(PACKED_MAGIC)

    rebuilt = unpack_deflated(deflated)
    packed_rebuilt = unpack_artifact(pack_artifact(artifact))
    for name in rebuilt["layers"]:
        for field in ("data", "scale"):
            a = rebuilt["layers"][name].get(field)
            b = packed_rebuilt["layers"][name].get(field)
            if torch.is_tensor(a):
                assert torch.equal(a, b), (name, field)


def test_deflate_is_smaller_for_every_mode():
    state = make_state(128, 128)
    for setting in (
        {"threshold": 0.2},
        {"mode": "codebook", "codebook_size": 8},
        {"mode": "sparse", "sparsity": 0.9},
    ):
        artifact = ModelCompressor(**setting).compress(state)["artifact"]
        zip_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
        packed = ModelCompressor.artifact_bytes(artifact, "packed")
        deflated = ModelCompressor.artifact_bytes(artifact, "deflate")
        assert deflated <= packed, setting
        assert packed <= zip_bytes, setting


def test_save_and_load_sniff_the_container(tmp_path):
    artifact = ModelCompressor(threshold=0.3).compress(make_state())["artifact"]
    compressor = ModelCompressor(threshold=0.3)

    for container, magic in (("deflate", DEFLATE_MAGIC), ("packed", PACKED_MAGIC)):
        path = tmp_path / f"model-{container}.thebat"
        written = ModelCompressor.save(artifact, path, container=container)
        assert path.stat().st_size == written
        assert written == ModelCompressor.artifact_bytes(artifact, container)
        assert path.read_bytes().startswith(magic)
        loaded = ModelCompressor.load(path)
        assert torch.equal(
            compressor.decompress(loaded)["w"], compressor.decompress(artifact)["w"]
        )


def test_deflate_is_deterministic():
    artifact = ModelCompressor(threshold=0.2).compress(make_state())["artifact"]
    assert pack_deflated(artifact) == pack_deflated(artifact)


def test_tampered_or_truncated_streams_raise():
    import pytest

    artifact = ModelCompressor(threshold=0.2).compress(make_state())["artifact"]
    data = pack_deflated(artifact)
    with pytest.raises(ValueError, match="not a .*deflated"):
        unpack_deflated(b"NOTTHEBAT" + data[len(DEFLATE_MAGIC):])
    with pytest.raises(Exception):
        unpack_deflated(data[: len(DEFLATE_MAGIC) + 8])
