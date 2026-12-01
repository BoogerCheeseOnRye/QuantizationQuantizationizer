"""Tests for the two archive containers.

``zip`` is torch.save; ``packed`` is one zlib-compressed header plus raw tensor bytes.
The payload must be identical either way, so these tests check exact decode equality,
the size claim from paper section 5.15, and that both containers load through the same
classmethod.
"""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from weight_sharing import (
    CONTAINERS,
    PACKED_MAGIC,
    ModelCompressor,
    pack_artifact,
    unpack_artifact,
)

SETTINGS = (
    ("ternary", {"threshold": 0.2}),
    ("codebook", {"codebook_size": 16}),
    ("sparse", {"sparsity": 0.95}),
)


def make_state():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)).state_dict()


@pytest.mark.parametrize("mode,kwargs", SETTINGS)
def test_packed_container_is_bit_exact(mode, kwargs):
    compressor = ModelCompressor(mode=mode, **kwargs)
    artifact = compressor.compress(make_state())["artifact"]
    reference = compressor.decompress(artifact)
    repacked = compressor.decompress(unpack_artifact(pack_artifact(artifact)))

    assert set(repacked) == set(reference)
    for name, tensor in reference.items():
        assert torch.equal(tensor, repacked[name])


@pytest.mark.parametrize("mode,kwargs", SETTINGS)
def test_packed_is_never_larger(mode, kwargs):
    artifact = ModelCompressor(mode=mode, **kwargs).compress(make_state())["artifact"]
    zip_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
    packed_bytes = ModelCompressor.artifact_bytes(artifact, "packed")
    assert packed_bytes < zip_bytes


def test_packed_stream_starts_with_the_magic():
    artifact = ModelCompressor().compress(make_state())["artifact"]
    assert pack_artifact(artifact).startswith(PACKED_MAGIC)


def test_report_and_file_agree_for_both_containers(tmp_path):
    state = make_state()
    for container in CONTAINERS:
        compressor = ModelCompressor(threshold=0.2, container=container)
        result = compressor.compress(state)
        artifact, report = result["artifact"], result["report"]
        path = tmp_path / f"model-{container}.thebat"
        written = ModelCompressor.save(artifact, path, container=container)

        assert written == path.stat().st_size
        if container == "packed":
            # Byte-exact both ways: the packed stream carries no per-file metadata.
            assert written == ModelCompressor.artifact_bytes(artifact, container)
            assert report["compressed_bytes"] == written
        else:
            # The zip records the file name, so the file is a little larger than the
            # in-memory size the report quotes; the CLI overwrites the report with the
            # measured file size after writing.
            assert 0 <= written - ModelCompressor.artifact_bytes(artifact, container) < 512
            assert report["compressed_bytes"] <= written

        loaded = ModelCompressor.load(path)
        for name, tensor in compressor.decompress(artifact).items():
            assert torch.equal(tensor, compressor.decompress(loaded)[name])


def test_packed_archive_round_trips_through_load(tmp_path):
    state = make_state()
    compressor = ModelCompressor(threshold=0.2, container="packed")
    artifact = compressor.compress(state)["artifact"]
    path = tmp_path / "packed.thebat"
    ModelCompressor.save(artifact, path, container="packed")

    with open(path, "rb") as handle:
        assert handle.read(len(PACKED_MAGIC)) == PACKED_MAGIC

    loaded = ModelCompressor.load(path)
    assert loaded["format"] == ModelCompressor.FORMAT
    assert loaded["mode"] == "ternary"


def test_patch_digest_ignores_the_container():
    """A patch made from an in-memory artifact applies regardless of container."""
    state = make_state()
    compressor = ModelCompressor(threshold=0.1)
    artifact = compressor.compress(state)["artifact"]
    repacked = unpack_artifact(pack_artifact(artifact))
    assert ModelCompressor.artifact_digest(repacked) == ModelCompressor.artifact_digest(artifact)

    patch = ModelCompressor.make_patch(repacked, {"0.weight": ([0], [0.5])})
    patched = ModelCompressor.apply_patch(artifact, patch)
    assert set(patched["layers"]) == set(artifact["layers"])


def test_unknown_container_is_rejected():
    with pytest.raises(ValueError, match="container"):
        ModelCompressor(container="tar")
    artifact = ModelCompressor().compress(make_state())["artifact"]
    with pytest.raises(ValueError, match="container"):
        ModelCompressor.artifact_bytes(artifact, "tar")


def test_corrupt_packed_stream_is_rejected(tmp_path):
    artifact = ModelCompressor().compress(make_state())["artifact"]
    blob = pack_artifact(artifact)
    path = tmp_path / "broken.thebat"
    path.write_bytes(blob[: len(PACKED_MAGIC) + 6])
    with pytest.raises(Exception):
        ModelCompressor.load(path)


def test_foreign_file_is_rejected(tmp_path):
    path = tmp_path / "foreign.thebat"
    torch.save({"format": "something-else"}, path)
    with pytest.raises(ValueError, match="not a the-bat archive"):
        ModelCompressor.load(path)


def test_archive_versions_are_two_for_huffman_and_three_for_rans():
    """The format's version field is 2 for Huffman and 3 for the rANS option, as documented."""
    state = make_state()
    huffman = ModelCompressor(entropy="huffman").compress(state)["artifact"]
    rans = ModelCompressor(entropy="rans").compress(state)["artifact"]
    assert huffman["version"] == ModelCompressor.VERSION == 2
    assert rans["version"] == ModelCompressor.MAX_VERSION == 3
    # The reader accepts both: the version-3 archive decompresses to the same keys.
    assert set(ModelCompressor(entropy="rans").decompress(rans)) == set(state)
