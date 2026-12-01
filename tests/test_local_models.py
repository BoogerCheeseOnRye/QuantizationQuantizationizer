"""The loader the 1B run starts from: docs/local-models.md is the plan, this is its input.

A released checkpoint is not a 526k MLP state dict: it is bf16 safetensors, hundreds of
tensors, and in the tied-embedding models one storage under two names. These tests hold
the loader to that shape before any measurement depends on it.
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from local_models import load, read_safetensors, summary  # noqa: E402


def write_safetensors(path, entries):
    """A minimal writer: 8-byte header length, JSON header, then contiguous tensor bytes."""
    header, blobs, offset = {}, [], 0
    for name, tensor in entries.items():
        blob = tensor.contiguous().numpy().tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(tensor.shape),
            "data_offsets": [offset, offset + len(blob)],
        }
        blobs.append(blob)
        offset += len(blob)
    raw = json.dumps(header).encode()
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def test_a_tied_tensor_is_counted_once_and_named(tmp_path):
    """Llama-3.2 ties the embedding to the head; coding both would inflate the archive."""
    weight = torch.randn(6, 4)
    path = tmp_path / "tied.pt"
    torch.save({"state_dict": {"embed.weight": weight, "lm_head.weight": weight}}, path)

    state, aliases = load(path)

    assert list(state) == ["embed.weight"]
    assert aliases == {"lm_head.weight": "embed.weight"}


def test_half_precision_is_upcast_before_the_codec_sees_it(tmp_path):
    half = torch.tensor([[1.5, -2.25], [0.0, 3.0]], dtype=torch.bfloat16)
    path = tmp_path / "half.pt"
    torch.save({"state_dict": {"w": half}}, path)

    state, _ = load(path)

    assert state["w"].dtype is torch.float32
    assert torch.equal(state["w"], half.float())


def test_integer_buffers_are_left_alone(tmp_path):
    path = tmp_path / "ints.pt"
    torch.save({"state_dict": {"w": torch.randn(2, 2), "rotary": torch.arange(4, dtype=torch.int64)}},
               path)

    state, _ = load(path)

    assert state["rotary"].dtype is torch.int64
    assert torch.equal(state["rotary"], torch.arange(4))


def test_the_safetensors_reader_matches_what_was_written(tmp_path):
    path = tmp_path / "tiny.safetensors"
    entries = {"a.weight": torch.randn(3, 5), "b.bias": torch.randn(3)}
    write_safetensors(path, entries)

    tensors = read_safetensors(path)

    assert set(tensors) == set(entries)
    for name, tensor in entries.items():
        assert torch.equal(tensors[name], tensor)


def test_the_summary_sizes_what_will_be_coded(tmp_path):
    weight = torch.randn(10, 10)
    path = tmp_path / "sum.pt"
    torch.save({"embed.weight": weight, "lm_head.weight": weight}, path)

    state, aliases = load(path)
    rows = summary(state, aliases)

    assert len(rows) == 1
    assert rows[0]["parameters"] == 100
    assert rows[0]["bytes"] == 400
    assert rows[0]["dtype"] == "torch.float32"
