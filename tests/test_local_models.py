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

from bat import build_compressor  # noqa: E402
from example import create_test_model  # noqa: E402
from local_models import load, read_safetensors, summary  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402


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


def test_the_loader_reproduces_the_526k_control(tmp_path):
    """The control for the 1B run: the 526k MLP through the loader, against the paper.

    The published archive was written with the zip container; the shipped default is now
    deflate, which is smaller, so the control is run in the container it was published in.
    Both containers are torch.save pickles whose storage ordering moves by a fraction of a
    percent between processes and torch builds, so their byte counts are compared within 1%.
    The payload bits, the sparsity and the decoded tensors are compared exactly.
    """
    results = json.loads((ROOT / "docs" / "data" / "results.json").read_text())
    published = next(
        run for run in results["runs"]
        if run["model"] == "mlp_random" and run["mode"] == "ternary"
        and run["label"] == "ternary t=0.2"
    )
    lossless = json.loads((ROOT / "docs" / "data" / "lossless.json").read_text())
    trained = next(model for model in lossless["models"] if model["name"] == "deep MLP, 526k")

    checkpoint = ROOT / "test_model.pt"
    if not checkpoint.exists():
        # test_model.pt is gitignored; a clean checkout has to build the same control.
        checkpoint = tmp_path / "test_model.pt"
        torch.save(create_test_model("small").state_dict(), checkpoint)
    state, aliases = load(checkpoint)
    fp32 = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
    assert len(state) == trained["tensors"] == 8
    assert aliases == {}
    assert fp32 == trained["fp32_bytes"] == 2104320

    def code(mode, threshold, container):
        compressor = build_compressor(mode=mode, threshold=threshold, codebook_size=16,
                                      block_size=8, prune_ratio=0.0, container=container)
        result = compressor.compress(state)
        archive = tmp_path / f"{mode}-{threshold}-{container}.thebat"
        written = ModelCompressor.save(result["artifact"], archive, container=container)
        return written, result["report"], archive

    written, _, archive = code("lossless", 0.0, "deflate")
    assert abs(written - trained["lossless"]["deflate"]) <= trained["lossless"]["deflate"] * 0.01
    restored = ModelCompressor(mode="lossless", container="deflate").decompress(
        ModelCompressor.load(archive))
    assert all(torch.equal(restored[name], tensor) for name, tensor in state.items())

    written, report, _ = code("ternary", 0.2, "zip")
    assert abs(written - published["archive_bytes"]) <= published["archive_bytes"] * 0.01
    expected = {layer["name"]: layer["bits"]
                for layer in published["layers"] if layer.get("kind") == "ternary"}
    measured = {name: layer["payload_bits"]
                for name, layer in report["layers"].items() if layer["kind"] == "ternary"}
    assert measured == expected
    assert report["sparsity"] == published["sparsity"]

    # The shipped deflate container is byte-stable, so it is the number the README quotes
    # and the one docs/data/control_526k.json records.
    deflated, deflated_report, _ = code("ternary", 0.2, "deflate")
    control = json.loads((ROOT / "docs" / "data" / "control_526k.json").read_text())
    assert abs(deflated - control["ternary"]["deflate"]) <= 16
    assert abs(control["fp32_bytes"] / deflated - control["ternary"]["ratio"]) < 0.01
    assert {name: layer["payload_bits"]
            for name, layer in deflated_report["layers"].items()
            if layer["kind"] == "ternary"} == control["ternary"]["payload_bits"]
    figure = f"{control['ternary']['ratio']:.2f}×"
    zip_figure = f"{control['ternary']['zip_published_ratio']:.2f}×"
    for page in ("README.md", "docs/index.html", "docs/measurements.md"):
        text = (ROOT / page).read_text(encoding="utf-8")
        assert figure in text, page
        assert zip_figure in text, page
    index = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "deflate" in index and "zip" in index


def test_the_dress_rehearsal_record_is_consistent():
    """SmolLM2-135M went through the whole tape; the record and the page must agree."""
    data = json.loads((ROOT / "docs" / "data" / "small_model_rehearsal.json").read_text())
    archives = data["archives"]
    base = data["checkpoint"]["ppl"]

    assert archives["lossless"]["exact"] is True
    assert archives["lossless"]["ppl_delta_percent"] == 0.0
    assert archives["lossless"]["bytes"] < data["checkpoint_bytes"]
    assert archives["ternary"]["ppl"] > 100 * base
    assert archives["codebook"]["cosine"] > 0.98
    assert archives["codebook"]["ppl"] > 100 * base
    page = (ROOT / "docs" / "local-models.md").read_text(encoding="utf-8")
    assert f"{archives['lossless']['ratio_checkpoint']:.2f}" in page
    assert "2,418,847" in page


def test_the_codebook_collapse_is_diagnosed_as_scale_free_per_tensor():
    """The 2.42M PPL is genuine loss in a per-tensor codebook, not a decode defect."""
    data = json.loads((ROOT / "docs" / "data" / "codebook_diagnosis.json").read_text())
    ppl = {key: value["ppl"] for key, value in data["ppl"].items()}

    assert data["inversion"]["max_abs_diff"] == 0.0
    assert ppl["int8_per_tensor [2k]"] < 25          # the pipeline is sound
    assert ppl["int4_per_channel [2k]"] < 100         # 4-bit is usable with scales
    assert ppl["int4_grouped_128 [2k]"] < 100
    assert ppl["codebook [2k]"] > 1000 * ppl["checkpoint [2k]"]
    assert ppl["codebook [8k]"] > ppl["codebook [2k]"]  # not slice noise
    page = (ROOT / "docs" / "local-models.md").read_text(encoding="utf-8")
    assert "grouped-128" in page and "0.9856" in page
