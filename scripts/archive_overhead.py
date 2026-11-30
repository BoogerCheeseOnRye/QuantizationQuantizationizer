#!/usr/bin/env python3
"""Where does a small archive's fixed cost actually sit?

§5.49 attributed 6,146 B of a conv-dominant archive to "container", and a shared codebook
only recovered 176 B. This takes the same archives apart by field — JSON header, per-tensor
code lengths, scales, codebooks, value bytes, coded payload — so the next saving is chosen
from the arithmetic instead of from the biggest-sounding word.

It also prices the obvious candidate before anyone builds it: one Huffman table per archive
instead of one per tensor, counted at the field sizes actually stored.

Writes docs/data/archive_overhead.json (and a .js twin).

Usage:
    python scripts/archive_overhead.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import (  # noqa: E402
    HuffmanCoder, ModelCompressor, code_lengths_from_frequencies)

DATA = ROOT / "docs" / "data"
MODES = {
    "codebook 16": dict(mode="codebook", codebook_size=16),
    "ternary 0.2": dict(mode="ternary", threshold=0.2),
    "sparse 0.95": dict(mode="sparse", sparsity=0.95),
}


def field_bytes(artifact):
    """Bytes stored outside the coded payload, split by what they are for."""
    header = {key: value for key, value in artifact.items() if key != "layers"}
    # The archive writes compact JSON, so count it the way it is stored.
    header_json = len(json.dumps(header, sort_keys=True, default=str, separators=(",", ":")))
    layers_json = len(json.dumps(
        {name: {k: v for k, v in layer.items() if not torch.is_tensor(v) and k != "code_lengths"}
         for name, layer in artifact["layers"].items()},
        sort_keys=True, default=str, separators=(",", ":")))

    totals = {"code_lengths": 0, "scales": 0, "codebooks": 0, "values": 0, "payload": 0}
    tables = 0
    widest = 0
    for layer in artifact["layers"].values():
        if "code_lengths" in layer:
            table = int(torch.as_tensor(layer["code_lengths"]).numel())
            totals["code_lengths"] += table
            tables += 1
            widest = max(widest, table)
        if "scale" in layer:
            totals["scales"] += 4 * int(torch.as_tensor(layer["scale"]).numel())
        if "codebook" in layer:
            totals["codebooks"] += 4 * int(torch.as_tensor(layer["codebook"]).numel())
        if "values" in layer:
            totals["values"] += int(torch.as_tensor(layer["values"]).numel())
        for key in ("data", "value_data"):
            if key in layer:
                totals["payload"] += int(torch.as_tensor(layer[key]).numel())
    totals["layout_json"] = header_json + layers_json
    return totals, tables, widest


def shared_table_variant(artifact):
    """Re-code every layer against one table built from all of their symbols together."""
    symbols = []
    coders = {}
    for name, layer in artifact["layers"].items():
        if "code_lengths" not in layer or "data" not in layer:
            continue
        coder = HuffmanCoder(np.asarray(layer["code_lengths"]))
        count = int(layer.get("position_symbols", layer.get("numel", 0)))
        coders[name] = coder.decode(np.asarray(layer["data"]), int(layer["nbits"]), count)
        symbols.append(coders[name])
    if not symbols:
        return None, 0, 0
    all_symbols = np.concatenate(symbols)
    alphabet = int(max(coder.num_symbols for coder in
                       (HuffmanCoder(np.asarray(layer["code_lengths"]))
                        for layer in artifact["layers"].values() if "code_lengths" in layer)))
    shared = HuffmanCoder(code_lengths_from_frequencies(
        np.bincount(all_symbols, minlength=alphabet)[:alphabet]))
    before = after = 0
    variant = dict(artifact)
    variant["layers"] = {}
    for name, layer in artifact["layers"].items():
        updated = dict(layer)
        if name in coders:
            before += int(layer["nbits"])
            data, nbits = shared.encode(coders[name])
            after += nbits
            updated["code_lengths"] = torch.from_numpy(shared.lengths.copy())
            updated["data"] = torch.from_numpy(data.copy())
            updated["nbits"] = int(nbits)
        variant["layers"][name] = updated
    return variant, before, after


def deflate_bytes(artifact) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "a.thebat"
        return int(ModelCompressor.save(artifact, path, container="deflate"))


def main() -> None:
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)

    models = []
    for label, build in (("§5.48 conv net", SmallCNN), ("conv-dominant", ConvHeavy)):
        torch.manual_seed(0)
        model = build()
        train(model, data, 3)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        weights = sum(value.numel() for value in state.values())
        print(f"{label}: {weights:,} weights")
        entry = {"model": label, "parameters": int(weights), "modes": []}
        for mode, kwargs in MODES.items():
            artifact = ModelCompressor(**kwargs).compress(state)["artifact"]
            total = ModelCompressor.artifact_bytes(artifact)
            fields, tables, widest = field_bytes(artifact)
            stored = sum(fields.values())
            variant, payload_before, payload_after = shared_table_variant(artifact)
            row = {
                "mode": mode,
                "deflate_bytes": deflate_bytes(artifact),
                "shared_deflate_bytes": deflate_bytes(variant) if variant else None,
                "shared_payload_extra_bits": int(payload_after - payload_before),
                "shared_payload_extra_percent": round(
                    100 * (payload_after / payload_before - 1), 1) if payload_before else 0.0,
                "bytes": int(total),
                "ratio": round(4 * weights / total, 2),
                "tensors_with_tables": tables,
                "widest_table": widest,
                **{key: int(value) for key, value in fields.items()},
                "unaccounted": int(total - stored),
                "shared_table_bytes": int(max(widest, 0)),
                "shared_table_saving": int(fields["code_lengths"] - max(widest, 0)),
                "shared_table_percent": round(
                    100 * (fields["code_lengths"] - max(widest, 0)) / total, 1),
            }
            entry["modes"].append(row)
            print(f"   {mode:<12} {total:>7,} B  tables {tables} x {widest} B"
                  f"  shared saves {row['shared_table_saving']:>5,} B ({row['shared_table_percent']}%)")
            print(f"   {'':<12} deflate {row['deflate_bytes']:>7,} B -> shared "
                  f"{row['shared_deflate_bytes']:>7,} B  payload +"
                  f"{row['shared_payload_extra_percent']}% bits")
        models.append(entry)

    payload = {
        "task": "archive bytes by field, and the price of one Huffman table per archive",
        "machine": provenance(),
        "note": "field sizes are counted from the stored tensors; layout_json is the compact JSON "
                "the archive stores, unaccounted is the per-tensor container framing, and "
                "shared_table_saving is code_lengths minus one table of the widest alphabet",
        "models": models,
    }
    (DATA / "archive_overhead.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "archive_overhead.js").write_text(
        "window.BAT_ARCHIVE_OVERHEAD = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'archive_overhead.json'}")


if __name__ == "__main__":
    main()
