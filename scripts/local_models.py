#!/usr/bin/env python3
"""Load a released checkpoint into the flat fp32 state dict the codec codes.

The 1B run (docs/local-models.md) starts from checkpoints that ship as bf16 safetensors:
hundreds of tensors, and in the tied-embedding models one storage under two names. The
codec wants a dict of fp32 tensors and would silently count a shared tensor twice, so this
module reads .safetensors without the safetensors package, counts distinct storages once
while recording the aliases, upcasts floating tensors to fp32 and leaves integer and
boolean buffers exactly as stored.

Planned and unmeasured: docs/local-models.md. Nothing in this file is a measurement.

Usage:
    python scripts/local_models.py CHECKPOINT [CHECKPOINT ...]
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import torch

DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
FLOATS = (torch.float64, torch.float32, torch.float16, torch.bfloat16)
STATE_KEYS = ("state_dict", "model", "module")


def read_safetensors(path):
    """The file is an 8-byte header length, a JSON header, then the tensor bytes."""
    raw = Path(path).read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + length])
    body = raw[8 + length:]
    tensors = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = DTYPES[info["dtype"]]
        # torch.frombuffer has no bfloat16 kind, so read the raw uint16 words and view them.
        storage = torch.uint16 if dtype is torch.bfloat16 else dtype
        tensor = torch.frombuffer(bytearray(body[start:end]), dtype=storage)
        if dtype is torch.bfloat16:
            tensor = tensor.view(torch.bfloat16)
        tensors[name] = tensor.reshape(info["shape"])
    return tensors


def read_torch(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        for key in STATE_KEYS:
            if isinstance(payload.get(key), dict):
                return payload[key]
        return payload
    raise TypeError(f"{path} holds {type(payload).__name__}, not a state dict")


def read_state_dict(path):
    path = Path(path)
    if path.suffix == ".safetensors":
        return read_safetensors(path)
    return read_torch(path)


def dedupe(state):
    """Count a storage shared by two names once, and say which name won."""
    unique, aliases, seen = {}, {}, {}
    for name, tensor in state.items():
        key = (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
               tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))
        if key in seen:
            aliases[name] = seen[key]
            continue
        seen[key] = name
        unique[name] = tensor
    return unique, aliases


def upcast(state):
    """fp16/bf16 tensors become fp32; integer buffers are left exactly as stored."""
    return {name: t.float() if t.dtype in FLOATS else t for name, t in state.items()}


def load(path):
    """The flat, deduplicated, float-upcast dict the codec expects, plus its aliases.

    Dedupe runs before the upcast: float() allocates a new storage, so a shared tensor
    would stop being shared and be counted twice if the order were reversed.
    """
    unique, aliases = dedupe(read_state_dict(path))
    return upcast(unique), aliases


def summary(state, aliases=None):
    """One row per tensor the codec will code, with its alias if it shared a storage."""
    aliases = aliases or {}
    return [
        {
            "name": name,
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "parameters": tensor.numel(),
            "bytes": tensor.numel() * tensor.element_size(),
            "alias_of": aliases.get(name),
        }
        for name, tensor in sorted(state.items())
    ]


def main(argv):
    if not argv:
        print("usage: python scripts/local_models.py CHECKPOINT [...]")
        return 2
    for arg in argv:
        state, aliases = load(arg)
        rows = summary(state, aliases)
        wide = max(len(row["name"]) for row in rows)
        for row in rows:
            note = f"  = {row['alias_of']}" if row["alias_of"] else ""
            print(f"{row['name']:<{wide}}  {row['dtype']:>8}  {str(row['shape']):>18}  "
                  f"{row['bytes']:>14,} B{note}")
        params = sum(row["parameters"] for row in rows)
        size = sum(row["bytes"] for row in rows)
        print(f"{len(rows)} tensors, {len(aliases)} aliases, {params:,} elements, {size:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
