#!/usr/bin/env python3
"""What the 289-byte floor is made of, itemised byte by byte.

§5.93 measured the ternary archive's floor as a size — one weight in a one-row tensor costs 289 B —
and used it as the fixed term of the price. It never said what those bytes are. The container is a
15-byte magic plus a zlib stream over a packed artifact, which is itself a 14-byte magic, a four-byte
length, a compressed JSON header and the tensor bytes, so the floor can be taken apart exactly.

Two things are then measurable. First, what each header field costs: the same artifact is repacked
with a field removed and weighed again, and the header's own size is read out of the length field.
Second, whether the deflate container is even the cheaper one at that size — the same artifact can be
written packed, and ``load`` decides by magic, so the comparison is a measurement rather than a
choice of format.

Writes docs/data/floor_fields.json (with a .js twin).

Usage:
    python scripts/floor_fields.py
"""

from __future__ import annotations

import copy
import json
import struct
import sys
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import (  # noqa: E402
    DEFLATE_MAGIC,
    PACKED_MAGIC,
    ModelCompressor,
    pack_artifact,
    pack_deflated,
)

DATA = ROOT / "docs" / "data"
SHAPES = (
    ("one row, one weight", 1, 4, 1),
    ("one row, four weights", 1, 4, 4),
    ("eight rows, eight weights", 8, 8, 8),
    ("eight rows, one weight", 8, 8, 1),
    ("64 rows, 64 weights", 64, 64, 64),
    ("64 rows, one weight", 64, 64, 1),
    ("64 rows, no weights", 64, 64, 0),
    ("256 rows, 256 weights", 256, 256, 256),
)


def build(rows: int, columns: int, weights: int) -> torch.Tensor:
    tensor = torch.zeros(rows, columns, dtype=torch.float32)
    for index in range(min(weights, rows, columns)):
        tensor[index, index] = 1.0
    return tensor


def artifact_of(tensor: torch.Tensor) -> dict:
    compressor = ModelCompressor(mode="ternary", container="deflate", threshold=0.0)
    return compressor.compress({"gates": tensor})["artifact"]


def sizes(artifact: dict) -> tuple:
    return len(pack_artifact(artifact)), len(pack_deflated(artifact))


def strip(*path: str):
    """A mutator that removes one field from a copy of the artifact."""
    def mutate(artifact: dict) -> None:
        node = artifact
        for key in path[:-1]:
            node = node[key]
        node.pop(path[-1])
    return mutate


def main() -> int:
    floor = artifact_of(build(1, 4, 1))
    packed_bytes = pack_artifact(floor)
    deflated = len(pack_deflated(floor))
    packed = len(packed_bytes)
    body = packed_bytes[len(PACKED_MAGIC):]
    (header_length,) = struct.unpack("<I", body[:4])
    header = json.loads(zlib.decompress(body[4:4 + header_length]).decode("utf-8"))
    header_keys = list(header["value"].keys())
    tensors = len(body) - 4 - header_length
    layout = [
        ("deflate magic", len(DEFLATE_MAGIC)),
        ("packed magic", len(PACKED_MAGIC)),
        ("header length", 4),
        ("compressed header", header_length),
        ("tensor bytes", tensors),
        ("zlib's own growth", deflated - len(DEFLATE_MAGIC) - packed),
    ]
    print(f"the floor archive: {deflated} B deflated, {packed} B packed")
    for label, value in layout:
        print(f"  {label:<22}{value:>6} B")
    assert sum(value for label, value in layout if label != "tensor bytes") + tensors == deflated

    fields = (
        ("config, all eight keys", strip("config")),
        ("seven config keys a ternary archive never consults",
         lambda artifact: [artifact["config"].pop(key) for key in
                           ("threshold", "codebook_size", "block_size", "prune_ratio",
                            "sparsity", "scale", "dtype_aware")]),
        ("format string and version", lambda artifact: [artifact.pop("format"),
                                                        artifact.pop("version")]),
        ("the layer's shape", strip("layers", "gates", "shape")),
        ("the layer's dtype", strip("layers", "gates", "dtype")),
        ("shape and dtype together", lambda artifact: [
            artifact["layers"]["gates"].pop("shape"), artifact["layers"]["gates"].pop("dtype")]),
        ("tensor order", strip("tensor_order")),
        ("the top-level mode", strip("mode")),
    )
    costs = []
    for label, mutate in fields:
        artifact = copy.deepcopy(floor)
        mutate(artifact)
        packed_without, deflated_without = sizes(artifact)
        costs.append({"field": label, "packed_without": packed_without,
                      "deflated_without": deflated_without,
                      "deflated_saved": deflated - deflated_without})
        print(f"  {label:<50}{deflated - deflated_without:>5} B of the deflated archive")

    # Both containers over the floor shapes and over trained weights, because packed is a legal
    # container for the same artifact: load() sniffs the magic.
    comparison = []
    for label, rows, columns, weights in SHAPES:
        packed_size, deflated_size = sizes(artifact_of(build(rows, columns, weights)))
        comparison.append({"name": label, "rows": rows, "columns": columns,
                           "parameters": rows * columns, "packed": packed_size,
                           "deflated": deflated_size,
                           "difference": deflated_size - packed_size})
    state = torch.load(ROOT / "test_model.pt", map_location="cpu", weights_only=True)
    for name, tensor in state.items():
        if tensor.dim() != 2:
            continue
        packed_size, deflated_size = sizes(artifact_of(tensor))
        comparison.append({"name": name, "rows": int(tensor.shape[0]),
                           "columns": int(tensor.shape[1]), "parameters": int(tensor.numel()),
                           "packed": packed_size, "deflated": deflated_size,
                           "difference": deflated_size - packed_size})
    print(f"\n{'artifact':<28}{'parameters':>12}{'packed':>9}{'deflate':>9}{'diff':>8}")
    for point in comparison:
        print(f"{point['name']:<28}{point['parameters']:>12,}{point['packed']:>9,}"
              f"{point['deflated']:>9,}{point['difference']:>+8,}")

    # Both containers are readable by the shipped loader, so the smaller one is a choice, not a
    # format change.
    round_trip = {}
    with __import__("tempfile").TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for container in ("packed", "deflate"):
            tensor = build(1, 4, 1)
            compressor = ModelCompressor(mode="ternary", container=container, threshold=0.0)
            size = ModelCompressor.save(compressor.compress({"gates": tensor})["artifact"],
                                        folder / "floor.thebat", container=container)
            restored = compressor.decompress(ModelCompressor.load(folder / "floor.thebat"))
            round_trip[container] = {
                "bytes": size,
                "signs_exact": bool(torch.equal(torch.sign(restored["gates"]),
                                                torch.sign(tensor))),
            }
    print(f"\nboth containers load: {round_trip}")

    wins = [point for point in comparison if point["difference"] < 0]
    loses = [point for point in comparison if point["difference"] > 0]
    print(f"\ndefined: deflate smaller on {len(wins)} of {len(comparison)}, "
          f"larger on {len(loses)}; the best is {min(point['difference'] for point in comparison):+,} B "
          f"on {min(comparison, key=lambda point: point['difference'])['name']}, "
          f"the worst {max(point['difference'] for point in comparison):+,} B on "
          f"{max(comparison, key=lambda point: point['difference'])['name']}")

    payload = {
        "task": "the 289-byte floor itemised, and both containers at every size",
        "floor": {"deflated": deflated, "packed": packed, "layout": dict(layout),
                  "header_bytes": header_length, "tensor_bytes": tensors,
                  "header_keys": header_keys},
        "field_costs": costs,
        "containers": comparison,
        "container_round_trip": round_trip,
        "deflate_wins": len(wins),
        "deflate_loses": len(loses),
        "note": "one field is removed from a copy of the artifact and the file is written again; "
                "the header's own length is read out of the four-byte length field, and every size "
                "is a written file, not an estimate",
    }
    (DATA / "floor_fields.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "floor_fields.js").write_text("window.BAT_FLOOR_FIELDS = " + json.dumps(payload) + ";\n",
                                          encoding="utf-8")
    print(f"\nwrote {DATA / 'floor_fields.json'}")
    assert all(entry["deflated_saved"] > 0 for entry in costs)  # every field costs something
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
