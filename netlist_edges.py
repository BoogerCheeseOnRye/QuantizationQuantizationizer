#!/usr/bin/env python3
"""An edge-list archive for sign matrices: the format §5.94 measured and did not adopt.

A ternary netlist is a tensor of −1, 0 and +1 with almost all of it zero, and the shipped codec
stores it as a dense tensor of symbols, which charges for the zeros. This module stores what is set:
for each non-empty row, the row's index as a delta, its connection count, then each column as a
column delta with the sign in the low bit, all as varints, deflated. Rows with nothing in them are
not written at all.

It is a separate module rather than a fifth `ModelCompressor` mode on purpose: adding a mode to the
shipped artifact format moves every size the paper has published, and §5.94–§5.98 cost that format's
deficits out honestly instead. What is here is the writer those sections measured, with a round trip
and a header, so a reader can use it without waiting for the format change.

Format: the magic ``BATEDG1``, a JSON header (tensor names, shapes, non-zero counts), then one
deflated stream per tensor. Values must lie in {−1, 0, +1}; anything else is refused rather than
rounded, because rounding silently is what §5.79 showed changes a circuit.

Usage:
    python netlist_edges.py --check      # round-trip the nine machines of §5.99
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path
from typing import Dict

import torch

MAGIC = b"BATEDG1"
LEVEL = 9


def varint(value: int) -> bytes:
    out = bytearray()
    while True:
        chunk = value & 0x7F
        value >>= 7
        if value:
            out.append(chunk | 0x80)
        else:
            out.append(chunk)
            return bytes(out)


def zigzag(value: int) -> int:
    return (value << 1) ^ (value >> 63)


def read_varint(data: bytes, position: int) -> tuple:
    value = 0
    shift = 0
    while True:
        byte = data[position]
        position += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, position
        shift += 7


def encode_matrix(matrix: torch.Tensor) -> bytes:
    """One sign matrix as an uncompressed edge stream.

    The count of non-empty rows is in the header rather than a terminator on the stream: the first
    row's delta encodes as zero, so a zero terminator would be ambiguous.
    """
    occupied = int((matrix != 0).any(dim=1).sum()) if matrix.numel() else 0
    stream = bytearray(varint(int(matrix.shape[0])))
    stream += varint(int(matrix.shape[1]))
    stream += varint(occupied)
    previous_row = 0
    for index in range(matrix.shape[0]):
        columns = matrix[index].nonzero().reshape(-1)
        if columns.numel() == 0:
            continue
        stream += varint(zigzag(index - previous_row))
        stream += varint(int(columns.numel()))
        previous_row = index
        previous_column = 0
        for column in columns.tolist():
            sign = 1 if matrix[index, column] > 0 else 0
            stream += varint(zigzag(column - previous_column) * 2 + sign)
            previous_column = column
    return bytes(stream)


def decode_matrix(stream: bytes) -> torch.Tensor:
    """Rebuild the matrix: every value is exactly −1, 0 or +1."""
    rows, position = read_varint(stream, 0)
    columns, position = read_varint(stream, position)
    occupied, position = read_varint(stream, position)
    matrix = torch.zeros(rows, columns, dtype=torch.float32)
    index = 0
    for _ in range(occupied):
        delta, position = read_varint(stream, position)
        # A zigzagged delta is not "negative" and "minus one": magnitude matters, and the writer
        # only emits 0 or positive deltas today, which is what hid this (§5.103).
        index += -(delta >> 1) - 1 if delta & 1 else delta >> 1
        count, position = read_varint(stream, position)
        column = 0
        for _ in range(count):
            code, position = read_varint(stream, position)
            column += -1 if (code >> 1) & 1 else code >> 2
            matrix[index, column] = 1.0 if code & 1 else -1.0
    return matrix


def save(state: Dict[str, torch.Tensor], path: Path) -> int:
    """Write a state dict of sign matrices; returns the bytes on disk."""
    header = {"format": "bat-edges", "version": 1, "tensors": []}
    streams = []
    for name, tensor in state.items():
        if tensor.dtype not in (torch.float32, torch.float64):
            raise ValueError(f"{name}: edges need a float tensor, got {tensor.dtype}")
        values = tensor.detach()
        if values.numel() and not torch.all(torch.isin(values, torch.tensor([-1.0, 0.0, 1.0]))):
            raise ValueError(f"{name}: edges store signs, so values must be -1, 0 or +1")
        header["tensors"].append({"name": name, "shape": list(values.shape),
                                  "nonzero": int((values != 0).sum())})
        streams.append(zlib.compress(encode_matrix(values), LEVEL))
    blob = bytearray(MAGIC)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += varint(len(header_bytes))
    blob += header_bytes
    for stream in streams:
        blob += varint(len(stream))
        blob += stream
    Path(path).write_bytes(bytes(blob))
    return len(blob)


def load(path: Path) -> Dict[str, torch.Tensor]:
    """Read back a state dict of sign matrices."""
    blob = Path(path).read_bytes()
    if not blob.startswith(MAGIC):
        raise ValueError("not a bat-edges archive")
    position = len(MAGIC)
    length, position = read_varint(blob, position)
    header = json.loads(blob[position:position + length].decode("utf-8"))
    position += length
    state: Dict[str, torch.Tensor] = {}
    for entry in header["tensors"]:
        size, position = read_varint(blob, position)
        matrix = decode_matrix(zlib.decompress(blob[position:position + size]))
        position += size
        if list(matrix.shape) != entry["shape"]:
            raise ValueError(f"{entry['name']}: shape {list(matrix.shape)} in a "
                             f"{entry['shape']} header")
        state[entry["name"]] = matrix
    return state


def main(argv: list) -> int:
    if "--check" not in argv:
        print(__doc__)
        return 1
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts"))
    import tempfile  # noqa: E402

    from price_machines import circuits  # noqa: E402

    total = 0
    with tempfile.TemporaryDirectory() as scratch:
        for name, _section, net in circuits():
            matrix = net.matrix()
            path = Path(scratch) / "gates.batedges"
            size = save({"gates": matrix}, path)
            restored = load(path)["gates"]
            assert torch.equal(restored, matrix), f"{name}: round trip failed"
            total += size
            print(f"{name:<30}{int((matrix != 0).sum()):>7} conn{size:>9,} B  exact")
    print(f"\nnine machines: {total:,} B")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
