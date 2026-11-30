#!/usr/bin/env python3
"""The price's own benchmark: 1.44 bytes per connection, against two plain formats.

The price says what this codec charges a netlist — 398 B, 1.44 B per connection and 0.816 B per
thousand entries. That is a description, not an achievement: it says nothing about whether another
format would charge less. Two obvious formats cost a few lines each and store the same thing:

  * edge list    — for each row, its index (delta), its connection count, then each column index
                   (delta) with its sign packed into the low bit; deflated.
  * row bitmask  — for each row, one bit per column saying whether it is set, then a sign bit for
                   each set column; deflated.

Both are lossless for a sign matrix, and both are deflated at the same level as the archive, so the
comparison is format against format rather than one format's container against another's idea. The
paper's archive also carries a 289 B floor (§5.93) that the plain formats do not, which is stated
in the table rather than netted out.

Writes docs/data/netlist_baseline.json (with a .js twin).

Usage:
    python scripts/netlist_baseline.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gate_netlist  # noqa: E402
from gate_netlist import encode  # noqa: E402
from price_check import as_net, build_shifter  # noqa: E402
from price_check import build_increment as increment_16  # noqa: E402
from price_centre import build_decoder, build_increment as increment_12  # noqa: E402

DATA = ROOT / "docs" / "data"
LEVEL = 9
FLOOR = 289  # §5.93, so the container is not credited against the plain formats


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


def edge_list(matrix: torch.Tensor) -> bytes:
    """Row delta, count, then column deltas with the sign in the low bit."""
    stream = bytearray(varint(matrix.shape[1]))  # the width, so the reader can rebuild it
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
    stream += varint(0)  # terminator: a zero row delta with no count
    return bytes(stream)


def row_bitmask(matrix: torch.Tensor) -> bytes:
    """One bit per column per row, then a sign bit for every set column."""
    rows, width = matrix.shape
    bitmap = bytearray((rows * width + 7) // 8)
    signs = bytearray()
    pending = 0
    bits = 0
    for index in range(rows):
        row = matrix[index]
        for column in range(width):
            value = float(row[column])
            if value != 0.0:
                bitmap[(index * width + column) // 8] |= 1 << ((index * width + column) % 8)
                pending = (pending << 1) | (1 if value > 0 else 0)
                bits += 1
                if bits == 8:
                    signs.append(pending)
                    pending = 0
                    bits = 0
        del column
    if bits:
        signs.append(pending << (8 - bits))
    return bytes(varint(width)) + bytes(bitmap) + bytes(signs)


def circuits() -> list:
    return [
        ("8-bit adder", gate_netlist.build_addition(8)[0]),
        ("16-bit adder", gate_netlist.build_addition(16)[0]),
        ("24-bit adder", gate_netlist.build_addition(24)[0]),
        ("4-bit multiplier", gate_netlist.build_multiplication(4)[0]),
        ("6-bit multiplier", gate_netlist.build_multiplication(6)[0]),
        ("12-bit incrementer", as_net(increment_12())),
        ("16-bit incrementer", as_net(increment_16())),
        ("8-bit barrel shifter", as_net(build_shifter())),
        ("4-to-16 decoder", as_net(build_decoder())),
    ]


def main() -> int:
    print(f"{'circuit':<22}{'conn':>7}{'archive':>9}{'-floor':>8}{'edge':>8}{'bitmask':>9}"
          f"{'B/conn':>9}{'edge':>8}{'bitmask':>9}")
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, net in circuits():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            edge = len(zlib.compress(edge_list(matrix), LEVEL))
            mask = len(zlib.compress(row_bitmask(matrix), LEVEL))
            rows.append({
                "name": name,
                "rows": len(net.rows),
                "entries": int(matrix.numel()),
                "connections": connections,
                "archive": size,
                "edge_list": edge,
                "row_bitmask": mask,
                "archive_minus_floor": size - FLOOR,
                "archive_bytes_per_connection": round(size / connections, 3),
                "archive_minus_floor_per_connection": round((size - FLOOR) / connections, 3),
                "edge_bytes_per_connection": round(edge / connections, 3),
                "bitmask_bytes_per_connection": round(mask / connections, 3),
                "archive_wins": size < min(edge, mask),
            })
            row = rows[-1]
            print(f"{name:<22}{connections:>7}{size:>9,}{row['archive_minus_floor']:>8,}"
                  f"{edge:>8,}{mask:>9,}"
                  f"{row['archive_bytes_per_connection']:>9}"
                  f"{row['edge_bytes_per_connection']:>8}"
                  f"{row['bitmask_bytes_per_connection']:>9}")

    wins = sum(1 for row in rows if row["archive_wins"])
    totals = {key: sum(row[key] for row in rows)
              for key in ("archive", "edge_list", "row_bitmask", "connections")}
    print(f"\narchive smaller than both plain formats on {wins} of {len(rows)} circuits")
    print(f"total: archive {totals['archive']:,} B  edge {totals['edge_list']:,} B  "
          f"bitmask {totals['row_bitmask']:,} B")
    print(f"per connection: archive {round(totals['archive'] / totals['connections'], 3)}  "
          f"edge {round(totals['edge_list'] / totals['connections'], 3)}  "
          f"bitmask {round(totals['row_bitmask'] / totals['connections'], 3)}")

    payload = {
        "task": "is the codec's connection price good? the same circuits in two plain formats",
        "note": "all three stored losslessly; the plain formats are deflated at level 9, and the "
                "archive carries the 289 B container floor of §5.93 that they do not",
        "deflate_level": LEVEL,
        "wins": wins,
        "circuits": rows,
        "totals": {key: value for key, value in totals.items()},
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_baseline.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                encoding="utf-8")
    (DATA / "netlist_baseline.js").write_text(
        "window.BAT_NETLIST_BASELINE = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_baseline.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
