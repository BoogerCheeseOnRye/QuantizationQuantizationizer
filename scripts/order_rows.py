#!/usr/bin/env python3
"""Does the order rows are written in matter, and can the shipped format express it?

§5.102 ended on repetition: deflate's gain over an order-1 rate falls as matched tokens rise, so
the cheapest thing to hand a matcher is more repetition. The edge stream writes rows in index
order and writes a signed delta between them, so the format already looks as if it accepts any
order. This script tests four: index order (what the module does), reverse index order (a control
that keeps rows adjacent but changes direction), lexicographic order of the column pattern (which
puts identical rows next to each other), and pattern length then lexicographic (a weak
Cuthill–McKee substitute — rows of the same degree together).

Every stream is decoded back and compared to its matrix before it is measured, and each ordered
stream is also handed to the shipped decoder, because that decoder may not accept what the encoder
can write.

Writes docs/data/order_rows.json (with a .js twin).

Usage:
    python scripts/order_rows.py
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

import netlist_edges  # noqa: E402
from price_edges import held_out  # noqa: E402
from price_machines import circuits as machines  # noqa: E402

DATA = ROOT / "docs" / "data"
ORDERS = ("index", "reverse", "pattern", "length")


def rows_of(matrix: torch.Tensor) -> list:
    """Every non-empty row as (index, columns, signs)."""
    rows = []
    for index in range(matrix.shape[0]):
        columns = matrix[index].nonzero().reshape(-1).tolist()
        if columns:
            rows.append((index, columns, [1 if matrix[index, column] > 0 else 0
                                          for column in columns]))
    return rows


def arranged(rows: list, order: str) -> list:
    if order == "index":
        return rows
    if order == "reverse":
        return list(reversed(rows))
    if order == "pattern":
        return sorted(rows, key=lambda row: (row[1], row[2]))
    if order == "length":
        return sorted(rows, key=lambda row: (len(row[1]), row[1], row[2]))
    raise ValueError(order)


def encode(matrix: torch.Tensor, order: str) -> bytes:
    """The module's stream, with the rows written in a chosen order.

    Structurally identical to ``netlist_edges.encode_matrix``: the row delta is zigzagged, so a
    negative delta is representable.
    """
    rows = arranged(rows_of(matrix), order)
    stream = bytearray()
    stream += netlist_edges.varint(int(matrix.shape[0]))
    stream += netlist_edges.varint(int(matrix.shape[1]))
    stream += netlist_edges.varint(len(rows))
    previous = 0
    for index, columns, signs in rows:
        stream += netlist_edges.varint(netlist_edges.zigzag(index - previous))
        previous = index
        stream += netlist_edges.varint(len(columns))
        previous_column = 0
        for column, sign in zip(columns, signs):
            stream += netlist_edges.varint(netlist_edges.zigzag(column - previous_column) * 2 + sign)
            previous_column = column
    return bytes(stream)


def decode(stream: bytes) -> torch.Tensor:
    """The same stream read back with the signed row delta decoded properly."""
    rows, position = netlist_edges.read_varint(stream, 0)
    columns, position = netlist_edges.read_varint(stream, position)
    occupied, position = netlist_edges.read_varint(stream, position)
    matrix = torch.zeros(rows, columns, dtype=torch.float32)
    index = 0
    for _ in range(occupied):
        delta, position = netlist_edges.read_varint(stream, position)
        index += -(delta >> 1) - 1 if delta & 1 else delta >> 1
        count, position = netlist_edges.read_varint(stream, position)
        column = 0
        for _ in range(count):
            code, position = netlist_edges.read_varint(stream, position)
            column += code >> 2
            matrix[index, column] = 1.0 if code & 1 else -1.0
    return matrix


def decode_legacy(stream: bytes) -> torch.Tensor:
    """The row-delta rule `decode_matrix` used before §5.103, kept here so the probe reproduces it.

    It adds −1 for any odd delta instead of the magnitude the zigzag encoded, so it is exact only
    for deltas of 0, +1 and −1.
    """
    rows, position = netlist_edges.read_varint(stream, 0)
    columns, position = netlist_edges.read_varint(stream, position)
    occupied, position = netlist_edges.read_varint(stream, position)
    matrix = torch.zeros(rows, columns, dtype=torch.float32)
    index = 0
    for _ in range(occupied):
        delta, position = netlist_edges.read_varint(stream, position)
        index += -1 if delta & 1 else delta >> 1
        count, position = netlist_edges.read_varint(stream, position)
        column = 0
        for _ in range(count):
            code, position = netlist_edges.read_varint(stream, position)
            column += code >> 2
            matrix[index, column] = 1.0 if code & 1 else -1.0
    return matrix


def repeats(rows: list, order: str) -> dict:
    """How many rows sit next to an identical row, under one order."""
    sequence = [tuple(row[1] + row[2]) for row in arranged(rows, order)]
    adjacent = sum(1 for left, right in zip(sequence, sequence[1:]) if left == right)
    return {"adjacent_identical": adjacent, "distinct": len(set(sequence))}


def main() -> int:
    scratch = tempfile.TemporaryDirectory()
    folder = Path(scratch.name)
    floor = netlist_edges.save({"gates": torch.zeros(1, 1)}, folder / "empty.batedges")
    archives = ([("machine", name, net.matrix()) for name, _s, net in machines()]
                + [("circuit", name, net.matrix()) for name, net in held_out()])
    # Two of them are built by both families and are the same matrix, so they are counted once.
    shared = sorted({name for family, name, _m in archives if family == "machine"}
                    & {name for family, name, _m in archives if family == "circuit"})
    seen = set()
    archives = [(family, name, matrix) for family, name, matrix in archives
                if not (name in seen or seen.add(name))]

    points = []
    for family, name, matrix in archives:
        rows = rows_of(matrix)
        current = netlist_edges.encode_matrix(matrix)
        archive = netlist_edges.save({"gates": matrix}, folder / "gates.batedges")
        header = archive - len(zlib.compress(current, netlist_edges.LEVEL))
        entry = {"name": name, "family": family, "rows": len(rows), "bytes": archive,
                 "header": header, "shape": list(matrix.shape)}
        for order in ORDERS:
            stream = encode(matrix, order)
            assert torch.equal(decode(stream), matrix), (name, order)
            entry[order] = len(zlib.compress(stream, netlist_edges.LEVEL))
            entry[f"raw_{order}"] = len(stream)
            # What the pre-§5.103 row-delta rule makes of it; index order is the only one the
            # writer has ever produced, which is why the rule was never exercised.
            try:
                restored = decode_legacy(zlib.decompress(zlib.compress(stream, netlist_edges.LEVEL)))
                entry[f"legacy_decoder_{order}"] = (
                    "exact" if torch.equal(restored, matrix) else "wrong")
            except Exception as error:  # a row placed outside the matrix, most often
                entry[f"legacy_decoder_{order}"] = type(error).__name__
        entry["distinct_patterns"] = repeats(rows, "index")["distinct"]
        entry["adjacent_identical"] = {order: repeats(rows, order)["adjacent_identical"]
                                       for order in ORDERS}
        points.append(entry)
        best = min(ORDERS, key=lambda order: entry[order])
        print(f"{name:<30}{family:>8}{header:>6} hdr  " +
              "  ".join(f"{order} {entry[order]:>6}" for order in ORDERS) +
              f"   best {best} {entry[best] - entry['index']:+d}")

    scratch.cleanup()
    totals = {}
    for order in ORDERS:
        totals[order] = sum(point[order] for point in points)
    print(f"\ntotals over {len(points)} archives: " +
          ", ".join(f"{order} {totals[order]:,}" for order in ORDERS))
    for order in ORDERS[1:]:
        change = 100 * (totals[order] - totals["index"]) / totals["index"]
        print(f"  {order}: {totals[order] - totals['index']:+,} B ({change:+.2f}%)")

    # Does the ordering win where the rows repeat? Count wins and losses by distinct patterns.
    wins = {"pattern": 0, "length": 0, "reverse": 0}
    for point in points:
        for order in wins:
            wins[order] += point[order] < point["index"]
    print("\narchives smaller than index order: " +
          ", ".join(f"{order} {count}/{len(points)}" for order, count in wins.items()))

    # A matrix with gaps: reverse order then needs a delta of more than one, which is where the
    # shipped decoder's row-delta arithmetic shows.
    demo = torch.zeros(12, 6, dtype=torch.float32)
    for index, column in ((0, 1), (4, 2), (9, 5)):
        demo[index, column] = 1.0
    demo_stream = encode(demo, "reverse")
    demonstration = {"shape": list(demo.shape), "occupied": 3, "deltas": [9, -5, -4],
                     "raw": len(demo_stream),
                     "deflated": len(zlib.compress(demo_stream, netlist_edges.LEVEL))}
    for label, reader in (("before", decode_legacy), ("after", decode)):
        try:
            restored = reader(zlib.decompress(zlib.compress(demo_stream, netlist_edges.LEVEL)))
            marked = int((restored != 0).sum())
            same = bool(torch.equal(restored, demo))
            demonstration[label] = {"exact": same, "marked": marked,
                                    "rows_used": sorted({int(row) for row in restored.nonzero()[:, 0]})}
        except Exception as error:
            demonstration[label] = {"exact": False, "error": type(error).__name__}
    print(f"\ngapped 12×6 matrix in reverse order (deltas 9, −5, −4): before "
          f"{demonstration['before']}, after {demonstration['after']}")

    # The shipped decoder on the streams the encoder can write.
    statuses = {}
    for order in ORDERS:
        counts = {}
        for point in points:
            status = point[f"legacy_decoder_{order}"]
            counts[status] = counts.get(status, 0) + 1
        statuses[order] = counts
        print(f"the pre-§5.103 row rule on {order}-ordered streams: " +
              ", ".join(f"{count} {status}" for status, count in sorted(counts.items())))

    payload = {
        "task": "four row orders for the edge stream, and the row rule they exposed",
        "orders": list(ORDERS),
        "floor_bytes": floor,
        "shared_archives": shared,
        "totals": {order: totals[order] for order in ORDERS},
        "change_percent": {order: round(100 * (totals[order] - totals["index"]) / totals["index"], 2)
                           for order in ORDERS},
        "smaller_than_index": wins,
        "legacy_decoder": statuses,
        "gap_demonstration": demonstration,
        "archives": points,
        "note": "every stream decoded back and compared to its matrix under the signed row delta; "
                "sizes are zlib level 9 streams, and the archive is the measured header plus that "
                "stream, since the header does not change with the order",
    }
    (DATA / "order_rows.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "order_rows.js").write_text("window.BAT_ORDER_ROWS = " + json.dumps(payload) + ";\n",
                                        encoding="utf-8")
    print(f"\nwrote {DATA / 'order_rows.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
