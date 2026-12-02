#!/usr/bin/env python3
"""§5.95's bound, collected: an order-1 arithmetic coder that round-trips.

§5.95 measured the edge-list stream's order-1 entropy — 2,022 B for nine circuits — and reported no
coded size, because the range coder written for it desynchronised. This is the same experiment done
with the textbook interval-subdivision coder (32-bit low/high, bit output with underflow counting),
which has no carry to mishandle. Every stream is decoded back and compared byte for byte, so a coder
that loses information cannot post a size here.

The model is adaptive: one frequency table per previous byte, all starting at one, rescaled when a
table passes 32,768. Nothing is transmitted but the symbols, so the sizes are directly comparable
with §5.94's deflated edge list and with §5.95's floor.

Writes docs/data/netlist_coded.json (with a .js twin).

Usage:
    python scripts/netlist_coded.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_netlist import encode  # noqa: E402
from netlist_baseline import circuits, edge_list  # noqa: E402

DATA = ROOT / "docs" / "data"
BITS = 32
TOP = 1 << BITS
FIRST = TOP // 4
HALF = 2 * FIRST
THIRD = 3 * FIRST
SYMBOLS = 256
CEILING = 1 << 15


class Model:
    """Adaptive order-1 byte frequencies; `context` is the previous symbol."""

    def __init__(self) -> None:
        self.tables = [[1] * SYMBOLS for _ in range(SYMBOLS)]
        self.totals = [SYMBOLS] * SYMBOLS

    def bounds(self, context: int, symbol: int) -> tuple:
        table = self.tables[context]
        cumulative = sum(table[:symbol])
        return cumulative, cumulative + table[symbol], self.totals[context]

    def locate(self, context: int, value: int) -> tuple:
        table = self.tables[context]
        cumulative = 0
        for symbol, count in enumerate(table):
            if cumulative + count > value:
                return symbol, cumulative, cumulative + count
            cumulative += count
        raise ValueError("value past the end of the table")

    def update(self, context: int, symbol: int) -> None:
        self.tables[context][symbol] += 1
        self.totals[context] += 1
        if self.totals[context] > CEILING:
            self.tables[context] = [(count + 1) >> 1 for count in self.tables[context]]
            self.totals[context] = sum(self.tables[context])


class Writer:
    def __init__(self) -> None:
        self.bits: list = []

    def bit(self, value: int) -> None:
        self.bits.append(value)

    def byte_string(self) -> bytes:
        out = bytearray()
        for start in range(0, len(self.bits), 8):
            chunk = self.bits[start:start + 8]
            value = 0
            for offset, bit in enumerate(chunk):
                value |= bit << (7 - offset)
            out.append(value)
        return bytes(out)


def encode_bytes(data: bytes) -> bytes:
    model = Model()
    writer = Writer()
    low, high, pending = 0, TOP - 1, 0
    context = 0

    def emit(bit: int) -> None:
        nonlocal pending
        writer.bit(bit)
        while pending:
            writer.bit(1 - bit)
            pending -= 1

    for symbol in data:
        cumulative, upper, total = model.bounds(context, symbol)
        span = high - low + 1
        high = low + (span * upper) // total - 1
        low = low + (span * cumulative) // total
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= FIRST and high < THIRD:
                pending += 1
                low -= FIRST
                high -= FIRST
            else:
                break
            low <<= 1
            high = (high << 1) | 1
        model.update(context, symbol)
        context = symbol
    pending += 1
    emit(0 if low < FIRST else 1)
    while len(writer.bits) % 8:
        writer.bit(0)
    return writer.byte_string()


def decode_bytes(stream: bytes, count: int) -> bytes:
    model = Model()
    bits = []
    for byte in stream:
        for shift in range(7, -1, -1):
            bits.append((byte >> shift) & 1)
    position = 0

    def next_bit() -> int:
        nonlocal position
        bit = bits[position] if position < len(bits) else 0
        position += 1
        return bit

    low, high = 0, TOP - 1
    value = 0
    for _ in range(BITS):
        value = (value << 1) | next_bit()
    out = bytearray()
    context = 0
    for _ in range(count):
        span = high - low + 1
        scaled = ((value - low + 1) * model.totals[context] - 1) // span
        symbol, cumulative, upper = model.locate(context, scaled)
        high = low + (span * upper) // model.totals[context] - 1
        low = low + (span * cumulative) // model.totals[context]
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                value -= HALF
                low -= HALF
                high -= HALF
            elif low >= FIRST and high < THIRD:
                value -= FIRST
                low -= FIRST
                high -= FIRST
            else:
                break
            low <<= 1
            high = (high << 1) | 1
            value = (value << 1) | next_bit()
        model.update(context, symbol)
        out.append(symbol)
        context = symbol
    return bytes(out)


def main() -> int:
    print(f"{'circuit':<22}{'conn':>7}{'raw':>8}{'coded':>8}{'deflate':>9}{'floor':>8}"
          f"{'archive':>9}{'B/conn':>9}")
    rows: list = []
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, net in circuits():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            stream = edge_list(matrix)
            coded = encode_bytes(stream)
            assert decode_bytes(coded, len(stream)) == stream, f"{name}: round trip failed"
            rows.append({
                "name": name,
                "connections": connections,
                "raw_bytes": len(stream),
                "coded_bytes": len(coded),
                "deflated_bytes": len(zlib.compress(stream, 9)),
                "archive": size,
                "round_trip": True,
                "coded_bytes_per_connection": round(len(coded) / connections, 3),
                "coded_over_deflate": round(len(coded) / len(zlib.compress(stream, 9)), 3),
                "coded_over_archive": round(len(coded) / size, 3),
            })
            row = rows[-1]
            print(f"{name:<22}{connections:>7}{len(stream):>8,}{len(coded):>8,}"
                  f"{row['deflated_bytes']:>9,}{'-':>8}{size:>9,}"
                  f"{row['coded_bytes_per_connection']:>9}")
    elapsed = time.time() - started

    totals = {key: sum(row[key] for row in rows)
              for key in ("raw_bytes", "coded_bytes", "deflated_bytes", "archive", "connections")}
    floor = json.loads((DATA / "netlist_context.json").read_text(encoding="utf-8"))
    floor_bytes = floor["totals"]["order_one_bytes"]
    above = 100 * (totals["coded_bytes"] / totals["deflated_bytes"] - 1)
    print(f"\ncoded {totals['coded_bytes']:,} B against the {round(floor_bytes):,} B floor: "
          f"{round(totals['coded_bytes'] / floor_bytes, 3)}× the bound, "
          f"{round(above, 1)}% above deflate")
    print(f"archive is {round(totals['archive'] / totals['coded_bytes'], 2)}× the coded stream "
          f"({round(totals['archive'] / totals['connections'], 3)} against "
          f"{round(totals['coded_bytes'] / totals['connections'], 3)} B per connection)")
    print(f"{round(elapsed, 1)} s for both directions of every stream")

    payload = {
        "task": "the order-1 arithmetic coder §5.95 could not get to round-trip",
        "note": "adaptive order-1 byte model, 32-bit interval coder, no table transmitted; every "
                "stream decoded and compared to its original bytes",
        "totals": totals,
        "floor_bytes": floor_bytes,
        "coded_over_floor": round(totals["coded_bytes"] / floor_bytes, 3),
        "coded_above_deflate_percent": round(
            100 * (totals["coded_bytes"] / totals["deflated_bytes"] - 1), 1),
        "archive_over_coded": round(totals["archive"] / totals["coded_bytes"], 3),
        "seconds": round(elapsed, 2),
        "circuits": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_coded.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "netlist_coded.js").write_text(
        "window.BAT_NETLIST_CODED = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_coded.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
