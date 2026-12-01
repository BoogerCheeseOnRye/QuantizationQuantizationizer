#!/usr/bin/env python3
"""What the stream actually wants: matches, then context.

§5.96 ended with a coder that looked one byte back and lost to deflate, and the loss was widest on
the circuit that repeats itself most — the evidence that the stream wants matches. Deflate has
matches and no context model; the order-1 coder has context and no matches. This composes them:
greedy LZ77 over a 32 KiB window with a bounded hash chain, then three streams — the literal bytes,
a one-bit-per-token map saying which tokens are matches, and the match lengths and distances as
varints — each handed to §5.96's adaptive order-1 range coder.

The decoder walks the token map, takes literals from the first stream and back-references from the
third, and every stream is compared to its input, so a lossy "compressor" cannot post a size here.

Writes docs/data/netlist_hybrid.json (with a .js twin).

Usage:
    python scripts/netlist_hybrid.py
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
from netlist_coded import decode_bytes, encode_bytes  # noqa: E402

DATA = ROOT / "docs" / "data"
WINDOW = 1 << 15
MIN_MATCH = 4
MAX_MATCH = 258
CHAIN = 32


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


def lz77(data: bytes) -> tuple:
    """Greedy longest match over the last WINDOW bytes, chains capped at CHAIN."""
    chains: dict = {}
    literals = bytearray()
    flags: list = []
    matches = bytearray()
    position = 0
    while position < len(data):
        best_length, best_distance = 0, 0
        if position + MIN_MATCH <= len(data):
            key = data[position:position + MIN_MATCH]
            candidates = chains.get(key, ())
            for start in reversed(candidates[-CHAIN:]):
                if position - start > WINDOW:
                    continue
                length = MIN_MATCH
                while (length < MAX_MATCH and position + length < len(data)
                       and data[start + length] == data[position + length]):
                    length += 1
                if length > best_length:
                    best_length, best_distance = length, position - start
            for offset in range(best_length if best_length else 1):
                if position + offset + MIN_MATCH <= len(data):
                    key = data[position + offset:position + offset + MIN_MATCH]
                    bucket = chains.setdefault(key, [])
                    bucket.append(position + offset)
                    if len(bucket) > 4 * CHAIN:
                        del bucket[:CHAIN]
        if best_length:
            flags.append(1)
            matches += varint(best_length - MIN_MATCH)
            matches += varint(best_distance - 1)
            position += best_length
        else:
            flags.append(0)
            literals.append(data[position])
            position += 1
    packed = bytearray((len(flags) + 7) // 8)
    for index, flag in enumerate(flags):
        if flag:
            packed[index // 8] |= 1 << (index % 8)
    return bytes(literals), bytes(packed), bytes(matches), len(flags)


def unlz77(literals: bytes, packed: bytes, matches: bytes, tokens: int) -> bytes:
    """Rebuild the stream from the three token streams."""
    out = bytearray()
    literal_at = 0
    match_at = 0
    for index in range(tokens):
        if (packed[index // 8] >> (index % 8)) & 1:
            length, match_at = read_varint(matches, match_at)
            distance, match_at = read_varint(matches, match_at)
            length += MIN_MATCH
            distance += 1
            for _ in range(length):
                out.append(out[len(out) - distance])
        else:
            out.append(literals[literal_at])
            literal_at += 1
    return bytes(out)


def round_trip(data: bytes) -> dict:
    """Encode, then decode with the token counts the encoder kept, and compare."""
    literals, packed, matches, tokens = lz77(data)
    literal_stream = encode_bytes(literals)
    packed_stream = encode_bytes(packed)
    match_stream = encode_bytes(matches)
    assert decode_bytes(literal_stream, len(literals)) == literals
    assert decode_bytes(packed_stream, len(packed)) == packed
    assert decode_bytes(match_stream, len(matches)) == matches
    rebuilt = unlz77(literals, packed, matches, tokens)
    assert rebuilt == data, "hybrid round trip failed"
    return {"bytes": len(literal_stream) + len(packed_stream) + len(match_stream),
            "literals": len(literal_stream), "flags": len(packed_stream),
            "matches": len(match_stream), "tokens": tokens, "literals_raw": len(literals),
            "matches_raw": sum(1 for index in range(tokens)
                               if (packed[index // 8] >> (index % 8)) & 1)}


def main() -> int:
    print(f"{'circuit':<22}{'conn':>7}{'raw':>8}{'hybrid':>8}{'deflate':>9}{'coded':>8}"
          f"{'archive':>9}{'match %':>9}")
    rows: list = []
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, net in circuits():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            stream = edge_list(matrix)
            result = round_trip(stream)
            coded = json.loads((DATA / "netlist_coded.json").read_text(encoding="utf-8"))
            coded_row = [row for row in coded["circuits"] if row["name"] == name][0]
            rows.append({
                "name": name,
                "connections": connections,
                "raw_bytes": len(stream),
                "hybrid_bytes": result["bytes"],
                "literal_bytes": result["literals"],
                "flag_bytes": result["flags"],
                "match_bytes": result["matches"],
                "deflated_bytes": len(zlib.compress(stream, 9)),
                "coded_bytes": coded_row["coded_bytes"],
                "archive": size,
                "tokens": result["tokens"],
                "match_fraction": round(1 - result["literals_raw"] / result["tokens"], 4),
                "round_trip": True,
                "hybrid_bytes_per_connection": round(result["bytes"] / connections, 3),
                "archive_over_hybrid": round(size / result["bytes"], 3),
            })
            row = rows[-1]
            print(f"{name:<22}{connections:>7}{len(stream):>8,}{result['bytes']:>8,}"
                  f"{row['deflated_bytes']:>9,}{row['coded_bytes']:>8,}{size:>9,}"
                  f"{100 * row['match_fraction']:>8.1f}%")
    elapsed = time.time() - started

    totals = {key: sum(row[key] for row in rows)
              for key in ("raw_bytes", "hybrid_bytes", "deflated_bytes", "coded_bytes",
                          "archive", "connections", "tokens", "literal_bytes")}
    beats = sum(1 for row in rows if row["hybrid_bytes"] < row["deflated_bytes"])
    print(f"\nhybrid {totals['hybrid_bytes']:,} B: "
          f"{round(100 * (1 - totals['hybrid_bytes'] / totals['deflated_bytes']), 1)}% below "
          f"deflate, {round(100 * (1 - totals['hybrid_bytes'] / totals['coded_bytes']), 1)}% below "
          f"the pure order-1 coder, on {beats} of 9 circuits")
    print(f"archive is {round(totals['archive'] / totals['hybrid_bytes'], 2)}× the hybrid "
          f"({round(totals['archive'] / totals['connections'], 3)} against "
          f"{round(totals['hybrid_bytes'] / totals['connections'], 3)} B per connection)")
    print(f"{round(elapsed, 1)} s for all nine, both directions")

    payload = {
        "task": "LZ77 matches plus §5.96's order-1 coder on the edge-list stream",
        "note": "greedy LZ77, 32 KiB window, chain capped at 32, minimum match 4; literals, token "
                "flags and match codes coded as three separate order-1 streams; every stream and "
                "every reconstruction compared to its input",
        "totals": totals,
        "beats_deflate": beats,
        "below_deflate_percent": round(
            100 * (1 - totals["hybrid_bytes"] / totals["deflated_bytes"]), 1),
        "below_coded_percent": round(
            100 * (1 - totals["hybrid_bytes"] / totals["coded_bytes"]), 1),
        "archive_over_hybrid": round(totals["archive"] / totals["hybrid_bytes"], 3),
        "seconds": round(elapsed, 2),
        "circuits": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_hybrid.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")
    (DATA / "netlist_hybrid.js").write_text(
        "window.BAT_NETLIST_HYBRID = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_hybrid.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
