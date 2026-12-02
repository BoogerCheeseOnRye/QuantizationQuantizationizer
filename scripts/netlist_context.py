#!/usr/bin/env python3
"""How much is left on the table: the edge list's own entropy, order 0 and order 1.

§5.94 put a deflated edge list beside the archive and the edge list won by 1.9×. A deflated edge
list is not the strongest sparse format, so the fair question is how far from its floor it is. That
needs no coder: the order-0 entropy of the stream's bytes and the order-1 entropy — bytes conditioned
on the byte before them — are exact lower bounds for any static or adaptive model of those orders,
computable straight from counts.

The bounds are optimistic in one direction and honest in another. They assume an ideal coder and
charge nothing for a model, so a real coder cannot beat them; and because the stream is short, an
adaptive order-1 coder would fall short of the order-1 figure by more than it falls short of nothing.
What the numbers settle is whether the archive's 2.466 B per connection is within reach of the sparse
format's floor or a factor away from it.

Writes docs/data/netlist_context.json (with a .js twin).

Usage:
    python scripts/netlist_context.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_netlist import encode  # noqa: E402
from netlist_baseline import circuits, edge_list  # noqa: E402

DATA = ROOT / "docs" / "data"


def entropy(counts: Counter) -> float:
    total = sum(counts.values())
    return -sum(count / total * math.log2(count / total) for count in counts.values())


def order_one(data: bytes) -> float:
    """Bits per byte given the previous byte: a sum of per-context entropies, weighted."""
    contexts: dict = {0: Counter()}
    for index, symbol in enumerate(data):
        previous = data[index - 1] if index else 0
        contexts.setdefault(previous, Counter())[symbol] += 1
    total = sum(sum(counts.values()) for counts in contexts.values())
    return sum(sum(counts.values()) * entropy(counts) for counts in contexts.values()) / total


def main() -> int:
    print(f"{'circuit':<22}{'conn':>7}{'raw':>8}{'H0':>7}{'H1':>7}{'H1 B':>9}"
          f"{'deflate':>9}{'archive':>9}{'gap':>7}")
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, net in circuits():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            stream = edge_list(matrix)
            zero = entropy(Counter(stream))
            one = order_one(stream)
            floor = len(stream) * one / 8
            rows.append({
                "name": name,
                "connections": connections,
                "raw_bytes": len(stream),
                "order_zero_bits_per_byte": round(zero, 3),
                "order_one_bits_per_byte": round(one, 3),
                "order_one_bytes": round(floor, 1),
                "deflated_bytes": len(zlib.compress(stream, 9)),
                "archive": size,
                "archive_over_order_one": round(size / floor, 3),
                "deflate_over_order_one": round(len(zlib.compress(stream, 9)) / floor, 3),
            })
            row = rows[-1]
            print(f"{name:<22}{connections:>7}{len(stream):>8,}{row['order_zero_bits_per_byte']:>7}"
                  f"{row['order_one_bits_per_byte']:>7}{floor:>9,.0f}{row['deflated_bytes']:>9,}"
                  f"{size:>9,}{row['archive_over_order_one']:>7}")

    totals = {}
    for key in ("raw_bytes", "order_one_bytes", "deflated_bytes", "archive", "connections"):
        totals[key] = sum(row[key] for row in rows)
    over = round(totals["deflated_bytes"] / totals["order_one_bytes"], 3)
    gap = round(totals["archive"] / totals["order_one_bytes"], 3)
    print(f"\norder-1 floor for the nine streams: {totals['order_one_bytes']:,.0f} B")
    print(f"deflate is {over}× its floor; the archive is {gap}× "
          f"({round(totals['archive'] / totals['connections'], 3)} against "
          f"{round(totals['order_one_bytes'] / totals['connections'], 3)} B per connection)")

    payload = {
        "task": "how far the sparse stream is from its order-1 entropy, and where the archive sits",
        "note": "entropy bounds are exact for the stream's own histogram and charge no model; an "
                "ideal coder is assumed, so no real coder beats them",
        "totals": totals,
        "deflate_over_order_one": over,
        "archive_over_order_one": gap,
        "circuits": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_context.json").write_text(json.dumps(payload, indent=2) + "\n",
                                               encoding="utf-8")
    (DATA / "netlist_context.js").write_text(
        "window.BAT_NETLIST_CONTEXT = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_context.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
