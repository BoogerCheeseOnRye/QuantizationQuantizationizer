#!/usr/bin/env python3
"""The edge archive's header, measured field by field.

§5.101 found the header constant at 101–108 B across eighteen circuits and left it there; §5.103
measured every other lever in the format at under a percent. This script asks what those bytes are.
It rewrites the same archive with the header's fields removed one at a time and with a minimal binary
header in its place, measuring the blob each time, so the cost of each field is a measurement and not
an estimate of JSON syntax.

Nothing is written in the new formats and no archive on disk changes: the question is what the format
is spending, and answering it moves every size §5.99–§5.103 report.

Writes docs/data/header_cost.json (with a .js twin).

Usage:
    python scripts/header_cost.py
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
MAGIC_V2 = b"BATEDG2"


def blob(header: dict | None, stream: bytes, magic: bytes = netlist_edges.MAGIC) -> bytes:
    """One tensor's archive with a chosen header, laid out the way save() lays it out."""
    out = bytearray(magic)
    if header is not None:
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        out += netlist_edges.varint(len(header_bytes))
        out += header_bytes
    out += netlist_edges.varint(len(stream))
    out += stream
    return bytes(out)


def variants(matrix: torch.Tensor, stream: bytes) -> dict:
    rows, columns = int(matrix.shape[0]), int(matrix.shape[1])
    nonzero = int((matrix != 0).sum())
    shipped = {"format": "bat-edges", "version": 1,
               "tensors": [{"name": "gates", "shape": [rows, columns], "nonzero": nonzero}]}
    return {
        "shipped": blob(shipped, stream),
        "no_name": blob({key: value for key, value in shipped.items() if key != "tensors"}
                        | {"tensors": [{"shape": [rows, columns], "nonzero": nonzero}]}, stream),
        "shape_and_count": blob({"s": [[rows, columns]], "n": nonzero}, stream),
        "compact": blob(None, stream, MAGIC_V2),
        "bare": blob(None, stream, MAGIC_V2)[:len(MAGIC_V2)] + stream,
    }


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        archives = ([("machine", name, net.matrix()) for name, _s, net in machines()]
                    + [("circuit", name, net.matrix()) for name, net in held_out()])
        seen = set()
        archives = [(family, name, matrix) for family, name, matrix in archives
                    if not (name in seen or seen.add(name))]
        points = []
        for family, name, matrix in archives:
            stream = zlib.compress(netlist_edges.encode_matrix(matrix), netlist_edges.LEVEL)
            size = netlist_edges.save({"gates": matrix}, folder / "gates.batedges")
            assert torch.equal(netlist_edges.load(folder / "gates.batedges")["gates"], matrix)
            built = {key: len(value) for key, value in variants(matrix, stream).items()}
            assert built["shipped"] == size, (name, built["shipped"], size)
            points.append({"name": name, "family": family, "bytes": size, "header": size - len(stream),
                           "stream": len(stream), "nonzero": int((matrix != 0).sum()),
                           **{key: value for key, value in built.items()}})

    totals = {key: sum(point[key] for point in points) for key in points[0]
              if key in ("shipped", "no_name", "shape_and_count", "compact", "bare")}
    print(f"{'archive':<30}{'stream':>7}{'shipped':>9}{'no name':>9}{'shape':>8}{'compact':>9}{'bare':>7}")
    for point in points:
        print(f"{point['name']:<30}{point['stream']:>7}{point['shipped']:>9}{point['no_name']:>9}"
              f"{point['shape_and_count']:>8}{point['compact']:>9}{point['bare']:>7}")
    print("\ntotals: " + ", ".join(f"{key} {value:,}" for key, value in totals.items()))
    for key in ("no_name", "shape_and_count", "compact", "bare"):
        change = 100 * (totals[key] - totals["shipped"]) / totals["shipped"]
        print(f"  {key}: {totals[key] - totals['shipped']:+,} B ({change:+.2f}%)")

    # Field costs, measured by removing the field rather than by counting characters.
    name_cost = [point["shipped"] - point["no_name"] for point in points]
    meta_cost = [point["no_name"] - point["shape_and_count"] for point in points]
    punctuation = [point["shape_and_count"] - point["compact"] for point in points]
    stream_length = [point["compact"] - point["bare"] for point in points]
    for label, values in (("tensor name", name_cost), ("format and version", meta_cost),
                          ("shape, count, JSON punctuation", punctuation),
                          ("stream length varint", stream_length)):
        print(f"{label}: {min(values)}–{max(values)} B each, {sum(values)} B over sixteen")

    payload = {
        "task": "what the edge archive's header spends, measured by removing fields",
        "magic_bytes": len(netlist_edges.MAGIC),
        "totals": totals,
        "change_percent": {key: round(100 * (totals[key] - totals["shipped"]) / totals["shipped"], 2)
                           for key in ("no_name", "shape_and_count", "compact", "bare")},
        "field_costs": {"tensor_name": [min(name_cost), max(name_cost), sum(name_cost)],
                        "format_and_version": [min(meta_cost), max(meta_cost), sum(meta_cost)],
                        "shape_count_and_punctuation": [min(punctuation), max(punctuation),
                                                        sum(punctuation)],
                        "stream_length": [min(stream_length), max(stream_length),
                                          sum(stream_length)]},
        "archives": points,
        "note": "each variant is the same deflated stream under a different header, written out and "
                "measured; every shipped archive still round-trips through load(); C is a seven-byte "
                "magic, one varint stream length and the stream, and B is that with the length removed",
    }
    (DATA / "header_cost.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "header_cost.js").write_text("window.BAT_HEADER_COST = " + json.dumps(payload) + ";\n",
                                         encoding="utf-8")
    print(f"\nwrote {DATA / 'header_cost.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
