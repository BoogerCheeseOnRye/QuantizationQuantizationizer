#!/usr/bin/env python3
"""Where the edge archive's bytes go, and a sweep that refutes §5.100's explanation.

§5.100 blamed the 2.5× spread in per-connection cost on column width. That is testable without
touching any other variable: pad a matrix to the right with zeros, which raises its width and leaves
every connection where it was, and measure. Both machines tried here move by 3 bytes at 128× the
width, so width is nearly free and the explanation was wrong.

What is left is the container and the deflater. This script splits each archive into its header and
its deflated stream, records how far the stream shrank, and tests the one price form the split
supports — a measured header plus a stream whose length is raw × a ratio that depends on how long the
stream is, because deflate's ratio does. Everything is measured: each archive is written, read back and
compared to its matrix.

Writes docs/data/price_deflate.json (with a .js twin).

Usage:
    python scripts/price_deflate.py
"""

from __future__ import annotations

import json
import math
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


def measure(matrix: torch.Tensor, folder: Path) -> dict:
    raw = netlist_edges.encode_matrix(matrix)
    stream = zlib.compress(raw, netlist_edges.LEVEL)
    size = netlist_edges.save({"gates": matrix}, folder / "gates.batedges")
    assert torch.equal(netlist_edges.load(folder / "gates.batedges")["gates"], matrix)
    connections = int((matrix != 0).sum())
    return {"connections": connections, "raw": len(raw), "stream": len(stream),
            "ratio": round(len(stream) / len(raw), 4), "bytes": size,
            "header": size - len(stream),
            "rows": int((matrix != 0).any(dim=1).sum())}


def line(points, x_of, y_of) -> tuple:
    mean_x = sum(x_of(point) for point in points) / len(points)
    mean_y = sum(y_of(point) for point in points) / len(points)
    spread = sum((x_of(point) - mean_x) ** 2 for point in points)
    slope = sum((x_of(point) - mean_x) * (y_of(point) - mean_y) for point in points) / spread
    return slope, mean_y - slope * mean_x


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        floor = netlist_edges.save({"gates": torch.zeros(1, 1)}, folder / "empty.batedges")
        fitted = [dict(name=name, **measure(net.matrix(), folder)) for name, _s, net in machines()]
        tested = [dict(name=name, **measure(net.matrix(), folder)) for name, net in held_out()]

        # The sweep: same matrix, same connections, 128 times the width.
        wide = {}
        for name, _section, net in machines():
            if name not in ("8-bit adder", "machine with memory"):
                continue
            matrix = net.matrix()
            steps = []
            for factor in (1, 2, 8, 32, 128):
                padded = torch.zeros(matrix.shape[0], matrix.shape[1] * factor,
                                     dtype=matrix.dtype)
                padded[:, :matrix.shape[1]] = matrix
                steps.append({"width": int(padded.shape[1]),
                              "connections": int((padded != 0).sum()),
                              **{key: value for key, value in
                                 measure(padded, folder).items()
                                 if key in ("bytes", "raw", "stream")}})
            wide[name] = steps
            first, last = steps[0], steps[-1]
            print(f"{name}: width {first['width']} → {last['width']} "
                  f"({last['width'] // first['width']}×) costs "
                  f"{last['bytes'] - first['bytes']} B: {first['bytes']} → {last['bytes']} B")

    headers = sorted(point["header"] for point in fitted)
    print(f"header over the nine machines: {headers[0]}–{headers[-1]} B (empty archive {floor} B)")
    print(f"{'name':<30}{'conn':>6}{'raw':>7}{'stream':>8}{'ratio':>7}{'header':>8}")
    for point in fitted + tested:
        print(f"{point['name']:<30}{point['connections']:>6}{point['raw']:>7}"
              f"{point['stream']:>8}{point['ratio']:>7.3f}{point['header']:>8}")

    # Price 1: the header plus a straight line in connections, §5.100's form, for comparison.
    points = fitted + tested
    slope, intercept = line(points, lambda p: p["connections"], lambda p: p["bytes"])
    line_errors = [100 * (point["bytes"] - (intercept + slope * point["connections"]))
                   / (intercept + slope * point["connections"]) for point in points]
    print(f"\nheader + slope on all eighteen: {round(intercept)} + {round(slope, 3)}c, "
          f"worst {round(max(abs(error) for error in line_errors), 2)}%")

    # Price 2: the measured header, and a stream whose ratio depends on its own length.
    # The raw length is known before compressing, so this needs no fixed point.
    ratio_slope, ratio_intercept = line(fitted, lambda p: math.log10(p["raw"]),
                                        lambda p: p["ratio"])
    print(f"ratio from the nine machines: {round(ratio_intercept, 3)} "
          f"{round(ratio_slope, 3)} × log10(raw)")
    errors = []
    for point in points:
        predicted = floor + point["raw"] * (ratio_intercept + ratio_slope * math.log10(
            point["raw"]))
        point["stream_predicted"] = round(predicted - floor, 1)
        error = 100 * (point["bytes"] - predicted) / predicted
        point["form_percent"] = round(error, 2)
        errors.append(error)
    held = [point["form_percent"] for point in tested]
    for point in points:
        print(f"  {point['name']:<30}{point['bytes']:>7} B  predicted "
              f"{round(point['bytes'] / (1 + point['form_percent'] / 100)):>7}  "
              f"{point['form_percent']:>7}%")
    print(f"header + raw × ratio(raw): mean {round(sum(errors) / len(errors), 2)}%, "
          f"worst {round(max(abs(error) for error in errors), 2)}% over eighteen; "
          f"held out {round(sum(held) / len(held), 2)}%, worst "
          f"{round(max(abs(error) for error in held), 2)}%")

    payload = {
        "task": "where the edge archive's bytes go: a width sweep and a decomposition",
        "sweep": wide,
        "floor_bytes": floor,
        "header_range": [headers[0], headers[-1]],
        "ratio_form": {"intercept": round(ratio_intercept, 4), "slope": round(ratio_slope, 4)},
        "line_over_both": {"intercept": round(intercept, 1), "slope": round(slope, 4),
                           "worst_percent": round(max(abs(error) for error in line_errors), 2)},
        "ratio_form_errors": {"mean_percent": round(sum(errors) / len(errors), 2),
                              "worst_percent": round(max(abs(error) for error in errors), 2),
                              "held_out_mean_percent": round(sum(held) / len(held), 2),
                              "held_out_worst_percent": round(max(abs(error) for error in held), 2)},
        "machines": fitted,
        "circuits": tested,
        "note": "every archive written through netlist_edges.py, read back and compared to its "
                "matrix; ratio is the deflated stream over the raw stream",
    }
    (DATA / "price_deflate.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_deflate.js").write_text(
        "window.BAT_PRICE_DEFLATE = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"\nwrote {DATA / 'price_deflate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
