#!/usr/bin/env python3
"""The price of the format that shipped, fitted on machines and held out on circuits.

§5.92's price needed three terms and was still 11.5% out in sample, because the codec charges per
connection, per entry and per row. The edge format charges for what is set: a header, then one varint
run per connection. So its price should need fewer terms — and the test that matters is whether a line
through the nine machines predicts a set of circuits it has never seen, from a different builder, with
different shapes.

Both families are archived through ``netlist_edges.py`` here, so the header is charged the same way on
each. Nothing is assumed: every archive is written, read back and compared to its matrix.

Writes docs/data/price_edges.json (with a .js twin).

Usage:
    python scripts/price_edges.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gate_netlist  # noqa: E402
import netlist_edges  # noqa: E402
from price_check import as_net, build_shifter  # noqa: E402
from price_check import build_increment as increment_16  # noqa: E402
from price_centre import build_decoder, build_increment as increment_12  # noqa: E402
from price_machines import circuits as machines  # noqa: E402

DATA = ROOT / "docs" / "data"


def held_out() -> list:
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


def archive(net, folder: Path) -> dict:
    matrix = net.matrix()
    path = folder / "gates.batedges"
    size = netlist_edges.save({"gates": matrix}, path)
    assert torch.equal(netlist_edges.load(path)["gates"], matrix)
    return {"rows": len(net.rows), "entries": int(matrix.numel()),
            "connections": int((matrix != 0).sum()), "bytes": size}


def line(points: list) -> tuple:
    total = len(points)
    mean_x = sum(point["connections"] for point in points) / total
    mean_y = sum(point["bytes"] for point in points) / total
    spread = sum((point["connections"] - mean_x) ** 2 for point in points)
    slope = sum((point["connections"] - mean_x) * (point["bytes"] - mean_y) for point in points)
    return slope / spread, mean_y - slope / spread * mean_x


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        # The header is measurable: an archive of a tensor with nothing in it.
        floor = netlist_edges.save({"gates": torch.zeros(1, 1)}, folder / "empty.batedges")
        fitted = [dict(name=name, section=section, **archive(net, folder))
                  for name, section, net in machines()]
        tested = [dict(name=name, **archive(net, folder)) for name, net in held_out()]

    slope, intercept = line(fitted)
    print(f"price from the nine machines: {round(intercept)} + {round(slope, 3)} × connections")
    residuals = []
    for point in fitted:
        predicted = intercept + slope * point["connections"]
        point["predicted"] = round(predicted, 1)
        point["error_percent"] = round(100 * (point["bytes"] - predicted) / predicted, 2)
        residuals.append(point["bytes"] - predicted)
    mean = sum(point["bytes"] for point in fitted) / len(fitted)
    variance = sum((point["bytes"] - mean) ** 2 for point in fitted)
    r2 = 1 - sum(residual ** 2 for residual in residuals) / variance
    print(f"in sample: worst {round(max(abs(point['error_percent']) for point in fitted), 2)}%, "
          f"R² {round(r2, 4)}")

    errors = []
    for point in tested:
        predicted = intercept + slope * point["connections"]
        point["predicted"] = round(predicted, 1)
        point["error_percent"] = round(100 * (point["bytes"] - predicted) / predicted, 2)
        errors.append(point["error_percent"])
        print(f"  held out {point['name']:<22}{point['connections']:>6} conn "
              f"{point['bytes']:>7,} B  predicted {point['predicted']:>8,.0f}  "
              f"{point['error_percent']:>7}%")
    print(f"held out: mean {round(sum(errors) / len(errors), 2)}%, "
          f"worst {round(max(abs(error) for error in errors), 2)}%")

    # And the slope anchored on that measured header, fitted over both families at once.
    both = fitted + tested
    anchored = sum(point["bytes"] - floor for point in both) / sum(
        point["connections"] for point in both)
    anchored_errors = [
        round(100 * (point["bytes"] - (floor + anchored * point["connections"]))
              / (floor + anchored * point["connections"]), 2) for point in both]
    for point, error in zip(both, anchored_errors):
        point["anchored_percent"] = error
    print(f"anchored on the measured {floor} B header: {floor} + {round(anchored, 3)} × connections, "
          f"worst {round(max(abs(error) for error in anchored_errors), 2)}% over {len(both)} circuits")

    # Leave one machine out, refit, predict it: the same test inside the fitted family.
    held = []
    for index, point in enumerate(fitted):
        others = [other for position, other in enumerate(fitted) if position != index]
        other_slope, other_intercept = line(others)
        predicted = other_intercept + other_slope * point["connections"]
        held.append(round(100 * (point["bytes"] - predicted) / predicted, 2))
        point["leave_one_out_percent"] = held[-1]
    print(f"leave one machine out: worst {round(max(abs(error) for error in held), 2)}%")

    payload = {
        "task": "the edge format's price, fitted on machines and held out on circuits",
        "form": f"{round(intercept)} + {round(slope, 3)} × connections",
        "intercept": round(intercept, 1),
        "slope": round(slope, 4),
        "r2": round(r2, 4),
        "in_sample_worst_percent": round(max(abs(point["error_percent"]) for point in fitted), 2),
        "leave_one_out_worst_percent": round(max(abs(error) for error in held), 2),
        "held_out_mean_percent": round(sum(errors) / len(errors), 2),
        "held_out_worst_percent": round(max(abs(error) for error in errors), 2),
        "header_bytes": floor,
        "anchored": {"fixed": floor, "per_connection": round(anchored, 4),
                     "worst_percent": round(max(abs(error) for error in anchored_errors), 2),
                     "circuits": len(both)},
        "machines": fitted,
        "circuits": tested,
        "note": "every archive written through netlist_edges.py, read back and compared to its "
                "matrix; the two families come from different builders and shapes",
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_edges.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_edges.js").write_text(
        "window.BAT_PRICE_EDGES = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_edges.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
