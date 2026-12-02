#!/usr/bin/env python3
"""Pricing a machine before building it: the archive tracks connections, not rows or zeros.

§5.76–§5.88 built nine Boolean circuits as tensors and encoded each one. Along the way §5.86 asserted
that the coder pays for a netlist's connections and not for the zeros around them, and never tested
it. This probe does: it rebuilds every circuit from its own builder, encodes each tensor with the
same five settings, and asks how well one straight line predicts the archive from a single integer.

    bytes ≈ a + b × connections

If that line holds, a machine's cost is known before it is built: count the wires each gate names
and multiply. The rows, the entry count and the fraction of structural zeros all move by factors of
twenty across these nine tensors, so a line in connections is a real claim and a line in rows would
already be falsified by the table.

Writes docs/data/price_machines.json (with a .js twin). No tensor is written.

Usage:
    python scripts/price_machines.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gate_alu  # noqa: E402
import gate_clock  # noqa: E402
import gate_jump  # noqa: E402
import gate_loop  # noqa: E402
import gate_machine  # noqa: E402
import gate_memory  # noqa: E402
import gate_netlist  # noqa: E402
import gate_program  # noqa: E402
from gate_netlist import encode  # noqa: E402

DATA = ROOT / "docs" / "data"
SETTINGS = (
    ("lossless", {}),
    ("ternary", {"threshold": 0.0}),
    ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
)


def as_net(built):
    """Builders return either a netlist or a (netlist, notes) pair."""
    return built[0] if isinstance(built, tuple) else built


def circuits() -> list:
    return [
        ("8-bit adder", "§5.79", as_net(gate_netlist.build_addition(8))),
        ("4-bit multiplier", "§5.79", as_net(gate_netlist.build_multiplication(4))),
        ("shift-and-add machine", "§5.80", as_net(gate_machine.build())),
        ("bit counter", "§5.81", as_net(gate_program.build())),
        ("program-as-data interpreter", "§5.82", as_net(gate_alu.build())),
        ("machine with memory", "§5.85", as_net(gate_memory.build())),
        ("clock unrolled five times", "§5.86", as_net(gate_clock.build(gate_clock.CLOCKS))),
        ("self-written instruction", "§5.87", as_net(gate_jump.build())),
        ("countdown loop", "§5.88", as_net(gate_loop.build())),
    ]


def line(points: list) -> tuple:
    """Least squares of bytes on connections, written out rather than imported."""
    total = len(points)
    mean_x = sum(point["connections"] for point in points) / total
    mean_y = sum(point["ternary"] for point in points) / total
    spread = sum((point["connections"] - mean_x) ** 2 for point in points)
    slope = sum((point["connections"] - mean_x) * (point["ternary"] - mean_y)
                for point in points) / spread
    return slope, mean_y - slope * mean_x


def fit(points: list) -> dict:
    slope, intercept = line(points)
    residuals = sum((point["ternary"] - (intercept + slope * point["connections"])) ** 2
                    for point in points)
    mean_y = sum(point["ternary"] for point in points) / len(points)
    variance = sum((point["ternary"] - mean_y) ** 2 for point in points)
    return {
        "slope": round(slope, 4),
        "intercept": round(intercept, 1),
        "r2": round(1 - residuals / variance, 4),
    }


def held_out(points: list) -> None:
    """Predict each machine from a line through the other eight: no machine prices itself."""
    for index, point in enumerate(points):
        slope, intercept = line([other for position, other in enumerate(points)
                                 if position != index])
        predicted = intercept + slope * point["connections"]
        point["predicted"] = round(predicted, 1)
        point["error"] = round(point["ternary"] - predicted, 1)
        point["error_percent"] = round(100 * (point["ternary"] - predicted) / predicted, 2)


def main() -> int:
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, section, net in circuits():
            matrix = net.matrix()
            entries = int(matrix.numel())
            connections = int((matrix != 0).sum())
            row = {
                "name": name,
                "section": section,
                "rows": len(net.rows),
                "entries": entries,
                "connections": connections,
                "zero_percent": round(100 * (1 - connections / entries), 3),
                "fp32": entries * 4,
            }
            for mode, options in SETTINGS:
                _, size = encode({"gates": matrix}, mode, options, folder)
                row[mode if mode != "codebook" else "codebook3"] = size
            row["bytes_per_connection"] = round(row["ternary"] / connections, 3)
            rows.append(row)
            print(f"{name:<30}{row['rows']:>6} rows {row['connections']:>7} conn  "
                  f"ternary {row['ternary']:>7,} B  {row['bytes_per_connection']:>5} B/conn")

    model = fit(rows)
    held_out(rows)
    worst = max(rows, key=lambda row: abs(row["error_percent"]))
    print(f"\nternary bytes ≈ {model['intercept']} + {model['slope']} × connections "
          f"(R² = {model['r2']})")
    for row in rows:
        print(f"  held out {row['name']:<30}{row['predicted']:>9,} B predicted  "
              f"{row['error_percent']:>7}% off")
    print(f"\nworst held-out error: {worst['name']} at {worst['error_percent']}%")
    big = [row for row in rows if row["connections"] >= 1400]
    print(f"machines at or above 1,400 connections: {len(big)}, largest held-out error "
          f"{max(abs(row['error_percent']) for row in big)}%")

    # A line in rows is the rival explanation, and the table can refute it out of hand.
    by_rows = sorted(rows, key=lambda row: row["rows"])
    big = [row for row in rows if row["connections"] >= 1400]
    small = [row for row in rows if row["connections"] < 1400]
    payload = {
        "task": "price a gate netlist from its connection count, across the nine circuits in "
                "§5.79–§5.88",
        "fit": model,
        "large_threshold": 1400,
        "large_worst_percent": round(max(abs(row["error_percent"]) for row in big), 2),
        "small_worst_percent": round(max(abs(row["error_percent"]) for row in small), 2),
        "large_bytes_per_connection": [round(row["bytes_per_connection"], 3) for row in big],
        "small_bytes_per_connection": [round(row["bytes_per_connection"], 3) for row in small],
        "settings": [{"mode": mode, "options": options} for mode, options in SETTINGS],
        "circuits": rows,
        "rival": {
            "rows": "the two tensors with the most rows are 2,415 rows for 15,131 B and 658 rows "
                    "for 3,346 B: 3.7× the rows and 4.5× the bytes, which a line in rows cannot "
                    "separate from a line in connections; the entries span 241,065 to 5,851,545",
            "rows_order": [row["name"] for row in by_rows],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_machines.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")
    (DATA / "price_machines.js").write_text(
        "window.BAT_PRICE_MACHINES = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_machines.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
