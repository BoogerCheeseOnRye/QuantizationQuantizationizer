#!/usr/bin/env python3
"""What the layout term costs: one circuit, one connection count, five widths.

§5.89 read a width effect off the residuals — bytes per connection falls to 1.84 as machines grow
and rises to 2.19 for the unrolled clock, whose rows are 2,423 wide — and could only interpret it.
This probe measures it directly instead. The 8-bit adder of §5.79 has 166 connections and 53 rows;
give it unused input wires and every row gets wider while every weight, every connection and every
row stays exactly the same:

    width = inputs + 3 constant wires + gates

so the only thing that changes along the sweep is the number of columns a row spans. If the archive
grows with the sweep, the coder is paying for columns and the interpretation in §5.89 is a
measurement.

The section then asks whether the sweep's rate explains the last three sections' residuals: a price
with a layout term, fitted on the sweep for the per-entry cost and on the machines for the rest,
is checked against every circuit the arc has priced — the nine of Table 99 and the eight held-out
circuits of §5.90 and §5.91.

Writes docs/data/price_width.json (with a .js twin). No tensor is written.

Usage:
    python scripts/price_width.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import gate_netlist  # noqa: E402
from gate_netlist import Netlist, encode  # noqa: E402

DATA = ROOT / "docs" / "data"
PADS = (0, 64, 256, 1024, 1936)
CENTRE = 0.8761


def pad(net: Netlist, extra: int) -> Netlist:
    """The same circuit with `extra` unused input wires: every index shifts, no weight changes."""
    wide = Netlist(net.inputs + extra)
    for row in net.rows:
        wide.rows.append({wire + extra: weight for wire, weight in row.items()})
    return wide


def sweep() -> list:
    base, _ = gate_netlist.build_addition(8)
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for extra in PADS:
            net = pad(base, extra)
            matrix = net.matrix()
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            rows.append({
                "extra_inputs": extra,
                "width": int(matrix.shape[1]),
                "rows": len(net.rows),
                "entries": int(matrix.numel()),
                "connections": int((matrix != 0).sum()),
                "bytes": size,
                "bytes_per_1000_columns": round(1000 * size / matrix.shape[1], 1),
            })
            row = rows[-1]
            print(f"width {row['width']:>5}  entries {row['entries']:>9,}  connections "
                  f"{row['connections']:>4}  bytes {row['bytes']:>6,}")
    return rows


def circuits() -> list:
    """Every circuit priced so far, with its measured archive."""
    points: list = []
    for name, source in (("machines", "price_machines.json"),):
        for row in json.loads((DATA / source).read_text(encoding="utf-8"))["circuits"]:
            points.append({"name": row["name"], "set": name, "rows": row["rows"],
                           "entries": row["entries"], "connections": row["connections"],
                           "measured": row["ternary"]})
    for name, source in (("held out 1", "price_check.json"), ("held out 2", "price_centre.json")):
        for row in json.loads((DATA / source).read_text(encoding="utf-8"))["circuits"]:
            points.append({"name": row["name"], "set": name, "rows": row["rows"],
                           "entries": row["entries"], "connections": row["connections"],
                           "measured": row["measured"]})
    return points


def solve(matrix: list, target: list) -> list:
    """Least squares by normal equations; three columns, so the inverse is written out."""
    size = len(matrix[0])
    normal = [[sum(row[i] * row[j] for row in matrix) for j in range(size)] for i in range(size)]
    vector = [sum(row[i] * value for row, value in zip(matrix, target)) for i in range(size)]
    # Gaussian elimination with partial pivoting.
    for column in range(size):
        pivot = max(range(column, size), key=lambda index: abs(normal[index][column]))
        normal[column], normal[pivot] = normal[pivot], normal[column]
        vector[column], vector[pivot] = vector[pivot], vector[column]
        for index in range(column + 1, size):
            factor = normal[index][column] / normal[column][column]
            normal[index] = [a - factor * b for a, b in zip(normal[index], normal[column])]
            vector[index] -= factor * vector[column]
    answer = [0.0] * size
    for index in range(size - 1, -1, -1):
        total = vector[index] - sum(normal[index][j] * answer[j] for j in range(index + 1, size))
        answer[index] = total / normal[index][index]
    return answer


def main() -> int:
    rows = sweep()
    first, last = rows[0], rows[-1]
    per_column = (last["bytes"] - first["bytes"]) / (last["width"] - first["width"])
    per_thousand = per_column * 1000
    print(f"\n{last['bytes'] - first['bytes']:,} B over {last['width'] - first['width']:,} "
          f"columns: {per_thousand:.1f} B per 1,000 columns at fixed weights")

    points = circuits()
    three = [[1.0, point["connections"], point["entries"] / 1000] for point in points]
    alpha, beta, gamma = solve(three, [point["measured"] for point in points])
    two = [[1.0, point["connections"]] for point in points]
    alpha2, beta2 = solve(two, [point["measured"] for point in points])
    for point in points:
        entries = point["entries"] / 1000
        point["layout_predicted"] = round(alpha + beta * point["connections"] + gamma * entries)
        point["layout_error_percent"] = round(
            100 * (point["measured"] - point["layout_predicted"]) / point["layout_predicted"], 2)
        point["simple_predicted"] = round(alpha2 + beta2 * point["connections"])
        point["simple_error_percent"] = round(
            100 * (point["measured"] - point["simple_predicted"]) / point["simple_predicted"], 2)
    # Leave one out: the three-parameter fit refitted on the other sixteen circuits each time.
    for index, point in enumerate(points):
        others = [other for position, other in enumerate(points) if position != index]
        rows_fit = [[1.0, other["connections"], other["entries"] / 1000] for other in others]
        held_alpha, held_beta, held_gamma = solve(
            rows_fit, [other["measured"] for other in others])
        held = held_alpha + held_beta * point["connections"] + held_gamma * point["entries"] / 1000
        point["held_out_predicted"] = round(held)
        point["held_out_error_percent"] = round(100 * (point["measured"] - held) / held, 2)
    # The same three terms fitted on the nine machines alone, then used to price the sweep: the
    # sweep was never in that fit, so this is the model's held-out test.
    machines = [point for point in points if point["set"] == "machines"]
    m_alpha, m_beta, m_gamma = solve(
        [[1.0, point["connections"], point["entries"] / 1000] for point in machines],
        [point["measured"] for point in machines])
    for row in rows:
        predicted = m_alpha + m_beta * row["connections"] + m_gamma * row["entries"] / 1000
        row["nine_machine_predicted"] = round(predicted, 1)
        row["nine_machine_error_percent"] = round(100 * (row["bytes"] - predicted) / predicted, 2)
    machines_only = {"fixed": round(m_alpha, 1), "per_connection": round(m_beta, 4),
                     "per_thousand_entries": round(m_gamma, 4),
                     "worst_sweep_percent": round(max(abs(row["nine_machine_error_percent"])
                                                      for row in rows), 2)}
    print(f"fitted on the nine machines: {machines_only['fixed']} + "
          f"{machines_only['per_connection']} × connections + "
          f"{machines_only['per_thousand_entries']} × entries/1000; it prices the sweep to "
          f"{machines_only['worst_sweep_percent']}%")

    worst_layout = max(abs(point["layout_error_percent"]) for point in points)
    worst_simple = max(abs(point["simple_error_percent"]) for point in points)
    worst_held = max(abs(point["held_out_error_percent"]) for point in points)
    print(f"two terms (fixed + connections): worst {round(worst_simple, 2)}% over "
          f"{len(points)} circuits")
    print(f"with the entries term: {round(alpha)} + {round(beta, 3)} × connections + "
          f"{round(gamma, 4)} × entries/1000, worst {round(worst_layout, 2)}%, "
          f"held out worst {round(worst_held, 2)}%")
    for point in points:
        print(f"  {point['name']:<32}{point['measured']:>8,} B  simple "
              f"{point['simple_error_percent']:>7}%  layout {point['layout_error_percent']:>7}%"
              f"  held out {point['held_out_error_percent']:>7}%")

    payload = {
        "task": "measure the layout term directly with a width sweep at fixed weights, then price "
                "every circuit in the arc with it",
        "centre_factor": CENTRE,
        "sweep": rows,
        "sweep_slope_bytes_per_1000_columns": round(per_thousand, 2),
        "machines_only_fit": machines_only,
        "within_seven_percent": sum(1 for point in points
                                    if abs(point["layout_error_percent"]) <= 7),
        "sweep_note": "the 8-bit adder of §5.79 at 166 connections and 53 rows, with unused input "
                      "wires added so every row is wider and no weight changes",
        "model": {
            "simple": {"fixed": round(alpha2, 2), "per_connection": round(beta2, 4),
                       "worst_percent": round(worst_simple, 2)},
            "layout": {"fixed": round(alpha, 2), "per_connection": round(beta, 4),
                       "per_thousand_entries": round(gamma, 4),
                       "worst_percent": round(worst_layout, 2),
                       "held_out_worst_percent": round(worst_held, 2)},
            "form": f"{round(alpha)} + {round(beta, 3)} × connections + "
                    f"{round(gamma, 4)} × entries/1000",
        },
        "circuits": points,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_width.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_width.js").write_text(
        "window.BAT_PRICE_WIDTH = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_width.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
