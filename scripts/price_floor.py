#!/usr/bin/env python3
"""What the fixed 398 bytes of the price are: an archive with almost nothing in it.

§5.92 fitted <span>398 + 1.44 × connections + 0.816 × entries/1000</span> and got every circuit
within 11.5% except the smallest, the 4-to-16 decoder, where the fixed term is the largest share of
the prediction. A fixed term that is a *container* cost should be measurable on its own: archive a
tensor with one weight in it and see what it costs, then add rows without adding weights, then add
weights without adding rows.

If an all-but-empty archive is already ~390 B, the term is the .thebat header and the per-tensor
metadata — the price pays it once per circuit and never per row or per entry — and the decoder's
residual is the price being fitted across sizes where the header is a different fraction of the
total.

Writes docs/data/price_floor.json (with a .js twin).

Usage:
    python scripts/price_floor.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gate_netlist import encode  # noqa: E402
from price_width import solve  # noqa: E402

DATA = ROOT / "docs" / "data"

# (label, rows, columns, number of weights) — one weight per row on the diagonal until the count
# runs out, so rows and weights move independently across the row.
SHAPES = (
    ("one row, one weight", 1, 4, 1),
    ("one row, four weights", 1, 4, 4),
    ("eight rows, eight weights", 8, 8, 8),
    ("eight rows, one weight", 8, 8, 1),
    ("64 rows, 64 weights", 64, 64, 64),
    ("64 rows, one weight", 64, 64, 1),
    ("64 rows, no weights", 64, 64, 0),
    ("256 rows, 256 weights", 256, 256, 256),
)


def build(rows: int, columns: int, weights: int) -> torch.Tensor:
    tensor = torch.zeros(rows, columns, dtype=torch.float32)
    for index in range(min(weights, rows, columns)):
        tensor[index, index] = 1.0
    return tensor


def main() -> int:
    print(f"{'archive':<26}{'rows':>6}{'weights':>9}{'entries':>9}{'bytes':>8}")
    records: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for label, rows, columns, weights in SHAPES:
            matrix = build(rows, columns, weights)
            decoded, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            # Ternary returns each row rescaled, so the gate's input is the sign, not the value.
            exact = torch.equal(decoded["gates"], matrix)
            signs = torch.equal(torch.sign(decoded["gates"]), torch.sign(matrix))
            records.append({"label": label, "rows": rows, "columns": columns,
                            "weights": weights, "entries": rows * columns,
                            "bytes": size, "exact": bool(exact), "signs_exact": bool(signs),
                            "decoded_scale": (float(decoded["gates"].abs().max())
                                              if bool(decoded["gates"].any()) else 0.0)})
            print(f"{label:<26}{rows:>6}{weights:>9}{rows * columns:>9,}{size:>8,}")

    floor = records[0]["bytes"]
    per_row = (records[3]["bytes"] - records[0]["bytes"]) / (records[3]["rows"] - records[0]["rows"])
    per_weight = ((records[4]["bytes"] - records[5]["bytes"])
                  / (records[4]["weights"] - records[5]["weights"]))
    print(f"\none weight in a 1×4 tensor: {floor} B  (the price's fixed term is 398)")
    print(f"seven extra empty rows: {records[3]['bytes'] - records[0]['bytes']} B "
          f"({round(per_row, 3)} B per row)")
    print(f"sixty-three extra weights in rows that already exist: "
          f"{records[4]['bytes'] - records[5]['bytes']} B ({round(per_weight, 3)} B per weight)")

    # Does a fixed term measured instead of fitted price the seventeen circuits better?
    arc = json.loads((DATA / "price_width.json").read_text(encoding="utf-8"))["circuits"]
    fitted = json.loads((DATA / "price_width.json").read_text(encoding="utf-8"))["model"]["layout"]

    def two_term(rows: list) -> tuple:
        """Least squares for the slope terms with the intercept held at the measured floor."""
        left = [[point["connections"], point["entries"] / 1000] for point in rows]
        target = [point["measured"] - floor for point in rows]
        cc = sum(row[0] * row[0] for row in left)
        ce = sum(row[0] * row[1] for row in left)
        ee = sum(row[1] * row[1] for row in left)
        cy = sum(row[0] * value for row, value in zip(left, target))
        ey = sum(row[1] * value for row, value in zip(left, target))
        determinant = cc * ee - ce * ce
        return (cc, ee, (ee * cy - ce * ey) / determinant, (cc * ey - ce * cy) / determinant)

    _, _, beta_fixed, gamma_fixed = two_term(arc)
    for point in arc:
        predicted = floor + beta_fixed * point["connections"] + gamma_fixed * point["entries"] / 1000
        point["floor_predicted"] = round(predicted)
        point["floor_error_percent"] = round(100 * (point["measured"] - predicted) / predicted, 2)

    # And does the rows term the empty archives just found survive being held out?
    def fit_rows(rows: list) -> tuple:
        design = [[1.0, point["rows"], point["connections"], point["entries"] / 1000]
                  for point in rows]
        return solve(design, [point["measured"] for point in rows])

    def price_rows(params: tuple, point: dict) -> float:
        alpha, beta, gamma, delta = params
        return (alpha + beta * point["rows"] + gamma * point["connections"]
                + delta * point["entries"] / 1000)

    rows_params = fit_rows(arc)
    for index, point in enumerate(arc):
        point["rows_predicted"] = round(price_rows(rows_params, point))
        point["rows_error_percent"] = round(
            100 * (point["measured"] - point["rows_predicted"]) / point["rows_predicted"], 2)
        held_params = fit_rows([other for position, other in enumerate(arc) if position != index])
        held = price_rows(held_params, point)
        point["rows_held_out_error_percent"] = round(100 * (point["measured"] - held) / held, 2)
    worst_rows = max(abs(point["rows_error_percent"]) for point in arc)
    worst_rows_held = max(arc, key=lambda point: abs(point["rows_held_out_error_percent"]))
    worst_floor = max(abs(point["floor_error_percent"]) for point in arc)
    worst_fitted = max(abs(point["layout_error_percent"]) for point in arc)
    decoder = [point for point in arc if point["name"] == "4-to-16 decoder"][0]
    print(f"\nfloor held at {floor} B: {round(beta_fixed, 3)} × connections + "
          f"{round(gamma_fixed, 4)} × entries/1000, worst {round(worst_floor, 2)}% over "
          f"{len(arc)} circuits (fitted intercept: {round(worst_fitted, 2)}%)")
    print(f"  the decoder: {decoder['measured']} B measured, {decoder['floor_predicted']} B "
          f"predicted ({decoder['floor_error_percent']}%), against {decoder['layout_predicted']} B "
          f"with the fitted {round(fitted['fixed'])} B")
    print(f"four terms (fixed, rows, connections, entries): {round(rows_params[0])} + "
          f"{round(rows_params[1], 2)} × rows + {round(rows_params[2], 2)} × connections + "
          f"{round(rows_params[3], 4)} × entries/1000, worst {round(worst_rows, 2)}% in sample, "
          f"held out {abs(worst_rows_held['rows_held_out_error_percent'])}% on "
          f"{worst_rows_held['name']}")

    payload = {
        "task": "measure the fixed term of the price with an all-but-empty archive",
        "floor_model": {"fixed": floor, "per_connection": round(beta_fixed, 4),
                        "per_thousand_entries": round(gamma_fixed, 4),
                        "worst_percent": round(worst_floor, 2),
                        "fitted_intercept_worst_percent": round(worst_fitted, 2)},
        "rows_model": {"fixed": round(rows_params[0], 1),
                       "per_row": round(rows_params[1], 4),
                       "per_connection": round(rows_params[2], 4),
                       "per_thousand_entries": round(rows_params[3], 4),
                       "worst_percent": round(worst_rows, 2),
                       "held_out_worst_percent": abs(worst_rows_held["rows_held_out_error_percent"]),
                       "held_out_worst_circuit": worst_rows_held["name"]},
        "circuits": arc,
        "note": "every archive is decoded, its signs compared to the input's and its row scale "
                "read off; ternary, deflate. Ternary returns each row rescaled, so equality of "
                "values is not expected and equality of signs is what the gate needs",
        "floor_bytes": floor,
        "bytes_per_row": round(per_row, 3),
        "bytes_per_weight_at_64_rows": round(per_weight, 3),
        "archives": records,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_floor.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_floor.js").write_text(
        "window.BAT_PRICE_FLOOR = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_floor.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
