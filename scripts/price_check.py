#!/usr/bin/env python3
"""A held-out test of the price: four circuits that were not used to choose the rule.

§5.89 ended with a budget — 350 + 2.0 × connections — chosen by eye against nine machines, and with
the admission that it had never met a machine it did not see. This probe is that meeting, and it is
pre-registered: every prediction below is computed from the connection count before the tensor is
encoded, and nothing about the four circuits enters the rule.

Four families, none of them in the table:

    16-bit adder        the same ripple-carry builder at a width the table never used
    16-bit incrementer  a carry chain with one operand fixed at one: 32 gates
    6-bit multiplier    the schoolbook builder at a width the table never used
    8-bit barrel shifter  a new family: three mux stages, four gates per bit per stage

Two predictions are reported for each. <em>budget</em> is §5.89's eyeballed rule; <em>line</em> is the
least-squares fit through the nine machines of §5.89, which is the estimator that rule replaced. If
the difference between them survives contact with circuits neither saw, the budget was worth the
trade; if it does not, §5.89's advice needs revising and this section says so.

Writes docs/data/price_check.json (with a .js twin). No tensor is written.

Usage:
    python scripts/price_check.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_jump import and2, mux, not_, xor  # noqa: E402
from gate_netlist import Netlist, encode  # noqa: E402
import gate_netlist  # noqa: E402

DATA = ROOT / "docs" / "data"
FIXED, SLOPE = 350, 2.0
ADD_BITS, MULTIPLY_BITS, SHIFT_BITS, SHIFT_STAGES = 16, 6, 8, 3
INCREMENT_BITS = 16


def build_increment(bits: int = INCREMENT_BITS):
    """x + 1: the low bit inverts, every higher bit is a carry chain."""
    net = Netlist(bits)
    data = list(range(bits))
    outputs = [not_(net, data[0])]
    carry = data[0]
    for index in range(1, bits):
        outputs.append(xor(net, data[index], carry))
        carry = and2(net, data[index], carry)
    return net, outputs


def build_shifter(bits: int = SHIFT_BITS, stages: int = SHIFT_STAGES):
    """A mux per bit per stage: every weight is a sign, so the netlist stays on the grid."""
    net = Netlist(bits + stages)
    data = list(range(bits))
    select = [bits + index for index in range(stages)]
    zero = net.zero()
    for stage in range(stages):
        step = 1 << stage
        moved = [data[index - step] if index >= step else zero for index in range(bits)]
        data = [mux(net, select[stage], moved[index], data[index]) for index in range(bits)]
    return net, data


def as_net(built):
    """Builders return either a netlist or a (netlist, outputs) pair."""
    return built[0] if isinstance(built, tuple) else built


def held_out() -> list:
    return [
        ("16-bit adder", f"ripple-carry, {ADD_BITS} bits",
         gate_netlist.build_addition(ADD_BITS)[0]),
        ("16-bit incrementer", "carry chain, one operand fixed", as_net(build_increment())),
        (f"{MULTIPLY_BITS}-bit multiplier", "schoolbook, partial sums",
         as_net(gate_netlist.build_multiplication(MULTIPLY_BITS))),
        ("8-bit barrel shifter", "three mux stages", as_net(build_shifter())),
    ]


def main() -> int:
    fit = json.loads((DATA / "price_machines.json").read_text(encoding="utf-8"))["fit"]
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, note, net in held_out():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            budget = FIXED + SLOPE * connections
            line = fit["intercept"] + fit["slope"] * connections
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            rows.append({
                "name": name,
                "note": note,
                "rows": len(net.rows),
                "entries": int(matrix.numel()),
                "connections": connections,
                "budget": round(budget),
                "line": round(line),
                "measured": size,
                "budget_error_percent": round(100 * (size - budget) / budget, 2),
                "line_error_percent": round(100 * (size - line) / line, 2),
                "bytes_per_connection": round(size / connections, 3),
            })
            row = rows[-1]
            print(f"{name:<22}{connections:>6} conn  budget {row['budget']:>7,}  "
                  f"line {row['line']:>7,}  measured {size:>7,}  "
                  f"budget {row['budget_error_percent']:>7}%  line {row['line_error_percent']:>7}%")

    worst_budget = max(abs(row["budget_error_percent"]) for row in rows)
    worst_line = max(abs(row["line_error_percent"]) for row in rows)
    mean_budget = sum(row["budget_error_percent"] for row in rows) / len(rows)
    mean_line = sum(row["line_error_percent"] for row in rows) / len(rows)
    print(f"\nbudget: worst {round(worst_budget, 2)}%, mean {round(mean_budget, 2)}%")
    print(f"line:   worst {round(worst_line, 2)}%, mean {round(mean_line, 2)}%")

    payload = {
        "task": "a pre-registered held-out test of §5.89's price rule on four circuits it never saw",
        "rule": {"fixed": FIXED, "slope": SLOPE,
                 "form": "350 + 2.0 × connections"},
        "line": fit,
        "circuits": rows,
        "summary": {
            "budget_worst_percent": round(worst_budget, 2),
            "budget_mean_percent": round(mean_budget, 2),
            "line_worst_percent": round(worst_line, 2),
            "line_mean_percent": round(mean_line, 2),
            "budget_wins": sum(abs(row["budget_error_percent"]) < abs(row["line_error_percent"])
                               for row in rows),
            "circuits": len(rows),
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_check.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_check.js").write_text(
        "window.BAT_PRICE_CHECK = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_check.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
