#!/usr/bin/env python3
"""A second held-out set, and the correction the first one refused to make.

§5.90 closed on a rule that behaved as a ceiling: 350 + 2.0 × connections over-predicted four unseen
circuits by 8.3–18.0%, mean 12.4%, and the section declined to divide the bias out because that would
fit the slope to the test set. The declined correction is now the experiment. Take that 12.4% at its
word, drop the slope to 2.0 × (1 − 0.1238) = 1.75, and price a *different* four circuits that neither
the rule nor the correction has seen:

    24-bit adder        ripple-carry at the widest width used so far
    12-bit incrementer  the carry chain again, twice as wide
    5-bit multiplier    schoolbook, one bit narrower than §5.90's
    4-to-16 decoder     a new family: one AND gate per output over four literals

If the bias is a property of the generator rather than of the nine machines and four circuits that
produced it, the corrected rule should centre its errors near zero on this set. If it does not, the
bias was a coincidence of the sample, which is what §5.90 said four points could not rule out.

Both rules are reported for every circuit: the published ceiling and the centred correction.

Writes docs/data/price_centre.json (with a .js twin). No tensor is written.

Usage:
    python scripts/price_centre.py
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
from gate_jump import and2, not_, xor  # noqa: E402
from gate_netlist import Netlist, encode  # noqa: E402

DATA = ROOT / "docs" / "data"
FIXED, CEILING_SLOPE, CENTRE_SLOPE = 350, 2.0, 1.75
ADD_BITS, INCREMENT_BITS, MULTIPLY_BITS, DECODER_BITS = 24, 12, 5, 4


def as_net(built):
    return built[0] if isinstance(built, tuple) else built


def build_increment(bits: int = INCREMENT_BITS):
    net = Netlist(bits)
    outputs = [not_(net, 0)]
    carry = 0
    for index in range(1, bits):
        outputs.append(xor(net, index, carry))
        carry = and2(net, index, carry)
    return net, outputs


def build_decoder(bits: int = DECODER_BITS):
    """One AND gate per output over one literal per input bit: a new gate shape for this paper."""
    net = Netlist(bits)
    inverse = [not_(net, index) for index in range(bits)]
    outputs = []
    for value in range(1 << bits):
        terms = [(index if (value >> index) & 1 else inverse[index], 1) for index in range(bits)]
        outputs.append(net.gate(terms, len(terms)))
    return net, outputs


def held_out() -> list:
    return [
        ("24-bit adder", gate_netlist.build_addition(ADD_BITS)[0]),
        ("12-bit incrementer", as_net(build_increment())),
        ("5-bit multiplier", as_net(gate_netlist.build_multiplication(MULTIPLY_BITS))),
        ("4-to-16 decoder", as_net(build_decoder())),
    ]


def main() -> int:
    source = json.loads((DATA / "price_check.json").read_text(encoding="utf-8"))
    # The ratio form of the bias: what fraction of the ceiling the first set actually used.
    ratios = [row["measured"] / row["budget"] for row in source["circuits"]]
    ratio = round(sum(ratios) / len(ratios), 4)
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, net in held_out():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            ceiling = FIXED + CEILING_SLOPE * connections
            centre = FIXED + CENTRE_SLOPE * connections
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            rows.append({
                "name": name,
                "rows": len(net.rows),
                "entries": int(matrix.numel()),
                "connections": connections,
                "ceiling": round(ceiling),
                "centre": round(centre),
                "scaled": round(ratio * ceiling),
                "measured": size,
                "ceiling_error_percent": round(100 * (size - ceiling) / ceiling, 2),
                "centre_error_percent": round(100 * (size - centre) / centre, 2),
                "scaled_error_percent": round(100 * (size - ratio * ceiling) / (ratio * ceiling), 2),
                "bytes_per_connection": round(size / connections, 3),
            })
            row = rows[-1]
            print(f"{name:<20}{connections:>6} conn  ceiling {row['ceiling']:>7,} "
                  f"({row['ceiling_error_percent']:>7}%)  centre {row['centre']:>7,} "
                  f"({row['centre_error_percent']:>7}%)  scaled {row['scaled']:>7,} "
                  f"({row['scaled_error_percent']:>7}%)  measured {size:>7,}  "
                  f"{row['bytes_per_connection']} B/conn")

    def spread(key: str) -> tuple:
        errors = [row[key] for row in rows]
        return round(sum(errors) / len(errors), 2), round(max(abs(value) for value in errors), 2)

    ceiling_mean, ceiling_worst = spread("ceiling_error_percent")
    centre_mean, centre_worst = spread("centre_error_percent")
    scaled_mean, scaled_worst = spread("scaled_error_percent")
    print(f"\nceiling: mean {ceiling_mean}%, worst {ceiling_worst}%")
    print(f"centre:  mean {centre_mean}%, worst {centre_worst}%")
    print(f"scaled:  mean {scaled_mean}%, worst {scaled_worst}% (factor {ratio})")

    payload = {
        "task": "a second held-out set testing whether §5.90's 12.4% over-prediction is a "
                "property of the generator or of the sample",
        "rules": {
            "ceiling": {"fixed": FIXED, "slope": CEILING_SLOPE, "form": "350 + 2.0 × connections"},
            "centre": {"fixed": FIXED, "slope": CENTRE_SLOPE,
                       "form": "350 + 1.75 × connections",
                       "derivation": "slope scaled by 1 − 0.124, the mean over-prediction of §5.90"},
            "scaled": {"factor": ratio,
                       "form": f"{ratio} × (350 + 2.0 × connections)",
                       "derivation": "mean measured/budget ratio over the four circuits of §5.90"},
        },
        "first_set_bias_percent": source["summary"]["budget_mean_percent"],
        "scale_from_first_set": ratio,
        "circuits": rows,
        "summary": {
            "ceiling_mean_percent": ceiling_mean,
            "ceiling_worst_percent": ceiling_worst,
            "centre_mean_percent": centre_mean,
            "centre_worst_percent": centre_worst,
            "scaled_mean_percent": scaled_mean,
            "scaled_worst_percent": scaled_worst,
            "centre_closer": sum(abs(row["centre_error_percent"]) < abs(row["ceiling_error_percent"])
                                 for row in rows),
            "scaled_closer": sum(abs(row["scaled_error_percent"])
                                 < abs(row["ceiling_error_percent"]) for row in rows),
            "circuits": len(rows),
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "price_centre.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_centre.js").write_text(
        "window.BAT_PRICE_CENTRE = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'price_centre.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
