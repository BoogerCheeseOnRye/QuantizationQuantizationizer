#!/usr/bin/env python3
"""A gate netlist stored as one tensor whose weights are already on the codec's grid.

§5.76–5.78 stored programs as float tensors: a router, a calculator, a whole tool call. Every
one of them needed the lossless mode, because a quantiser moves their values off the numbers
the program decided on. This probe writes the program in the alphabet the ternary quantiser
produces — every weight is −1, 0 or +1 — and measures what each encoder does to the behaviour.

The program is a threshold netlist and the interpreter is four lines:

    wire_i = 1 if sum_j W[i, j] * wire_j >= 0 else 0

Wire ids 0..2n−1 are the operand bits (little-endian), the next three are the constants 1, 2
and 4 (so a gate's threshold is written as signs on those wires and never needs a weight
outside the alphabet), and gate i's output is wire 2n+3+i. One row per gate, one tensor, and
the whole thing is a Boolean circuit: XOR, AND, OR and NOT are single gates with weights in
{−1, 0, +1}, so a ripple-carry adder and a schoolbook multiplier are just rows.

Two consequences are measured. (i) A positive per-row scale cannot change the sign of a sum,
and the ternary quantiser stores exactly a per-row scale plus signs — so a ternary archive
reproduces every gate's decision while its weights differ from the input. (ii) An encoder that
changes which weights are zero changes the circuit, however small the archive.

Verification is "decode the archive, then run the circuit": every operand pair for 4- and
8-bit operands, and 65,536 sampled pairs at 16 and 32 bits. Writes tmp/gate_netlist.pt
(the 8-bit adder), tmp/gate_multiplier.pt (the 4-bit multiplier) and
docs/data/gate_netlist.json (with a .js twin).

Usage:
    python scripts/gate_netlist.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CONSTANTS = (1.0, 2.0, 4.0)  # fixed wires, so a threshold up to 7 stays a sign
SAMPLES = 65_536
WIDTHS = (4, 8, 16, 32)
ENCODER_WIDTH = 8
MULTIPLIER_WIDTH = 4


class Netlist:
    """A threshold circuit: one row per gate over the wires that already exist."""

    def __init__(self, inputs: int):
        self.inputs = int(inputs)
        self.rows: list = []

    def gate(self, terms, threshold: int = 0):
        """Emit a gate over `terms` — a list of (wire, −1 or +1) — with `threshold`."""
        row: dict = {}
        for wire, weight in terms:
            if weight not in (-1, 1):
                raise ValueError(f"weights must be ±1, got {weight}")
            row[int(wire)] = row.get(int(wire), 0) + weight
        for bit, _ in enumerate(CONSTANTS):
            if (threshold >> bit) & 1:
                row[self.inputs + bit] = row.get(self.inputs + bit, 0) - 1
        for weight in row.values():
            if weight not in (-1, 1):
                raise ValueError(f"a gate cancels itself: {row}")
        if not 0 <= threshold <= sum(int(value) for value in CONSTANTS):
            raise ValueError(f"threshold {threshold} cannot be written with {CONSTANTS}")
        self.rows.append(row)
        return self.inputs + len(CONSTANTS) + len(self.rows) - 1

    def zero(self):
        """A wire that is 0 for every input."""
        return self.gate([], 1)

    def matrix(self) -> torch.Tensor:
        gates = len(self.rows)
        width = self.inputs + len(CONSTANTS) + gates
        tensor = torch.zeros(gates, width, dtype=torch.float32)
        for index, row in enumerate(self.rows):
            for wire, weight in row.items():
                tensor[index, wire] = float(weight)
        return tensor


def xor(net: Netlist, a, b):
    """a XOR b = (a + b >= 1) AND NOT (a + b >= 2), in three gates."""
    at_least_one = net.gate([(a, 1), (b, 1)], 1)
    at_least_two = net.gate([(a, 1), (b, 1)], 2)
    return net.gate([(at_least_one, 1), (at_least_two, -1)], 1)


def full_adder(net: Netlist, a, b, carry):
    """Sum bit and carry-out; seven gates, no weight outside {−1, 0, +1}."""
    parity = xor(net, xor(net, a, b), carry)
    return parity, net.gate([(a, 1), (b, 1), (carry, 1)], 2)


def build_addition(bits: int):
    net = Netlist(2 * bits)
    left = list(range(bits))
    right = [bits + index for index in range(bits)]
    outputs: list = []
    carry = None
    for index in range(bits):
        if carry is None:
            outputs.append(xor(net, left[index], right[index]))
            carry = net.gate([(left[index], 1), (right[index], 1)], 2)
        else:
            parity, carry = full_adder(net, left[index], right[index], carry)
            outputs.append(parity)
    outputs.append(carry)
    return net, outputs


def add_bits(net: Netlist, left: list, right: list):
    """Add two equal-width bit lists; returns the same width, dropping the final carry."""
    outputs: list = []
    carry = None
    for a, b in zip(left, right):
        if carry is None:
            outputs.append(xor(net, a, b))
            carry = net.gate([(a, 1), (b, 1)], 2)
        else:
            parity, carry = full_adder(net, a, b, carry)
            outputs.append(parity)
    return outputs


def build_multiplication(bits: int):
    net = Netlist(2 * bits)
    left = list(range(bits))
    right = [bits + index for index in range(bits)]

    words = []
    for row in range(bits):
        bits_of_row = [net.gate([(left[index], 1), (right[row], 1)], 2) for index in range(bits)]
        # A fresh zero wire per slot: a gate may not name the same wire twice, and a
        # shared constant wire would double a weight out of the alphabet.
        words.append([net.zero() for _ in range(row)] + bits_of_row
                     + [net.zero() for _ in range(bits - row)])
    product = words[0]
    for word in words[1:]:
        product = add_bits(net, product, word)
    return net, product


def evaluate(matrix: torch.Tensor, inputs: int, cases: torch.Tensor, return_wires: bool = False):
    """Run the netlist over a batch of operand bit-vectors."""
    gates, width = matrix.shape
    wires = torch.zeros(cases.shape[0], width)
    wires[:, :inputs] = cases.to(torch.float32)
    for index, value in enumerate(CONSTANTS):
        wires[:, inputs + index] = value
    first = inputs + len(CONSTANTS)
    for gate in range(gates):
        row = matrix[gate]
        index = row.nonzero().reshape(-1)
        total = (wires[:, index] * row[index]).sum(dim=1)
        wires[:, first + gate] = (total >= 0).to(torch.float32)
    return (wires, wires) if return_wires else wires


def cases_for(bits: int, multiply: bool):
    """Every pair when it is small enough, otherwise a seeded sample."""
    total = 1 << bits
    if total * total <= SAMPLES:
        left = torch.arange(total).repeat_interleave(total)
        right = torch.arange(total).repeat(total)
        basis = "exhaustive"
    else:
        generator = torch.Generator().manual_seed(0)
        left = torch.randint(0, total, (SAMPLES,), generator=generator)
        right = torch.randint(0, total, (SAMPLES,), generator=generator)
        basis = "sampled"
    rows = []
    for index in range(bits):
        rows.append((left >> index) & 1)
    for index in range(bits):
        rows.append((right >> index) & 1)
    expected = left * right if multiply else left + right
    return torch.stack(rows, dim=1), expected, basis, left, right


def bits_to_int(wires: torch.Tensor, outputs: list) -> torch.Tensor:
    value = torch.zeros(wires.shape[0], dtype=torch.int64)
    for index, wire in enumerate(outputs):
        value = value | ((wires[:, wire] >= 0.5).to(torch.int64) << index)
    return value


def run(matrix: torch.Tensor, net: Netlist, outputs: list, bits: int, multiply: bool) -> dict:
    cases, expected, basis, left, right = cases_for(bits, multiply)
    wires = evaluate(matrix, net.inputs, cases, return_wires=True)[0]
    got = bits_to_int(wires, outputs)
    return {
        "cases": int(cases.shape[0]),
        "basis": basis,
        "correct": int((got == expected).sum()),
        "left": left,
        "right": right,
        "expected": expected,
        "got": got,
        "wires": wires,
    }


def encode(state: dict, mode: str, options: dict, folder: Path) -> tuple:
    compressor = ModelCompressor(mode=mode, container="deflate", **options)
    artifact = compressor.compress(state)["artifact"]
    size = ModelCompressor.save(artifact, folder / "gates.thebat", container="deflate")
    return compressor.decompress(ModelCompressor.load(folder / "gates.thebat")), size


def main() -> int:
    torch.manual_seed(0)
    circuits: list = []
    payloads: dict = {}
    for bits in WIDTHS:
        net, outputs = build_addition(bits)
        payloads[("addition", bits)] = (net, outputs)
    net, outputs = build_multiplication(MULTIPLIER_WIDTH)
    payloads[("multiplication", MULTIPLIER_WIDTH)] = (net, outputs)

    print(f"{'circuit':<22}{'gates':>7}{'weights':>9}{'entries':>10}{'FP32 B':>10}"
          f"{'lossless':>10}{'cases':>9}{'basis':>11}{'ok':>8}{'exact':>7}")
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for (kind, bits), (net, outputs) in payloads.items():
            matrix = net.matrix()
            state = {"gates": matrix}
            decoded, size = encode(state, "lossless", {}, folder)
            exact = torch.equal(decoded["gates"], matrix)
            result = run(decoded["gates"], net, outputs, bits, kind == "multiplication")
            entries = int(matrix.numel())
            weights = int((matrix != 0).sum())
            row = {
                "name": kind,
                "bits": bits,
                "gates": len(net.rows),
                "inputs": net.inputs,
                "weights": weights,
                "entries": entries,
                "zero_fraction": round(1.0 - weights / entries, 6),
                "fp32_bytes": entries * 4,
                "lossless_bytes": size,
                "bytes_per_gate": round(size / len(net.rows), 3),
                "bytes_per_weight": round(size / weights, 3),
                "cases": result["cases"],
                "basis": result["basis"],
                "correct": result["correct"],
                "exact_weights": exact,
            }
            circuits.append(row)
            print(f"{kind + ' ' + str(bits) + '-bit':<22}{row['gates']:>7}{weights:>9}{entries:>10}"
                  f"{row['fp32_bytes']:>10,}{size:>10,}{row['cases']:>9}"
                  f"{row['basis']:>11}{row['correct']:>8}{str(exact):>7}")

        # The encoder comparison runs on the 8-bit adder and the 4-bit multiplier: one
        # tensor each, decoded, then every case re-run through the decoded weights.
        encoders: list = []
        settings = (
            ("lossless", {}),
            ("codebook", {"layer_codebook_sizes": {"gates": 2}}),
            ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
            ("codebook", {"layer_codebook_sizes": {"gates": 4}}),
            ("ternary", {"threshold": 0.0}),
            ("ternary", {"threshold": 0.05}),
            ("sparse", {"sparsity": 0.5}),
            ("sparse", {"sparsity": 0.99}),
        )
        print()
        for kind, bits in (("addition", ENCODER_WIDTH), ("multiplication", MULTIPLIER_WIDTH)):
            net, outputs = payloads[(kind, bits)]
            matrix = net.matrix()
            state = {"gates": matrix}
            for mode, options in settings:
                decoded, size = encode(state, mode, options, folder)
                exact = torch.equal(decoded["gates"], matrix)
                result = run(decoded["gates"], net, outputs, bits, kind == "multiplication")
                encoders.append({
                    "circuit": f"{kind} {bits}-bit",
                    "mode": mode,
                    "options": options,
                    "bytes": size,
                    "ratio": round(matrix.numel() * 4 / size, 2),
                    "bytes_per_weight": round(size / int((matrix != 0).sum()), 3),
                    "weights_exact": bool(exact),
                    "cases": result["cases"],
                    "cases_correct": result["correct"],
                    "function_exact": bool(result["correct"] == result["cases"]),
                })
                print(f"  {kind[:4]} {bits:>2}b {mode:<9} {json.dumps(options):<44}"
                      f"{size:>7,} B {matrix.numel() * 4 / size:>7.2f}x  weights "
                      f"{'exact' if exact else 'moved':<5}  cases "
                      f"{result['correct']:,}/{result['cases']:,}")

        # A few worked examples, so the section can print one.
        net, outputs = payloads[("addition", ENCODER_WIDTH)]
        matrix = net.matrix()
        examples = []
        for left, right in ((5, 7), (123, 45), (255, 1)):
            pairs = torch.tensor([[left, right]], dtype=torch.int64)
            rows = torch.stack([((pairs[:, 0] >> bit) & 1) for bit in range(ENCODER_WIDTH)]
                               + [((pairs[:, 1] >> bit) & 1) for bit in range(ENCODER_WIDTH)],
                               dim=1)
            wires = evaluate(matrix, net.inputs, rows)
            value = int(bits_to_int(wires, outputs)[0])
            lit = int((wires[0, net.inputs + len(CONSTANTS):] >= 0.5).sum())
            examples.append({
                "a": left,
                "b": right,
                "sum": value,
                "gates": len(net.rows),
                "gates_lit": lit,
                "agrees": value == left + right,
            })

    torch.save({"gates": payloads[("addition", ENCODER_WIDTH)][0].matrix()},
               ROOT / "tmp" / "gate_netlist.pt")
    torch.save({"gates": payloads[("multiplication", MULTIPLIER_WIDTH)][0].matrix()},
               ROOT / "tmp" / "gate_multiplier.pt")

    payload = {
        "task": "a gate netlist stored as one tensor of weights in {-1, 0, +1}",
        "rule": {
            "gate": "wire = 1 if sum(W[i, j] * wire_j) >= 0 else 0",
            "alphabet": [-1, 0, 1],
            "constants": list(CONSTANTS),
            "layout": "2n operand wires, 3 constant wires, one wire per gate",
            "gates_per_bit": "a full adder is 7 gates: parity in 6, carry in 1",
        },
        "circuits": circuits,
        "encoders": encoders,
        "examples": examples,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_netlist.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "gate_netlist.js").write_text(
        "window.BAT_GATE_NETLIST = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_netlist.json'}, tmp/gate_netlist.pt and tmp/gate_multiplier.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
