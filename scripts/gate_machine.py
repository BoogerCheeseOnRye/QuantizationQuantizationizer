#!/usr/bin/env python3
"""The loop is the weights: a machine with registers and a clock, stored in one tensor.

§5.79 compiled a circuit into one tensor of weights in {−1, 0, +1} and showed that the ternary
coder reproduces every gate's decision, because it stores a positive per-row scale and a gate is
a sign test. That circuit was combinational: no state, so every run was one pass over the rows.

This probe adds the one thing a wiring diagram does not have — a clock. Twenty of the tensor's
wires are a register file (an 8-bit accumulator P, an 8-bit multiplicand A and a 4-bit multiplier
B), and the last twenty gate rows are the next-state lines. The interpreter is then a loop:

    repeat: wires = threshold(W · wires); state = wires[last 20]

and the program it runs is a shift-and-add multiplier — `P += A & B0; A <<= 1; B >>= 1` — which
multiplies every pair of 4-bit operands in four clocks. That is 81 rows against the 191 that
§5.79's combinational 4-bit multiplier needed, for the same 256 pairs, four clocks later: the
first space-for-time trade in this part of the paper, with the loop body in the weights.

The interesting measurement is not the exact run, it is what a lossy archive does to a loop. A
combinational error is one wrong answer; a sequential one is wrong state, and every later clock
inherits it. So each encoder is decoded, clocked four times, and compared to the reference state
bit for bit after every clock — the states column is the decay curve, not a single number.

Writes tmp/gate_machine.pt and docs/data/gate_machine.json (with a .js twin).

Usage:
    python scripts/gate_machine.py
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

from gate_netlist import CONSTANTS, Netlist, encode, evaluate, full_adder, xor  # noqa: E402

DATA = ROOT / "docs" / "data"
P_BITS, A_BITS, B_BITS = 8, 8, 4
STATE = P_BITS + A_BITS + B_BITS
CLOCKS = 4
BITS = 4


def build() -> Netlist:
    """One clock of the machine: arithmetic first, the twenty latch lines last."""
    net = Netlist(STATE)
    product = list(range(0, P_BITS))
    multiplicand = list(range(P_BITS, P_BITS + A_BITS))
    multiplier = list(range(P_BITS + A_BITS, STATE))

    # P += A & B0: eight mask gates, then an eight-bit ripple add.
    masked = [net.gate([(multiplicand[index], 1), (multiplier[0], 1)], 2)
              for index in range(A_BITS)]
    sums = [xor(net, product[0], masked[0])]
    carry = net.gate([(product[0], 1), (masked[0], 1)], 2)
    for index in range(1, P_BITS):
        parity, carry = full_adder(net, product[index], masked[index], carry)
        sums.append(parity)

    # The latch block, in register order: P, then A << 1, then B >> 1.
    for wire in sums:
        net.gate([(wire, 1)], 1)
    net.zero()
    for index in range(1, A_BITS):
        net.gate([(multiplicand[index - 1], 1)], 1)
    for index in range(1, B_BITS):
        net.gate([(multiplier[index], 1)], 1)
    net.zero()
    return net


def initial(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(left.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, P_BITS + index] = (left >> index) & 1
    for index in range(B_BITS):
        state[:, P_BITS + A_BITS + index] = (right >> index) & 1
    return state


def clock(matrix: torch.Tensor, state: torch.Tensor, clocks: int = CLOCKS) -> list:
    """Apply the rows, then latch the last STATE gate wires. That is the whole interpreter."""
    gates, _ = matrix.shape
    first = STATE + len(CONSTANTS)
    history = []
    for _ in range(clocks):
        wires = evaluate(matrix, STATE, state)
        state = (wires[:, first + gates - STATE:] >= 0.5).to(torch.int64)
        history.append(state.clone())
    return history


def value(state: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(P_BITS):
        total = total | (state[:, index] << index)
    return total


def main() -> int:
    net = build()
    matrix = net.matrix()
    left = torch.arange(1 << BITS).repeat_interleave(1 << BITS)
    right = torch.arange(1 << BITS).repeat(1 << BITS)
    state = initial(left, right)

    reference = clock(matrix, state)
    products = value(reference[-1])
    assert torch.equal(products, left * right), "the reference machine must multiply"
    entries = int(matrix.numel())

    print(f"machine: {len(net.rows)} rows, {STATE} state bits, tensor "
          f"{entries:,} entries, {entries * 4:,} B of float32")
    print(f"reference: {products.shape[0]} pairs, {CLOCKS} clocks, "
          f"{int((products == left * right).sum())} products exact")

    encoders: list = []
    settings = (
        ("lossless", {}),
        ("codebook", {"layer_codebook_sizes": {"gates": 2}}),
        ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
        ("ternary", {"threshold": 0.0}),
        ("ternary", {"threshold": 0.05}),
        ("sparse", {"sparsity": 0.5}),
        ("sparse", {"sparsity": 0.99}),
    )
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for mode, options in settings:
            decoded, size = encode({"gates": matrix}, mode, options, folder)
            exact = torch.equal(decoded["gates"], matrix)
            history = clock(decoded["gates"], state)
            states = [int((step == want).all(dim=1).sum())
                      for step, want in zip(history, reference)]
            got = value(history[-1])
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "bytes_per_row": round(size / len(net.rows), 3),
                "weights_exact": bool(exact),
                "states_correct": states,
                "products_correct": int((got == left * right).sum()),
                "products": int(left.numel()),
            })
            print(f"  {mode:<9} {json.dumps(options):<44}{size:>7,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  states "
                  f"{'/'.join(str(count) for count in states)}  products "
                  f"{int((got == left * right).sum())}/{int(left.numel())}")

    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_machine.pt")
    payload = {
        "task": "a program with a loop stored in one tensor: registers, a clock, "
                "and the loop body as gate weights",
        "machine": {
            "name": "shift-and-add multiplier",
            "instruction": "P += A & B0; A <<= 1; B >>= 1",
            "registers": {"P": P_BITS, "A": A_BITS, "B": B_BITS},
            "clocks": CLOCKS,
            "gates": len(net.rows),
            "state_bits": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "latch_rule": "the last state_bits gate rows are the register file, in order",
        },
        "reference": {
            "pairs": int(left.numel()),
            "basis": "exhaustive over the 4-bit operand domain",
            "products_correct": int((products == left * right).sum()),
            "states_per_clock": [int(left.numel())] * CLOCKS,
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock", "the latch rule", "the initial state"],
            "weights": ["the arithmetic", "every next-state line"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_machine.json").write_text(json.dumps(payload, indent=2) + "\n",
                                            encoding="utf-8")
    (DATA / "gate_machine.js").write_text(
        "window.BAT_GATE_MACHINE = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_machine.json'} and tmp/gate_machine.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
