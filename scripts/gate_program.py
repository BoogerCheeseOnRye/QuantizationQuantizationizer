#!/usr/bin/env python3
"""Code and datapath in one tensor: a three-instruction machine that runs a loop.

§5.80 gave the netlist a clock, but the clock had nothing to decide: the loop body was the same
arithmetic every cycle. Here the register file holds a program counter, the instruction is decoded
from it by gates in the same matrix, and the datapath is muxed by the decode. The program is

    0  BZ    if A == 0 goto HLT else goto BIT      (a branch on data)
    1  BIT   P += A & 1; A >>= 1; goto BZ          (count one bit, shift)
    2  HLT   hold

which counts the set bits of an 8-bit input in up to seventeen clocks, then stops. The number of
iterations is a property of the input, not of the tensor: a weight matrix that has no branch
cannot do this at a fixed clock count.

Everything is still one tensor of weights in {−1, 0, +1}: 14 state wires (P 4, A 8, PC 2), the
three constant wires, and one row per gate, with the last fourteen rows the register file. The
interpreter is unchanged in shape and one line longer, because the state now carries its own
instruction pointer:

    repeat: wires = threshold(W · wires); state = wires[last 14]

The measurement that matters is not that the exact archives run the program, it is what the lossy
ones do to control flow. A wrong data bit gives a wrong count; a wrong branch bit gives a machine
that halts at the wrong time, or never halts, and the paper can tell those apart because the
reference has a halt clock for every input.

Writes tmp/gate_program.pt and docs/data/gate_program.json (with a .js twin).

Usage:
    python scripts/gate_program.py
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

from gate_netlist import CONSTANTS, Netlist, encode, evaluate, xor  # noqa: E402

DATA = ROOT / "docs" / "data"
P_BITS, A_BITS, PC_BITS = 4, 8, 2
STATE = P_BITS + A_BITS + PC_BITS
HALT = 2
CLOCKS = 20
BITS = 8


def and2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 2)


def or2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 1)


def not_(net: Netlist, a):
    return net.gate([(a, -1)], 0)


def mux(net: Netlist, select, when_one, when_zero, inverted=None):
    """select ? when_one : when_zero, with the inverted select shared when given."""
    at_one = and2(net, select, when_one)
    at_zero = and2(net, inverted, when_zero)
    return or2(net, at_one, at_zero)


def build() -> tuple:
    """One clock of the machine, and the gate index where each stage starts."""
    net = Netlist(STATE)
    argument = list(range(0, P_BITS))
    work = list(range(P_BITS, P_BITS + A_BITS))
    counter = list(range(P_BITS + A_BITS, STATE))

    # Decode: which instruction is this?  PC = 00 branch, 01 step, 1x halt.
    test_bit, step_bit = counter
    not_step = not_(net, step_bit)
    active = and2(net, test_bit, not_step)          # PC == 01
    searching = and2(net, not_(net, test_bit), not_step)  # PC == 00
    low_half = or2(net, or2(net, work[0], work[1]), or2(net, work[2], work[3]))
    high_half = or2(net, or2(net, work[4], work[5]), or2(net, work[6], work[7]))
    zero_input = not_(net, or2(net, low_half, high_half))
    control = len(net.rows)

    # Datapath: P += A & 1 while stepping, and A >>= 1.
    low_bit = and2(net, active, work[0])
    argument_bits: list = []
    carry = low_bit
    for index, bit in enumerate(argument):
        argument_bits.append(xor(net, bit, carry))
        if index + 1 < len(argument):
            carry = and2(net, bit, carry)
    not_active = not_(net, active)
    shifted: list = []
    for index in range(A_BITS - 1):
        shifted.append(mux(net, active, work[index + 1], work[index], not_active))
    shifted.append(and2(net, not_active, work[A_BITS - 1]))
    datapath = len(net.rows) - control

    # Next instruction pointer: the branch is one gate on the zero test.
    next_test_bit = and2(net, searching, not_(net, zero_input))
    next_step_bit = or2(net, and2(net, searching, zero_input), step_bit)
    next_counter = [next_test_bit, next_step_bit]
    control = len(net.rows) - datapath

    # Latch rows last, in register order.
    for wire in argument_bits:
        net.gate([(wire, 1)], 1)
    for wire in shifted:
        net.gate([(wire, 1)], 1)
    for wire in next_counter:
        net.gate([(wire, 1)], 1)
    return net, {"control": control, "datapath": datapath}


def initial(values: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(values.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, P_BITS + index] = (values >> index) & 1
    return state


def clock(matrix: torch.Tensor, state: torch.Tensor, clocks: int = CLOCKS) -> list:
    gates, _ = matrix.shape
    first = STATE + len(CONSTANTS)
    history = []
    for _ in range(clocks):
        wires = evaluate(matrix, STATE, state)
        state = (wires[:, first + gates - STATE:] >= 0.5).to(torch.int64)
        history.append(state.clone())
    return history


def counted(state: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(P_BITS):
        total = total | (state[:, index] << index)
    return total


def program_counter(state: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(PC_BITS):
        total = total | (state[:, P_BITS + A_BITS + index] << index)
    return total


def halt_clock(history: list) -> torch.Tensor:
    """The first clock at which the machine is in HLT, or 0 if it never gets there."""
    first = torch.zeros(history[0].shape[0], dtype=torch.int64)
    for step, state in enumerate(history, start=1):
        halted = program_counter(state) == HALT
        first = torch.where((first == 0) & halted, torch.full_like(first, step), first)
    return first


def main() -> int:
    net, stages = build()
    matrix = net.matrix()
    values = torch.arange(1 << BITS)
    state = initial(values)
    reference = clock(matrix, state)
    expected = torch.tensor([bin(int(value)).count("1") for value in values])
    answers = counted(reference[-1])
    assert torch.equal(answers, expected), "the reference machine must count set bits"
    halt = halt_clock(reference)
    assert int(halt.min()) == 1, "an input of zero halts on the first clock"
    assert int(halt.max()) == 2 * BITS + 1, "255 needs eight loops and the final test"
    assert int((program_counter(reference[-1]) == HALT).sum()) == values.numel()
    entries = int(matrix.numel())

    print(f"machine: {len(net.rows)} rows ({stages['control']} control, "
          f"{stages['datapath']} datapath, {STATE} latch), {STATE} state bits")
    print(f"tensor: {entries:,} entries, {entries * 4:,} B of float32, "
          f"{int((matrix != 0).sum())} connections")
    print(f"reference: {int(values.numel())} inputs, halt clocks "
          f"{int(halt.min())}..{int(halt.max())}, mean {float(halt.float().mean()):.2f}, "
          f"{int((answers == expected).sum())} counts exact")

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
            trace = all(torch.equal(step, want) for step, want in zip(history, reference))
            got = counted(history[-1])
            stopped = halt_clock(history)
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "counts_correct": int((got == expected).sum()),
                "inputs": int(values.numel()),
                "halted": int((program_counter(history[-1]) == HALT).sum()),
                "same_halt_clock": int(((stopped == halt) & (stopped > 0)).sum()),
                "never_halted": int((stopped == 0).sum()),
                "trace_exact": bool(trace),
                "mean_halt_clock": round(float(stopped.float().mean()), 2),
            })
            row = encoders[-1]
            print(f"  {mode:<9} {json.dumps(options):<44}{size:>7,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  counts {row['counts_correct']:>3}/256  "
                  f"halted {row['halted']:>3}  same clock {row['same_halt_clock']:>3}  "
                  f"trace {'exact' if trace else 'diverged'}")

    (ROOT / "tmp").mkdir(exist_ok=True)
    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_program.pt")
    payload = {
        "task": "code and datapath in one tensor: a program counter, an opcode decoded by gates, "
                "and a branch on data",
        "machine": {
            "name": "set-bit counter",
            "instruction_set": ["BZ (branch on A == 0)", "BIT (P += A & 1; A >>= 1)", "HLT"],
            "registers": {"P": P_BITS, "A": A_BITS, "PC": PC_BITS},
            "state_bits": STATE,
            "gates": len(net.rows),
            "control_gates": stages["control"],
            "datapath_gates": stages["datapath"],
            "latch_gates": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "connections": int((matrix != 0).sum()),
            "clocks_run": CLOCKS,
            "latch_rule": "the last state_bits gate rows are the register file, in order",
        },
        "reference": {
            "inputs": int(values.numel()),
            "basis": "every 8-bit input",
            "counts_correct": int((answers == expected).sum()),
            "halt_clock_min": int(halt.min()),
            "halt_clock_max": int(halt.max()),
            "mean_halt_clock": round(float(halt.float().mean()), 2),
            "all_halted": bool(int((program_counter(reference[-1]) == HALT).sum()) == values.numel()),
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock", "the latch rule", "the initial state"],
            "weights": ["the decode", "the branch and the next instruction pointer",
                        "the datapath"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_program.json").write_text(json.dumps(payload, indent=2) + "\n",
                                            encoding="utf-8")
    (DATA / "gate_program.js").write_text(
        "window.BAT_GATE_PROGRAM = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_program.json'} and tmp/gate_program.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
