#!/usr/bin/env python3
"""The program as data: one tensor that computes three different functions.

§5.81 put a program in the weights: the opcode was decoded from the program counter, but the
sequence was compiled into the rows, so a different program was a different tensor. Here the
sequence is loaded instead. The tensor holds an ALU — add, subtract, exclusive-or, or nop,
selected by two opcode bits — and a fetch that reads those bits out of eight program wires. The
program is part of the initial state, and the latch rows copy it back unchanged:

    registers    P 8, A 8, PC 2, program 8 (four opcodes of two bits)
    fetch        opcode = program[2 * PC]
    execute      P <- ALU(opcode, P, A); PC <- PC + 1 (mod 4); program <- program

So the same 226-row tensor computes 3A, −3A or 2A depending only on which eight bits the caller
loads, and the set of functions is bounded by the four available instructions and the four-cycle
program, not by the weights. That is the first thing in this part of the paper where the archive
carries an interpreter rather than a program.

It also changes what a lossy archive can damage. In §5.81 the instruction decode was weights, so a
moved weight could change the program. Here the program is data: the codec can only hurt the ALU
and the fetch, and a wrong *program* is a different thing from a wrong *program counter* — a
distinction the table makes possible by running three loads through one archive.

Writes tmp/gate_alu.pt and docs/data/gate_alu.json (with a .js twin).

Usage:
    python scripts/gate_alu.py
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
P_BITS, A_BITS, PC_BITS, PROG_BITS = 8, 8, 2, 8
STATE = P_BITS + A_BITS + PC_BITS + PROG_BITS
CLOCKS = 4          # one pass over the four instruction slots
PROGRAM_SLOTS = 4
NOP, ADD, SUB, XOR_OP = 0b00, 0b01, 0b10, 0b11
PROGRAMS = (
    ("3A", (ADD, ADD, ADD, NOP)),
    ("-3A", (SUB, SUB, SUB, NOP)),
    ("2A", (XOR_OP, ADD, NOP, NOP)),
)


def and2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 2)


def or2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 1)


def not_(net: Netlist, a):
    return net.gate([(a, -1)], 0)


def mux(net: Netlist, select, when_one, when_zero, inverted=None):
    inverted = not_(net, select) if inverted is None else inverted
    return or2(net, and2(net, select, when_one), and2(net, inverted, when_zero))


def build() -> tuple:
    net = Netlist(STATE)
    product = list(range(0, P_BITS))
    argument = list(range(P_BITS, P_BITS + A_BITS))
    counter = list(range(P_BITS + A_BITS, P_BITS + A_BITS + PC_BITS))
    program = list(range(P_BITS + A_BITS + PC_BITS, STATE))
    low, high = counter
    not_high = not_(net, high)
    not_low = not_(net, low)

    # Fetch: pick two opcode bits out of the program by the program counter.
    slot = [and2(net, not_low, not_high), and2(net, low, not_high),
            and2(net, not_low, high), and2(net, low, high)]
    opcode = []
    for bit in range(2):
        terms = [and2(net, slot[index], program[2 * index + bit]) for index in range(PROGRAM_SLOTS)]
        opcode.append(or2(net, or2(net, terms[0], terms[1]), or2(net, terms[2], terms[3])))
    op_low, op_high = opcode
    fetch = len(net.rows)

    # Execute: one adder with a conditional complement, one exclusive-or, and a four-way mux.
    subtract = and2(net, op_high, not_(net, op_low))
    complement = [xor(net, argument[bit], subtract) for bit in range(A_BITS)]
    sums: list = []
    carry = subtract
    for bit in range(A_BITS):
        parity, carry = full_adder(net, product[bit], complement[bit], carry)
        sums.append(parity)
    xors = [xor(net, product[bit], argument[bit]) for bit in range(A_BITS)]
    is_add = and2(net, op_low, not_(net, op_high))
    is_xor = and2(net, op_low, op_high)
    result = []
    for bit in range(A_BITS):
        adding = mux(net, is_add, sums[bit], product[bit])
        other = mux(net, is_xor, xors[bit], sums[bit])
        result.append(mux(net, op_high, other, adding))
    execute = len(net.rows) - fetch

    # The program counter advances modulo four; the program is copied back untouched.
    next_counter = [not_(net, low), xor(net, low, high)]
    next_program = [net.gate([(wire, 1)], 1) for wire in program]
    sequencing = len(net.rows) - fetch - execute

    # Latch rows last, in register order: P, A, PC, program.
    for wire in result:
        net.gate([(wire, 1)], 1)
    for wire in argument:
        net.gate([(wire, 1)], 1)
    for wire in next_counter:
        net.gate([(wire, 1)], 1)
    for wire in next_program:
        net.gate([(wire, 1)], 1)
    return net, {"fetch": fetch, "execute": execute, "sequencing": sequencing}


def initial(values: torch.Tensor, program) -> torch.Tensor:
    state = torch.zeros(values.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, P_BITS + index] = (values >> index) & 1
    for index, opcode in enumerate(program):
        state[:, P_BITS + A_BITS + PC_BITS + 2 * index] = (opcode >> 0) & 1
        state[:, P_BITS + A_BITS + PC_BITS + 2 * index + 1] = (opcode >> 1) & 1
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


def value(state: torch.Tensor) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(P_BITS):
        total = total | (state[:, index] << index)
    return total


def expected(name: str, argument: torch.Tensor) -> torch.Tensor:
    if name == "3A":
        return (3 * argument) % 256
    if name == "-3A":
        return (-3 * argument) % 256
    if name == "2A":
        return (2 * argument) % 256
    raise AssertionError(name)


def main() -> int:
    net, stages = build()
    matrix = net.matrix()
    arguments = torch.arange(1 << A_BITS)
    entries = int(matrix.numel())
    print(f"interpreter: {len(net.rows)} rows ({stages['fetch']} fetch, {stages['execute']} execute, "
          f"{stages['sequencing']} sequencing, {STATE} latch), {STATE} state bits, "
          f"{entries:,} entries, {entries * 4:,} B")

    reference: dict = {}
    for name, program in PROGRAMS:
        history = clock(matrix, initial(arguments, program))
        got = value(history[-1])
        assert torch.equal(got, expected(name, arguments)), f"the reference must compute {name}"
        reference[name] = history
        print(f"  load {name:<4} -> {int((got == expected(name, arguments)).sum())}/256 exact")

    encoders: list = []
    settings = (
        ("lossless", {}),
        ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
        ("ternary", {"threshold": 0.0}),
        ("codebook", {"layer_codebook_sizes": {"gates": 2}}),
        ("sparse", {"sparsity": 0.99}),
    )
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for mode, options in settings:
            decoded, size = encode({"gates": matrix}, mode, options, folder)
            exact = torch.equal(decoded["gates"], matrix)
            counts = {}
            for name, program in PROGRAMS:
                history = clock(decoded["gates"], initial(arguments, program))
                counts[name] = int((value(history[-1]) == expected(name, arguments)).sum())
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "counts": counts,
            })
            print(f"  {mode:<9} {json.dumps(options):<42}{size:>8,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  "
                  + "  ".join(f"{name} {counts[name]:>3}" for name, _ in PROGRAMS))

    (ROOT / "tmp").mkdir(exist_ok=True)
    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_alu.pt")
    payload = {
        "task": "an interpreter in one tensor: the program is loaded as data, the ALU is the rows",
        "machine": {
            "name": "four-slot accumulator",
            "instruction_set": {"00": "NOP", "01": "ADD", "10": "SUB", "11": "XOR"},
            "registers": {"P": P_BITS, "A": A_BITS, "PC": PC_BITS, "program": PROG_BITS},
            "state_bits": STATE,
            "gates": len(net.rows),
            "fetch_gates": stages["fetch"],
            "execute_gates": stages["execute"],
            "sequencing_gates": stages["sequencing"],
            "latch_gates": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "connections": int((matrix != 0).sum()),
            "clocks": CLOCKS,
            "latch_rule": "the last state_bits gate rows are the register file, in order",
        },
        "programs": [
            {"name": name, "opcodes": [int(opcode) for opcode in program],
             "effect": f"P = {name.replace('A', 'A')} mod 256"}
            for name, program in PROGRAMS
        ],
        "reference": {
            "inputs": int(arguments.numel()),
            "basis": "every 8-bit input, per loaded program",
            "counts": {name: int(arguments.numel()) for name, _ in PROGRAMS},
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock", "the latch rule", "the initial state"],
            "weights": ["the fetch", "the ALU", "the program counter"],
            "data": ["the program", "the operand"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_alu.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "gate_alu.js").write_text(
        "window.BAT_GATE_ALU = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_alu.json'} and tmp/gate_alu.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
