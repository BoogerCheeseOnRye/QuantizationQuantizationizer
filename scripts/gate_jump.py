#!/usr/bin/env python3
"""One program, four behaviours: a jump, and an instruction the input writes.

§5.85 and §5.86 both ended on the same two limits — no branch, and self-modifying code permitted by
the design but never exercised. Both close with one change: cells grow to six bits and a fifth
opcode, `JMP k`, appears, so a program can skip cells; and a store can write a word the counter has
not reached yet, whose opcode is therefore chosen by the input.

    memory   8 cells of 6 bits: 3 opcode bits, 3 address bits
    opcodes  000 ADD k   001 XOR k   010 ST k   011 JMP k   100 HLT
    registers   A 5 bits, PC 3 bits

The program is five short lines in eight cells:

    cell 0   ADD 6      A += the constant in cell 6 (5)
    cell 1   ST 7       memory[7] = A          <- writes an instruction
    cell 2   JMP 7      skip cells 3, 4 and 5
    cell 6   5          the constant
    cell 7   -          overwritten before the counter reaches it

After three clocks A is v + 5, so the word written into cell 7 is v + 5 and the instruction the jump
lands on is `(v + 5) >> 3`: ADD for A in 0..7, XOR for 8..15, ST for 16..23, JMP for 24..31. Each of
the four gets exactly eight of the 32 inputs, and the store class writes A into a cell the counter
has not visited. One tensor, one program, four behaviours chosen by the operand.

The measurement is therefore about the program rather than the answer: how often a lossy archive
executes the same instruction at cell 7 as the reference, ends in the same accumulator and counter,
and leaves the same program word in cell 7.

Writes tmp/gate_jump.pt and docs/data/gate_jump.json (with a .js twin).

Usage:
    python scripts/gate_jump.py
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

from gate_netlist import (  # noqa: E402
    CONSTANTS, Netlist, bits_to_int, encode, evaluate, full_adder, xor,
)

DATA = ROOT / "docs" / "data"
CELLS, CELL_BITS = 8, 6
A_BITS, PC_BITS = 5, 3
MEMORY_BITS = CELLS * CELL_BITS
STATE = A_BITS + MEMORY_BITS + PC_BITS
CLOCKS = 5
ADD, XOR_OP, STORE, JUMP, HALT = 0b000, 0b001, 0b010, 0b011, 0b100
CONSTANT_CELL, CONSTANT, TARGET = 6, 5, 7
NAMES = {ADD: "ADD", XOR_OP: "XOR", STORE: "ST", JUMP: "JMP", HALT: "HLT"}


def and2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 2)


def or2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 1)


def not_(net: Netlist, a):
    return net.gate([(a, -1)], 0)


def mux(net: Netlist, select, when_one, when_zero):
    return or2(net, and2(net, select, when_one), and2(net, not_(net, select), when_zero))


def selectors(net: Netlist, index_bits: list) -> list:
    """One wire per cell: is this index the constant? Threshold is the popcount of the cell."""
    return [net.gate([(index_bits[bit], 1 if (cell >> bit) & 1 else -1)
                      for bit in range(len(index_bits))], bin(cell).count("1"))
            for cell in range(CELLS)]


def read(net: Netlist, chosen: list, memory: list, bit: int):
    terms = [and2(net, chosen[cell], memory[cell * CELL_BITS + bit]) for cell in range(CELLS)]
    half = [or2(net, terms[index], terms[index + 1]) for index in range(0, CELLS, 2)]
    quarters = [or2(net, half[index], half[index + 1]) for index in range(0, len(half), 2)]
    return or2(net, quarters[0], quarters[1])


def instruction(opcode: int, address: int) -> int:
    return (opcode << 3) | address


def program() -> list:
    cells = [instruction(ADD, 0)] * CELLS
    cells[0] = instruction(ADD, CONSTANT_CELL)
    cells[1] = instruction(STORE, TARGET)
    cells[2] = instruction(JUMP, TARGET)
    cells[CONSTANT_CELL] = CONSTANT
    cells[TARGET] = instruction(ADD, 0)
    return cells


def phase(net: Netlist, argument: list, memory: list, counter: list, zero) -> tuple:
    """One clock from a state given as wire ids to the next state and the decoded opcode."""
    start = len(net.rows)
    fetched = [read(net, selectors(net, counter), memory, bit) for bit in range(CELL_BITS)]
    address = fetched[:3]
    high, middle, low = fetched[5], fetched[4], fetched[3]
    plain = not_(net, high)
    is_add = and2(net, plain, and2(net, not_(net, middle), not_(net, low)))
    is_xor = and2(net, plain, and2(net, not_(net, middle), low))
    is_store = and2(net, plain, and2(net, middle, not_(net, low)))
    is_jump = and2(net, plain, and2(net, middle, low))
    is_halt = and2(net, high, and2(net, not_(net, middle), not_(net, low)))

    chosen = selectors(net, address)
    operand = [read(net, chosen, memory, bit) for bit in range(CELL_BITS)]
    fetch = len(net.rows) - start

    # Datapath: add, exclusive-or, or hold.
    sums: list = []
    carry = None
    for bit in range(A_BITS):
        if carry is None:
            sums.append(xor(net, argument[bit], operand[bit]))
            carry = and2(net, argument[bit], operand[bit])
        else:
            parity, carry = full_adder(net, argument[bit], operand[bit], carry)
            sums.append(parity)
    flips = [xor(net, argument[bit], operand[bit]) for bit in range(A_BITS)]
    next_argument = [mux(net, is_add, sums[bit], mux(net, is_xor, flips[bit], argument[bit]))
                     for bit in range(A_BITS)]

    # Store: a cell keeps its value unless this instruction names it. A is five bits, so the top
    # bit of a written cell is the zero wire.
    next_memory = []
    for cell in range(CELLS):
        write = and2(net, is_store, chosen[cell])
        for bit in range(CELL_BITS):
            value = argument[bit] if bit < A_BITS else zero
            next_memory.append(mux(net, write, value, memory[cell * CELL_BITS + bit]))

    # Program counter: jump to the address, hold in HLT, otherwise advance modulo eight.
    incremented = [not_(net, counter[0])]
    carry_bit = counter[0]
    for index in range(1, PC_BITS):
        incremented.append(xor(net, counter[index], carry_bit))
        carry_bit = and2(net, counter[index], carry_bit)
    next_counter = [mux(net, is_jump, address[index],
                        mux(net, is_halt, counter[index], incremented[index]))
                    for index in range(PC_BITS)]
    execute = len(net.rows) - start - fetch
    return next_argument, next_memory, next_counter, fetched, fetch, execute


def build() -> tuple:
    """One clock plus the latch rows: the interpreter form, so every cycle reuses the same wires."""
    net = Netlist(STATE)
    zero = net.zero()
    memory = [A_BITS + cell * CELL_BITS + bit for cell in range(CELLS) for bit in range(CELL_BITS)]
    counter = list(range(A_BITS + MEMORY_BITS, STATE))
    argument, memory, counter, fetched, fetch, execute = phase(
        net, list(range(A_BITS)), memory, counter, zero)
    for wire in argument + memory + counter:
        net.gate([(wire, 1)], 1)
    return net, {"fetch": fetch, "execute": execute, "fetched": fetched,
                 "opcodes": [fetched[3], fetched[4], fetched[5]],
                 "counter": list(counter)}


def initial(values: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(values.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, index] = (values >> index) & 1
    for cell, value in enumerate(program()):
        for bit in range(CELL_BITS):
            state[:, A_BITS + cell * CELL_BITS + bit] = (value >> bit) & 1
    return state


def trace(matrix: torch.Tensor, state: torch.Tensor, clocks: int = CLOCKS) -> list:
    """Every cycle's wires, so an instruction a run executed can be read back after the fact."""
    gates, _ = matrix.shape
    first = STATE + len(CONSTANTS)
    history = []
    for _ in range(clocks):
        wires = evaluate(matrix, STATE, state)
        history.append(wires)
        state = (wires[:, first + gates - STATE:] >= 0.5).to(torch.int64)
    return history


def field(state: torch.Tensor, start: int, width: int) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(width):
        total = total | (state[:, start + index] << index)
    return total


def expected_classes() -> list:
    """The instruction the jump lands on, worked out in Python rather than by the tensor."""
    return [(((value + CONSTANT) & 0x1F) >> 3) for value in range(1 << A_BITS)]


def main() -> int:
    net, where = build()
    matrix = net.matrix()
    entries = int(matrix.numel())
    values = torch.arange(1 << A_BITS)
    state = initial(values)
    history = trace(matrix, state)
    final = (history[-1][:, history[-1].shape[1] - STATE:] >= 0.5).to(torch.int64)

    # The class executed at clock 4 is the opcode the fetch read; one clock of rows means the same
    # wires report it on every cycle.
    reference_classes = bits_to_int(history[3], where["opcodes"])
    expected = torch.tensor(expected_classes(), dtype=torch.int64)
    assert torch.equal(reference_classes, expected), "the reference must run what the arithmetic says"
    mix = {NAMES[op]: int((expected == op).sum()) for op in (ADD, XOR_OP, STORE, JUMP, HALT)}
    assert mix == {"ADD": 8, "XOR": 8, "ST": 8, "JMP": 8, "HLT": 0}, mix
    written = field(final, A_BITS + TARGET * CELL_BITS, CELL_BITS)
    assert torch.equal(written, (values + CONSTANT) % 32), "the store must write the program word"
    print(f"machine: {len(net.rows)} rows ({where['fetch']} fetch, {where['execute']} execute, "
          f"{STATE} latch), {STATE} state bits, {entries:,} entries, {entries * 4:,} B")
    print(f"  instruction chosen at cell 7: {mix}")

    reference_a = field(final, 0, A_BITS)
    reference_pc = field(final, A_BITS + MEMORY_BITS, PC_BITS)

    def surfaces(wires: list) -> dict:
        """Three surfaces: the instruction executed at clock 4, the end state, the program word."""
        last = (wires[-1][:, wires[-1].shape[1] - STATE:] >= 0.5).to(torch.int64)
        return {
            "instructions": int((bits_to_int(wires[3], where["opcodes"])
                                 == reference_classes).sum()),
            "state": int(((field(last, 0, A_BITS) == reference_a)
                          & (field(last, A_BITS + MEMORY_BITS, PC_BITS) == reference_pc)).sum()),
            "program": int((field(last, A_BITS + TARGET * CELL_BITS, CELL_BITS) == written).sum()),
        }

    reference = surfaces(history)
    assert reference == {"instructions": 32, "state": 32, "program": 32}, reference

    encoders: list = []
    settings = (
        ("lossless", {}),
        ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
        ("ternary", {"threshold": 0.0}),
        ("codebook", {"layer_codebook_sizes": {"gates": 2}}),
        ("sparse", {"sparsity": 0.99}),
    )
    with tempfile.TemporaryDirectory() as scratch_dir:
        folder = Path(scratch_dir)
        for mode, options in settings:
            decoded, size = encode({"gates": matrix}, mode, options, folder)
            exact = torch.equal(decoded["gates"], matrix)
            got = surfaces(trace(decoded["gates"], state))
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "instructions": got["instructions"],
                "state": got["state"],
                "program": got["program"],
                "inputs": int(values.numel()),
            })
            row = encoders[-1]
            print(f"  {mode:<9} {json.dumps(options):<42}{size:>8,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  instruction {row['instructions']:>3}/32  "
                  f"state {row['state']:>3}/32  program {row['program']:>3}/32")

    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_jump.pt")
    payload = {
        "task": "one program with a jump and a store that writes the instruction the jump lands "
                "on, so the operand picks which of four instructions runs",
        "machine": {
            "name": "six-bit cells, five opcodes, a jump and a self-written instruction",
            "instruction_set": {"000": "ADD k", "001": "XOR k", "010": "ST k", "011": "JMP k",
                                "100": "HLT"},
            "registers": {"A": A_BITS, "PC": PC_BITS, "memory": MEMORY_BITS},
            "cells": CELLS,
            "cell_bits": CELL_BITS,
            "state_bits": STATE,
            "gates": len(net.rows),
            "constant_rows": 1,
            "fetch_gates": where["fetch"],
            "execute_gates": where["execute"],
            "latch_gates": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "connections": int((matrix != 0).sum()),
            "clocks": CLOCKS,
            "skipped_cells": [3, 4, 5],
        },
        "program": {
            "cells": program(),
            "disassembly": ["ADD 6", "ST 7", "JMP 7", "never runs", "never runs", "never runs",
                            "5 (constant)", "written at clock 2"],
            "effect": "the instruction at cell 7 is (v + 5) >> 3: ADD, XOR, ST or JMP",
            "chosen_at_clock": 4,
        },
        "reference": {
            "inputs": int(values.numel()),
            "basis": "every 5-bit input",
            "instructions": reference["instructions"],
            "state": reference["state"],
            "program": reference["program"],
            "classes": mix,
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock", "the latch rule", "the initial state"],
            "weights": ["the fetch", "the decode", "the datapath", "the store", "the jump",
                        "the program counter"],
            "data": ["the program", "the constant in cell 6", "the operand",
                     "the instruction the operand writes"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_jump.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "gate_jump.js").write_text(
        "window.BAT_GATE_JUMP = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_jump.json'} and tmp/gate_jump.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
