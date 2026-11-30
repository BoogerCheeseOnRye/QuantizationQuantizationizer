#!/usr/bin/env python3
"""One tensor, one memory: the program and its data in the same eight cells.

§5.82 loaded a program into eight registers, but those registers were only read: the tensor was an
interpreter with no memory of its own. Here the eight cells are memory. The program counter
indexes them, so the instruction stream is fetched from the same array the instructions can write
to, and a store that lands on a cell the program counter has not reached yet changes what runs.

    memory   8 cells of 5 bits: 2 opcode bits, 3 address bits
    registers   A 5 bits, PC 3 bits
    fetch      instruction = memory[PC]
    execute    ADD k: A += memory[k]   XOR k: A ^= memory[k]
               ST k:  memory[k] = A    HLT:   hold
               PC += 1 (mod 8) unless halted

The demonstration program is four instructions and four data cells in one array:
`ADD 5; ST 6; ADD 6; HLT`, with cell 5 holding the constant 3. It reads a constant out of memory,
writes the accumulator back into memory and then reads back what it wrote, so the answer depends on
the store having happened: A = 2A + 6 mod 32, and cell 6 ends holding A + 3. Everything is one
tensor of weights in {−1, 0, +1}, and the interpreter is still a clock plus a latch rule.

The measurement that matters here is that a lossy archive can corrupt memory rather than a value: a
wrong cell is read back by a later instruction, so the damage circulates between the store and the
datapath in a way §5.80's registers could not. The table counts both.

Writes tmp/gate_memory.pt and docs/data/gate_memory.json (with a .js twin).

Usage:
    python scripts/gate_memory.py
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
CELLS, CELL_BITS = 8, 5
A_BITS, PC_BITS = 5, 3
MEMORY_BITS = CELLS * CELL_BITS
STATE = A_BITS + MEMORY_BITS + PC_BITS
CLOCKS = 5
ADD, XOR_OP, STORE, HALT = 0b00, 0b01, 0b10, 0b11
CONSTANT_CELL, SCRATCH_CELL, CONSTANT = 5, 6, 3


def and2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 2)


def or2(net: Netlist, a, b):
    return net.gate([(a, 1), (b, 1)], 1)


def not_(net: Netlist, a):
    return net.gate([(a, -1)], 0)


def mux(net: Netlist, select, when_one, when_zero):
    return or2(net, and2(net, select, when_one), and2(net, not_(net, select), when_zero))


def selectors(net: Netlist, index_bits: list) -> list:
    """One wire per cell: is the index this constant?

    With +1 on the bits that should be set and −1 on the bits that should be clear, the sum can
    reach the number of set bits only when every bit matches, so the threshold is the popcount.
    """
    wires = []
    width = len(index_bits)
    for cell in range(CELLS):
        terms = [(index_bits[bit], 1 if (cell >> bit) & 1 else -1) for bit in range(width)]
        wires.append(net.gate(terms, bin(cell).count("1")))
    return wires


def read(net: Netlist, chosen: list, memory: list, bit: int):
    terms = [and2(net, chosen[cell], memory[cell * CELL_BITS + bit]) for cell in range(CELLS)]
    half = [or2(net, terms[index], terms[index + 1]) for index in range(0, CELLS, 2)]
    quarters = [or2(net, half[index], half[index + 1]) for index in range(0, len(half), 2)]
    return or2(net, quarters[0], quarters[1])


def instruction(opcode: int, address: int) -> int:
    return (opcode << 3) | address


def program() -> list:
    """Four instructions in cells 0..3 and four data cells, in one array."""
    cells = [0] * CELLS
    cells[0] = instruction(ADD, CONSTANT_CELL)
    cells[1] = instruction(STORE, SCRATCH_CELL)
    cells[2] = instruction(ADD, SCRATCH_CELL)
    cells[3] = instruction(HALT, 0)
    cells[CONSTANT_CELL] = CONSTANT
    return cells


def phase(net: Netlist, argument: list, memory: list, counter: list) -> tuple:
    """One clock, from a state given as wire ids to the next state as wire ids.

    Nothing here reads or writes an array: the state is a list of wires, so the same body builds a
    clock the interpreter runs in a loop (§5.85) and a clock that is unrolled into rows (§5.86).
    """
    start = len(net.rows)

    # Fetch the instruction, then read the cell it addresses.
    fetched = [read(net, selectors(net, counter), memory, bit) for bit in range(CELL_BITS)]
    address = fetched[:3]
    op_high, op_low = fetched[4], fetched[3]
    is_add = and2(net, not_(net, op_high), not_(net, op_low))
    is_xor = and2(net, not_(net, op_high), op_low)
    is_store = and2(net, op_high, not_(net, op_low))
    is_halt = and2(net, op_high, op_low)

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
    xors = [xor(net, argument[bit], operand[bit]) for bit in range(A_BITS)]
    next_argument = []
    for bit in range(A_BITS):
        combined = mux(net, is_add, sums[bit], argument[bit])
        next_argument.append(mux(net, is_xor, xors[bit], combined))

    # Store: every cell keeps its value unless the instruction writes it.
    next_memory = []
    for cell in range(CELLS):
        write = and2(net, is_store, chosen[cell])
        for bit in range(CELL_BITS):
            next_memory.append(mux(net, write, argument[bit], memory[cell * CELL_BITS + bit]))

    # Program counter: advance modulo eight, and hold when halted.
    incremented = [not_(net, counter[0])]
    carry_bit = counter[0]
    for index in range(1, PC_BITS):
        incremented.append(xor(net, counter[index], carry_bit))
        carry_bit = and2(net, counter[index], carry_bit)
    next_counter = [mux(net, is_halt, counter[index], incremented[index])
                    for index in range(PC_BITS)]
    return next_argument, next_memory, next_counter, fetch, len(net.rows) - start - fetch


def build() -> tuple:
    net = Netlist(STATE)
    memory = [A_BITS + cell * CELL_BITS + bit for cell in range(CELLS) for bit in range(CELL_BITS)]
    counter = list(range(A_BITS + MEMORY_BITS, STATE))
    next_argument, next_memory, next_counter, fetch, execute = phase(
        net, list(range(A_BITS)), memory, counter)

    # Latch rows last, in register order: A, memory, PC.
    for wire in next_argument + next_memory + next_counter:
        net.gate([(wire, 1)], 1)
    return net, {"fetch": fetch, "execute": execute}


def initial(values: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(values.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, index] = (values >> index) & 1
    for cell, value in enumerate(program()):
        for bit in range(CELL_BITS):
            state[:, A_BITS + cell * CELL_BITS + bit] = (value >> bit) & 1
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


def field(state: torch.Tensor, start: int, width: int) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(width):
        total = total | (state[:, start + index] << index)
    return total


def main() -> int:
    net, stages = build()
    matrix = net.matrix()
    values = torch.arange(1 << A_BITS)
    state = initial(values)
    reference = clock(matrix, state)
    answer = field(reference[-1], 0, A_BITS)
    scratch = field(reference[-1], A_BITS + SCRATCH_CELL * CELL_BITS, CELL_BITS)
    halted = field(reference[-1], A_BITS + MEMORY_BITS, PC_BITS) == 3
    assert torch.equal(answer, (2 * values + 6) % 32), "the reference must compute 2A + 6"
    assert torch.equal(scratch, (values + 3) % 32), "the store must be visible afterwards"
    assert bool(halted.all()), "every input must reach HLT"
    entries = int(matrix.numel())
    print(f"machine: {len(net.rows)} rows ({stages['fetch']} fetch, {stages['execute']} "
          f"execute, {STATE} latch), {STATE} state bits, {entries:,} entries, "
          f"{entries * 4:,} B")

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
            final = clock(decoded["gates"], state)[-1]
            answers = int((field(final, 0, A_BITS) == (2 * values + 6) % 32).sum())
            stores = int((field(final, A_BITS + SCRATCH_CELL * CELL_BITS, CELL_BITS)
                          == (values + 3) % 32).sum())
            stopped = int((field(final, A_BITS + MEMORY_BITS, PC_BITS) == 3).sum())
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "answers": answers,
                "stores": stores,
                "halted": stopped,
                "inputs": int(values.numel()),
            })
            row = encoders[-1]
            print(f"  {mode:<9} {json.dumps(options):<42}{size:>8,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  answers {row['answers']:>3}/32  "
                  f"stores {row['stores']:>3}/32  halted {row['halted']:>3}")

    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_memory.pt")
    payload = {
        "task": "one tensor holding a machine with memory: the program and its data in eight "
                "cells, fetched, executed and written back",
        "machine": {
            "name": "five-bit accumulator with an eight-cell store",
            "instruction_set": {"00": "ADD k", "01": "XOR k", "10": "ST k", "11": "HLT"},
            "registers": {"A": A_BITS, "PC": PC_BITS, "memory": MEMORY_BITS},
            "cells": CELLS,
            "cell_bits": CELL_BITS,
            "state_bits": STATE,
            "gates": len(net.rows),
            "fetch_gates": stages["fetch"],
            "execute_gates": stages["execute"],
            "latch_gates": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "connections": int((matrix != 0).sum()),
            "clocks": CLOCKS,
            "latch_rule": "the last state_bits gate rows are the register file, in order",
        },
        "program": {
            "cells": program(),
            "disassembly": ["ADD 5", "ST 6", "ADD 6", "HLT", "-", "3 (constant)", "-", "-"],
            "effect": "A = 2A + 6 mod 32, and cell 6 ends holding A + 3",
        },
        "reference": {
            "inputs": int(values.numel()),
            "basis": "every 5-bit input",
            "answers": int((answer == (2 * values + 6) % 32).sum()),
            "stores": int((scratch == (values + 3) % 32).sum()),
            "halted": int(halted.sum()),
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock", "the latch rule", "the initial state"],
            "weights": ["the fetch", "the datapath", "the store", "the program counter"],
            "data": ["the program", "the constant in cell 5", "the operand"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_memory.json").write_text(json.dumps(payload, indent=2) + "\n",
                                           encoding="utf-8")
    (DATA / "gate_memory.js").write_text(
        "window.BAT_GATE_MEMORY = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_memory.json'} and tmp/gate_memory.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
