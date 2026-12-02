#!/usr/bin/env python3
"""A program whose running time is the operand: one conditional branch, and a stop the state decides.

§5.87 gave the machine a jump, but the jump was unconditional and the counter still wrapped at eight,
so the operand could choose which instruction ran and never whether one ran. Add a sixth opcode,
`JZ k` — jump only when A is zero — and a program can loop until the data says stop:

    cell 0   ADD 6      A -= 1, with 31 (−1 mod 32) in cell 6
    cell 1   JZ 4       if A == 0, jump to the halt
    cell 2   JMP 0      otherwise round again
    cell 4   HLT

Every input v counts down from v and stops after v decrements, so the loop runs 3v clocks for
v ≥ 1 and 96 for v = 0, which wraps to 31 and takes a full lap. The number of clocks is not in the
code: the interpreter only decides when to give up. A machine is halted when its state stops
changing — HLT holds A, the cells and the counter at once — so the tensor itself reports the stop,
and a cap exists only to bound an archive that never stops.

That is the measurement: how many of the 32 inputs halt at all, how many halt on the reference clock,
and how much time the 32 of them spend. A lossy archive that loops forever is a different kind of
failure from every earlier one in this series.

Writes tmp/gate_loop.pt and docs/data/gate_loop.json (with a .js twin).

Usage:
    python scripts/gate_loop.py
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

from gate_jump import (  # noqa: E402
    A_BITS, ADD, CELL_BITS, CELLS, HALT, JUMP, MEMORY_BITS, PC_BITS, STATE,
    and2, instruction, mux, not_, read, selectors,
)
from gate_netlist import (  # noqa: E402
    CONSTANTS, Netlist, encode, full_adder, xor,
)

DATA = ROOT / "docs" / "data"
JZ = 0b101
CONSTANT_CELL, MINUS_ONE, HALT_CELL = 6, 31, 4
CAP = 192


def program() -> list:
    cells = [instruction(ADD, 0)] * CELLS
    cells[0] = instruction(ADD, CONSTANT_CELL)
    cells[1] = instruction(JZ, HALT_CELL)
    cells[2] = instruction(JUMP, 0)
    cells[HALT_CELL] = instruction(HALT, 0)
    cells[CONSTANT_CELL] = MINUS_ONE
    return cells


def phase(net: Netlist, argument: list, memory: list, counter: list, zero) -> tuple:
    """One clock from a state given as wire ids to the next state as wire ids."""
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
    # `sum(−A) ≥ 0` is true exactly when every bit of A is zero: one gate, no comparison needed.
    is_zero = net.gate([(wire, -1) for wire in argument], 0)
    is_jz = and2(net, high, and2(net, not_(net, middle), low))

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

    # Store: A is five bits, so the top bit of a written cell is the zero wire.
    next_memory = []
    for cell in range(CELLS):
        write = and2(net, is_store, chosen[cell])
        for bit in range(CELL_BITS):
            value = argument[bit] if bit < A_BITS else zero
            next_memory.append(mux(net, write, value, memory[cell * CELL_BITS + bit]))

    # Program counter: JMP always, JZ when A is zero, HLT holds, anything else advances.
    incremented = [not_(net, counter[0])]
    carry_bit = counter[0]
    for index in range(1, PC_BITS):
        incremented.append(xor(net, counter[index], carry_bit))
        carry_bit = and2(net, counter[index], carry_bit)
    taken = [mux(net, is_zero, address[index], incremented[index]) for index in range(PC_BITS)]
    next_counter = [mux(net, is_jump, address[index],
                        mux(net, is_jz, taken[index],
                            mux(net, is_halt, counter[index], incremented[index])))
                    for index in range(PC_BITS)]
    execute = len(net.rows) - start - fetch
    return next_argument, next_memory, next_counter, fetched, fetch, execute


def build() -> tuple:
    net = Netlist(STATE)
    zero = net.zero()
    memory = [A_BITS + cell * CELL_BITS + bit for cell in range(CELLS) for bit in range(CELL_BITS)]
    counter = list(range(A_BITS + MEMORY_BITS, STATE))
    argument, memory, counter, fetched, fetch, execute = phase(
        net, list(range(A_BITS)), memory, counter, zero)
    for wire in argument + memory + counter:
        net.gate([(wire, 1)], 1)
    return net, {"fetch": fetch, "execute": execute, "fetched": fetched}


def initial(values: torch.Tensor) -> torch.Tensor:
    state = torch.zeros(values.shape[0], STATE, dtype=torch.int64)
    for index in range(A_BITS):
        state[:, index] = (values >> index) & 1
    for cell, value in enumerate(program()):
        for bit in range(CELL_BITS):
            state[:, A_BITS + cell * CELL_BITS + bit] = (value >> bit) & 1
    return state


def stepper(matrix: torch.Tensor):
    """One gate row as (indices, weights), hoisted out of the clock loop."""
    rows = []
    for row in matrix:
        index = row.nonzero().reshape(-1)
        rows.append((index, row[index]))
    return rows, matrix.shape[1]


def run(matrix: torch.Tensor, state: torch.Tensor, cap: int = CAP) -> dict:
    """Clock until every input stops changing, or the cap is reached.

    A machine halts when its state is unchanged: HLT holds the accumulator, the cells and the
    counter at once, and nothing else does.
    """
    rows, width = stepper(matrix)
    first = STATE + len(CONSTANTS)
    spent = torch.zeros(state.shape[0], dtype=torch.int64)
    stopped = torch.zeros(state.shape[0], dtype=torch.bool)
    for step in range(1, cap + 1):
        wires = torch.zeros(state.shape[0], width)
        wires[:, :STATE] = state.to(torch.float32)
        for index, value in enumerate(CONSTANTS):
            wires[:, STATE + index] = value
        for gate, (index, weight) in enumerate(rows):
            wires[:, first + gate] = ((wires[:, index] * weight).sum(dim=1) >= 0).to(torch.float32)
        following = (wires[:, width - STATE:] >= 0.5).to(torch.int64)
        halted = (following == state).all(dim=1) & ~stopped
        spent = torch.where(halted, torch.full_like(spent, step), spent)
        stopped = stopped | halted
        state = following
        if bool(stopped.all()):
            break
    return {"clocks": spent, "stopped": stopped, "state": state}


def field(state: torch.Tensor, start: int, width: int) -> torch.Tensor:
    total = torch.zeros(state.shape[0], dtype=torch.int64)
    for index in range(width):
        total = total | (state[:, start + index] << index)
    return total


def expected_clocks() -> list:
    """Steps for each input, worked out in Python: 3v for v ≥ 1, a full lap for v = 0."""
    return [3 * value if value else 3 * 32 for value in range(1 << A_BITS)]


def main() -> int:
    net, where = build()
    matrix = net.matrix()
    entries = int(matrix.numel())
    values = torch.arange(1 << A_BITS)
    reference = run(matrix, initial(values))
    expected = torch.tensor(expected_clocks(), dtype=torch.int64)
    assert bool(reference["stopped"].all()), "every input must stop"
    assert torch.equal(reference["clocks"], expected), "the loop must run the clock the data says"
    halted_a = field(reference["state"], 0, A_BITS)
    assert bool((halted_a == 0).all()), "every input must stop with A = 0"
    print(f"machine: {len(net.rows)} rows ({where['fetch']} fetch, {where['execute']} execute, "
          f"{STATE} latch), {STATE} state bits, {entries:,} entries, {entries * 4:,} B")
    print(f"  clocks to halt: {int(expected.min())}..{int(expected.max())}, "
          f"{int(expected.sum()):,} in total for 32 inputs")

    def tally(result: dict) -> dict:
        """Clocks spent is the cap for an input that never stops, so it is never an undercount."""
        spent = torch.where(result["stopped"], result["clocks"],
                            torch.full_like(result["clocks"], CAP))
        return {
            "halts": int(result["stopped"].sum()),
            "clocks": int((result["stopped"] & (result["clocks"] == expected)).sum()),
            "total": int(spent.sum()),
        }

    reference_rows = tally(reference)
    assert reference_rows == {"halts": 32, "clocks": 32, "total": int(expected.sum())}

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
            row = tally(run(decoded["gates"], initial(values)))
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "halts": row["halts"],
                "clocks": row["clocks"],
                "total": row["total"],
                "inputs": int(values.numel()),
            })
            shown = encoders[-1]
            print(f"  {mode:<9} {json.dumps(options):<42}{size:>8,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  halts {shown['halts']:>3}/32  "
                  f"clocks {shown['clocks']:>3}/32  total {shown['total']:>6,}")

    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_loop.pt")
    payload = {
        "task": "a program that loops until its data says stop, clocked until its state stops "
                "changing, so the running time is measured rather than written down",
        "machine": {
            "name": "six-bit cells, six opcodes, one conditional branch",
            "instruction_set": {"000": "ADD k", "001": "XOR k", "010": "ST k", "011": "JMP k",
                                "100": "HLT", "101": "JZ k"},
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
            "cap": CAP,
            "halt_rule": "the state stops changing",
        },
        "program": {
            "cells": program(),
            "disassembly": ["ADD 6", "JZ 4", "JMP 0", "never runs", "HLT", "never runs",
                            "31 (= -1)", "never runs"],
            "effect": "A counts down from v and stops at zero: 3v clocks, or 96 for v = 0",
        },
        "reference": {
            "inputs": int(values.numel()),
            "basis": "every 5-bit input",
            "halts": reference_rows["halts"],
            "clocks": reference_rows["clocks"],
            "total": reference_rows["total"],
            "clock_min": int(expected.min()),
            "clock_max": int(expected.max()),
            "clocks_per_input": expected.tolist(),
        },
        "encoders": encoders,
        "pipeline": {
            "code": ["the clock loop", "the cap", "the initial state"],
            "weights": ["the fetch", "the decode", "the countdown", "the branch", "the halt"],
            "data": ["the program", "the constant 31", "the operand", "the trip count"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_loop.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "gate_loop.js").write_text(
        "window.BAT_GATE_LOOP = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_loop.json'} and tmp/gate_loop.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
