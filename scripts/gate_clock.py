#!/usr/bin/env python3
"""The clock goes into the weights: five cycles unrolled into one straight-line netlist.

§5.85's machine still needed an interpreter — a Python loop that called `evaluate` five times, a
latch rule that copied the last 48 rows back into the input array, and code that wrote the program
image into memory before the first clock. Those three were the last pieces of the machine outside
the tensor.

Here the state is a list of wires rather than an array slot, so `phase` can be called five times in
the builder instead of once per evaluation. The five copies of the circuit are chained by wire ids:

    wires    the 5 accumulator bit wires are the only input
    image    cells, program counter and the empty accumulator are constant wires built as rows
    cycles   five phases, each reading the wires the previous one produced
    output   the last 48 rows are the final A, memory and program counter, in that order

Nothing reads the state back into an array and nothing loops: `evaluate` is called once, over all 32
inputs, and the answer is a slice of its output wires. What that costs is measured here — rows,
entries, archive bytes, and the bytes each extra clock adds — and every intermediate cycle stays
readable, so a lossy archive can be asked *when* its answer went wrong.

Writes tmp/gate_clock.pt and docs/data/gate_clock.json (with a .js twin).

Usage:
    python scripts/gate_clock.py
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

from gate_memory import (  # noqa: E402
    A_BITS, CELL_BITS, CLOCKS, MEMORY_BITS, PC_BITS, SCRATCH_CELL, phase, program,
)
from gate_netlist import Netlist, bits_to_int, encode, evaluate  # noqa: E402

DATA = ROOT / "docs" / "data"
STATE = A_BITS + MEMORY_BITS + PC_BITS


def build(clocks: int = CLOCKS) -> tuple:
    """A machine with `clocks` cycles of its own clock written out as rows."""
    net = Netlist(A_BITS)
    one = net.gate([], 0)
    zero = net.zero()
    counter = [net.zero() for _ in range(PC_BITS)]
    argument = list(range(A_BITS))
    # The initial image: the program, its constant, and an empty accumulator and counter.
    memory = [one if (value >> bit) & 1 else zero
              for value in program() for bit in range(CELL_BITS)]
    answers_at: list = []
    stores_at: list = []
    for _ in range(clocks):
        argument, memory, counter, _, _ = phase(net, argument, memory, counter)
        answers_at.append(list(argument))
        stores_at.append([memory[SCRATCH_CELL * CELL_BITS + bit] for bit in range(CELL_BITS)])
    return net, {"answers_at": answers_at, "stores_at": stores_at,
                 "halt_at": list(counter), "rows_per_clock": (len(net.rows) - 5) // clocks}


def run(matrix: torch.Tensor, values: torch.Tensor, wires_of: dict) -> dict:
    """One evaluation of the whole run, then read the states it left on its wires."""
    rows = torch.stack([(values >> bit) & 1 for bit in range(A_BITS)], dim=1)
    wires = evaluate(matrix, A_BITS, rows)
    return {
        "answers": [bits_to_int(wires, ids) for ids in wires_of["answers_at"]],
        "stores": [bits_to_int(wires, ids) for ids in wires_of["stores_at"]],
        "halted": bits_to_int(wires, wires_of["halt_at"]),
        "gates_lit": int((wires[:, A_BITS + 3:] >= 0.5).sum(dim=1).float().mean().round()),
    }


def every_cycle(values: torch.Tensor) -> list:
    """A after each of the five clocks, on the good machine.

    ADD 5, then the store (A unchanged), then ADD 6: A is v + 3 for two clocks, 2v + 6 after.
    """
    return [(values + 3) % 32, (values + 3) % 32] + [(2 * values + 6) % 32] * 3


def main() -> int:
    values = torch.arange(1 << A_BITS)
    expected_store = (values + 3) % 32
    expected_cycles = every_cycle(values)

    net, where = build(CLOCKS)
    matrix = net.matrix()
    entries = int(matrix.numel())
    connections = int((matrix != 0).sum())
    reference = run(matrix, values, where)
    for index, (answers, wanted) in enumerate(zip(reference["answers"], expected_cycles)):
        assert torch.equal(answers, wanted), f"cycle {index + 1} reads the wrong accumulator"
    assert torch.equal(reference["stores"][-1], expected_store), "cell 6 must hold A + 3"
    assert bool((reference["halted"] == 3).all()), "every input must end halted"
    print(f"unrolled: {len(net.rows)} rows ({where['rows_per_clock']} per clock), "
          f"{STATE} output wires, {entries:,} entries, {entries * 4:,} B, "
          f"{connections:,} connections")

    # What the weight of one clock costs: build the same machine with one cycle.
    single, _ = build(1)
    single_entries = int(single.matrix().numel())

    encoders: list = []
    settings = (
        ("lossless", {}),
        ("codebook", {"layer_codebook_sizes": {"gates": 3}}),
        ("ternary", {"threshold": 0.0}),
        ("codebook", {"layer_codebook_sizes": {"gates": 2}}),
        ("sparse", {"sparsity": 0.99}),
    )
    single_bytes: dict = {}
    with tempfile.TemporaryDirectory() as scratch_dir:
        folder = Path(scratch_dir)
        for mode, options in settings:
            _, size_one = encode({"gates": single.matrix()}, mode, options, folder)
            single_bytes[mode + json.dumps(options)] = size_one
            decoded, size = encode({"gates": matrix}, mode, options, folder)
            exact = torch.equal(decoded["gates"], matrix)
            got = run(decoded["gates"], values, where)
            answers = [int((value == wanted).sum())
                       for value, wanted in zip(got["answers"], expected_cycles)]
            stores = int((got["stores"][-1] == expected_store).sum())
            halted = int((got["halted"] == 3).sum())
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "bytes_one_clock": size_one,
                "bytes_per_clock": round((size - size_one) / (CLOCKS - 1)),
                "ratio": round(entries * 4 / size, 2),
                "weights_exact": bool(exact),
                "answers": answers,
                "answers_final": answers[-1],
                "stores": stores,
                "halted": halted,
                "inputs": int(values.numel()),
                "gates_lit": got["gates_lit"],
            })
            row = encoders[-1]
            print(f"  {mode:<9} {json.dumps(options):<42}{size:>9,} B  weights "
                  f"{'exact' if exact else 'moved':<5}  answers {answers}  stores {stores:>3}"
                  f"  halted {halted:>3}  clocks {row['bytes_per_clock']:>6,} B each")

    torch.save({"gates": matrix}, ROOT / "tmp" / "gate_clock.pt")
    interpreter = json.loads((DATA / "gate_memory.json").read_text(encoding="utf-8"))["machine"]
    payload = {
        "task": "one tensor holding five cycles of a machine, with the clock unrolled into rows",
        "machine": {
            "name": "§5.85's machine, its clock written out five times",
            "clocks": CLOCKS,
            "rows": len(net.rows),
            "rows_per_clock": where["rows_per_clock"],
            "constant_rows": 5,
            "state_bits": STATE,
            "entries": entries,
            "fp32_bytes": entries * 4,
            "connections": connections,
            "zero_fraction": round(1.0 - connections / entries, 6),
            "rows_one_clock": len(single.rows),
            "entries_one_clock": single_entries,
            "evaluations": 1,
        },
        "program": {
            "cells": program(),
            "disassembly": ["ADD 5", "ST 6", "ADD 6", "HLT", "-", "3 (constant)", "-", "-"],
            "effect": "A = 2A + 6 mod 32, and cell 6 ends holding A + 3",
        },
        "reference": {
            "inputs": int(values.numel()),
            "basis": "every 5-bit input",
            "answers_per_clock": [int((answers == wanted).sum())
                                  for answers, wanted in zip(reference["answers"],
                                                             expected_cycles)],
            "stores": int((reference["stores"][-1] == expected_store).sum()),
            "halted": int((reference["halted"] == 3).sum()),
        },
        "encoders": encoders,
        "comparison": {
            "interpreter_rows": interpreter["gates"],
            "interpreter_bytes": [row["bytes"] for row in
                                  json.loads((DATA / "gate_memory.json")
                                             .read_text(encoding="utf-8"))["encoders"]
                                  if row["mode"] == "ternary"][0],
            "unrolled_rows": len(net.rows),
            "unrolled_bytes": [row["bytes"] for row in encoders if row["mode"] == "ternary"][0],
            "clocks": CLOCKS,
        },
        "pipeline": {
            "code": ["the input encoding", "the output slice"],
            "weights": ["the fetch", "the datapath", "the store", "the program counter",
                        "the latch", "the clock", "the initial image"],
            "data": ["the program", "the constant in cell 5", "the operand"],
        },
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "gate_clock.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "gate_clock.js").write_text(
        "window.BAT_GATE_CLOCK = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'gate_clock.json'} and tmp/gate_clock.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
