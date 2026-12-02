#!/usr/bin/env python3
"""What the sparse position loop cost, before and after vectorising it.

Sparse archives store gaps, with 255 acting as a chunk marker, and turning those symbols
back into absolute positions used to be a Python loop over every symbol. This probe times
the cumsum that replaced it against the loop, on real archives, and checks the two agree
on a battery of synthetic streams including long 255 runs.

Writes docs/data/sparse_positions.json (and a .js twin).

Usage:
    python scripts/sparse_positions.py [--tag NAME]

On a second machine pass --tag: the default name is what the published section
quotes.
    python scripts/sparse_positions.py --tag e200ha     # writes sparse_positions_e200ha.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import weight_sharing  # noqa: E402
from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
REPEATS = 5
MODES = {"sparse 0.9": dict(mode="sparse", sparsity=0.9),
         "sparse 0.95": dict(mode="sparse", sparsity=0.95)}


def output_name(tag: str | None) -> str:
    """Reference filename without a tag; ``<name>_<tag>`` on another machine."""
    return f"sparse_positions_{tag}" if tag else "sparse_positions"


def loop_positions(symbols) -> np.ndarray:
    """The Python walk the cumsum replaced; kept as the reference answer."""
    positions = []
    position = 0
    pending = 0
    for symbol in np.asarray(symbols, dtype=np.int64).reshape(-1).tolist():
        if symbol == 255:
            pending += 255
            continue
        position += pending + int(symbol)
        pending = 0
        positions.append(position)
    return np.asarray(positions, dtype=np.int64)


def best_seconds(fn):
    fn()
    times = []
    result = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def check_equivalence() -> int:
    """Both implementations have to agree on adversarial streams, not just real ones."""
    rng = np.random.default_rng(0)
    cases = [np.zeros(0), np.array([255]), np.array([0]), np.full(6, 255),
             np.array([255, 255, 3]), np.array([0, 255, 255, 255, 1])]
    for _ in range(40):
        size = int(rng.integers(1, 400))
        symbols = rng.integers(0, 256, size=size).astype(np.uint8)
        symbols[rng.random(size) < 0.6] = 255
        cases.append(symbols)
    for case in cases:
        expected = loop_positions(case)
        got = weight_sharing._positions_from_symbols(case)
        assert np.array_equal(expected, got), f"positions differ on {case[:12]}"
    return len(cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="suffix the output with this name (no leading underscore); "
                             "leaves the reference sparse_positions.json untouched")
    args = parser.parse_args()
    name = output_name(args.tag)
    cases = check_equivalence()
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)

    models = []
    for label, build in (("§5.48 conv net", SmallCNN), ("conv-dominant", ConvHeavy)):
        torch.manual_seed(0)
        model = build()
        train(model, data, 3)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        weights = sum(value.numel() for value in state.values())
        print(f"{label}: {weights:,} weights")
        entry = {"model": label, "parameters": int(weights), "modes": []}
        for mode, kwargs in MODES.items():
            compressor = ModelCompressor(**kwargs)
            artifact = compressor.compress(state)["artifact"]
            vector_seconds, vector_state = best_seconds(lambda: compressor.decompress(artifact))
            original = weight_sharing._positions_from_symbols
            weight_sharing._positions_from_symbols = loop_positions
            try:
                loop_seconds, loop_state = best_seconds(lambda: compressor.decompress(artifact))
            finally:
                weight_sharing._positions_from_symbols = original
            assert all(torch.equal(vector_state[n], loop_state[n]) for n in vector_state), mode

            symbols = 0
            symbol_loop = symbol_vector = 0.0
            for layer in artifact["layers"].values():
                if layer.get("kind") != "sparse":
                    continue
                coder = weight_sharing.HuffmanCoder(np.asarray(layer["code_lengths"]))
                stream = coder.decode(np.asarray(layer["data"]), int(layer["nbits"]),
                                      int(layer["position_symbols"]))
                symbols += int(stream.size)
                symbol_loop += best_seconds(lambda: loop_positions(stream))[0]
                symbol_vector += best_seconds(
                    lambda: weight_sharing._positions_from_symbols(stream))[0]

            row = {
                "mode": mode,
                "positions": int(symbols),
                "loop_ms": round(symbol_loop * 1e3, 2),
                "vector_ms": round(symbol_vector * 1e3, 2),
                "positions_speedup": round(symbol_loop / symbol_vector, 2),
                "decompress_loop_ms": round(loop_seconds * 1e3, 2),
                "decompress_vector_ms": round(vector_seconds * 1e3, 2),
                "decompress_speedup": round(loop_seconds / vector_seconds, 2),
                "weights_per_second": int(weights / vector_seconds),
            }
            entry["modes"].append(row)
            print(f"   {mode:<11} {row['positions']:>7,} gaps  positions {row['loop_ms']:>6} -> "
                  f"{row['vector_ms']:>5} ms ({row['positions_speedup']:>6}x)  "
                  f"decompress {row['decompress_loop_ms']:>6.2f} -> {row['decompress_vector_ms']:>5.2f} ms "
                  f"({row['decompress_speedup']}x)")
        models.append(entry)

    payload = {
        "task": "sparse position reconstruction: Python walk against a cumulative sum",
        "machine": provenance(),
        "note": "min of five repeats; both implementations are asserted to return identical "
                "tensors on the archives and identical positions on synthetic 255-heavy streams",
        "equivalence_cases": cases,
        "models": models,
    }
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    global_name = "BAT_SPARSE_POSITIONS" + (f"_{args.tag.upper().replace('-', '_')}" if args.tag else "")
    (DATA / f"{name}.js").write_text(
        f"window.{global_name} = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")


if __name__ == "__main__":
    main()
