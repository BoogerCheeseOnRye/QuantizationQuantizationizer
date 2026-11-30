#!/usr/bin/env python3
"""Per-row codebooks inside the one big matrix.

§5.55 measured where the per-tensor field stops paying: the 52k conv net's ``fc1`` holds
50,176 of its 52,040 weight parameters, 96.4%, so there is nothing left to allocate
between tensors. The next granularity down is the row: ``fc1`` has 64 of them, each a
784-weight vector with a distribution of its own.

Nothing here ships yet — a row-grained layer is a new archive format — so the cost is
measured in payload bits, the quantity the archive itself stores: the Huffman stream, its
code lengths and the codebook, summed over rows by the same coder the codebook mode uses,
next to the single-layer payload the archive reports for the same tensor. Accuracy is
measured on the whole model, with the other three tensors decoded from their K = 16
archives, so only ``fc1``'s granularity changes between rows of the table.

Writes docs/data/row_codebook{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/row_codebook_means.json.

Usage:
    python scripts/row_codebook.py --seed 0
    python scripts/row_codebook.py --seed 1 --tag _s1 --reuse
    python scripts/row_codebook.py --means
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import (  # noqa: E402
    BITS_PER_FP32,
    ModelCompressor,
    StructuredWeightSharing,
)

DATA = ROOT / "docs" / "data"
TARGET = "fc1.weight"
LEVELS = (4, 8, 16)
BUDGETS = (1.0, 0.95, 0.9, 0.85, 0.8, 0.75)


def row_cost(row: torch.Tensor, level: int):
    """The bits a row-grained layer spends on one row at this K, and the row back."""
    sharer = StructuredWeightSharing(level)
    comp = sharer.compress_layer(row)
    bits = (
        int(comp["data"].numel()) * 8
        + int(comp["code_lengths"].numel()) * 8
        + int(comp["codebook"].numel()) * BITS_PER_FP32
    )
    codebook = torch.as_tensor(comp["codebook"]).reshape(-1)
    restored = codebook[comp["indices"].reshape(-1)].reshape(row.shape)
    return bits, restored


def error(row: torch.Tensor, restored: torch.Tensor) -> float:
    return float((row.double() - restored.double()).pow(2).mean())


def scored(state, x_test, y_test) -> float:
    model = SmallCNN()
    model.load_state_dict(state)
    return accuracy(model, x_test, y_test)


def whole_tensor(state, name: str, x_test, y_test, others_bits: dict) -> list:
    """The single-layer curve: fc1 at each K, every other tensor at its default 16."""
    rows = []
    for level in LEVELS:
        sizes = {} if level == 16 else {name: level}
        compressor = ModelCompressor(mode="codebook", codebook_size=16, layer_codebook_sizes=sizes)
        result = compressor.compress(state)
        layer_bits = int(result["report"]["layers"][name]["payload_bits"])
        decoded = compressor.decompress(result["artifact"])
        restored = {key: value.float() for key, value in decoded.items()}
        total = sum(others_bits.values()) + layer_bits
        rows.append({
            "level": level,
            "layer_payload_bits": layer_bits,
            "payload_bytes": round(total / 8, 1),
            "accuracy": round(100 * scored(restored, x_test, y_test), 2),
        })
    return rows


def walk(bits, errors) -> list:
    """Downgrade rows one move at a time, cheapest error added per byte saved first.

    A row's moves are ordered — 16 to 8 before 8 to 4 — so the walk is a greedy march
    along a 128-step curve, and every step records the layer's bits and summed error.
    """
    import heapq

    count = len(bits)
    top = len(LEVELS) - 1
    current = [top] * count
    heap: list = []

    def push(index: int) -> None:
        if current[index] > 0:
            lower = current[index] - 1
            added = errors[index][lower] - errors[index][current[index]]
            saved = bits[index][current[index]] - bits[index][lower]
            heapq.heappush(heap, (added / max(saved, 1), index, current[index], lower))

    for index in range(count):
        push(index)

    total = sum(bits[index][top] for index in range(count))
    squared = sum(errors[index][top] for index in range(count))
    steps = [{"layer_payload_bits": int(total), "mse_sum": squared,
              "rows_at": {str(LEVELS[top]): count}, "levels": list(current)}]
    while heap:
        _, index, expected, lower = heapq.heappop(heap)
        if current[index] != expected:
            continue
        total -= bits[index][expected] - bits[index][lower]
        squared += errors[index][lower] - errors[index][expected]
        current[index] = lower
        counts = {str(level): current.count(position) for position, level in enumerate(LEVELS)}
        steps.append({"layer_payload_bits": int(total), "mse_sum": squared,
                      "rows_at": counts, "levels": list(current)})
        push(index)
    return steps


def per_row(state, name: str, x_test, y_test, others_bits: dict, base: dict) -> dict:
    weight = state[name]
    count = int(weight.shape[0])
    bits = [[0] * len(LEVELS) for _ in range(count)]
    errors = [[0.0] * len(LEVELS) for _ in range(count)]
    restored = [[None] * len(LEVELS) for _ in range(count)]
    for index in range(count):
        row = weight[index: index + 1]
        for position, level in enumerate(LEVELS):
            bits[index][position], restored[index][position] = row_cost(row, level)
            errors[index][position] = error(row, restored[index][position])

    steps = walk(bits, errors)
    start = steps[0]["layer_payload_bits"]
    other = sum(others_bits.values())
    checkpoints = []
    for share in BUDGETS:
        target = share * start
        step = min(steps, key=lambda row: abs(row["layer_payload_bits"] - target))
        # Every row's accuracy is scored against the same basis as the single-codebook
        # curve: the other tensors decoded from their K = 16 archives, not their FP32
        # originals. Mixing the two would credit the rows with the kernels' precision.
        mixed = dict(base)
        mixed[name] = torch.cat([restored[index][step["levels"][index]]
                                 for index in range(count)], dim=0)
        accuracy_score = round(100 * scored(mixed, x_test, y_test), 2)
        checkpoints.append({
            "budget_share": share,
            "rows_at": step["rows_at"],
            "layer_payload_bits": int(step["layer_payload_bits"]),
            "payload_bytes": round((other + step["layer_payload_bits"]) / 8, 1),
            "accuracy": accuracy_score,
        })
    return {"steps": len(steps), "start_layer_payload_bits": int(start),
            "end_layer_payload_bits": int(steps[-1]["layer_payload_bits"]),
            "checkpoints": checkpoints}


def cache_for(tag: str) -> Path:
    return ROOT / "tmp" / f"conv_grid_state{tag}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--reuse", action="store_true", help="load the cached conv-net weights")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="row_codebook", help="data file prefix")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    cache = cache_for(args.tag)
    if args.reuse and cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        print(f"loaded trained weights from {cache}")
    else:
        torch.manual_seed(args.seed)
        model = SmallCNN()
        train(model, data, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)

    parameters = sum(value.numel() for value in state.values())
    baseline = scored(state, x_test, y_test)
    print(f"seed {args.seed}: {parameters:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    reference_compressor = ModelCompressor(mode="codebook", codebook_size=16)
    reference_result = reference_compressor.compress(state)
    reference = reference_result["report"]
    base = {name: value.float()
            for name, value in reference_compressor.decompress(
                reference_result["artifact"]).items()}
    others = {name: int(layer["payload_bits"])
              for name, layer in reference["layers"].items() if name != TARGET}
    print("other tensors at K = 16: " + ", ".join(f"{name} {bits / 8:,.0f} B"
                                                  for name, bits in others.items()))

    whole = whole_tensor(state, TARGET, x_test, y_test, others)
    for row in whole:
        row["delta_points"] = round(row["accuracy"] - baseline * 100, 2)
        print(f"  fc1 at K = {row['level']:<2} {row['payload_bytes']:>9,.1f} B payload  "
              f"{row['accuracy']:.2f}%  {row['delta_points']:+.2f}")

    rows = per_row(state, TARGET, x_test, y_test, others, base)
    for row in rows["checkpoints"]:
        row["delta_points"] = round(row["accuracy"] - baseline * 100, 2)
        print(f"  rows at {row['budget_share']:.2f} of all-16 "
              f"{row['layer_payload_bits'] / 8:>9,.1f} B layer {row['rows_at']} "
              f"{row['accuracy']:.2f}%  {row['delta_points']:+.2f}")

    payload = {
        "task": "per-row codebooks inside fc1 of the 52k conv net",
        "model": "conv",
        "seed": args.seed,
        "target": TARGET,
        "rows": int(state[TARGET].shape[0]),
        "row_weights": int(state[TARGET].shape[1]),
        "levels": list(LEVELS),
        "budgets": list(BUDGETS),
        "machine": provenance(),
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_accuracy": round(baseline * 100, 2),
        "other_payload_bits": others,
        "whole": whole,
        "per_row": rows,
        "note": ("payload bits are the Huffman stream, its code lengths and the codebook, the "
                 "same fields the archive stores; the rest of the model is decoded from its "
                 "K = 16 archive, so only fc1's granularity changes down a column"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_ROW_CODEBOOK = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(output: str) -> int:
    files = [f"{output}{tag}.json" for tag in ("", "_s1", "_s2")]
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]
    baselines = [payload["baseline_accuracy"] for payload in seeds]

    whole = []
    for position, level in enumerate(LEVELS):
        rows = [payload["whole"][position] for payload in seeds]
        whole.append({
            "level": level,
            "payload_bytes": round(sum(row["payload_bytes"] for row in rows) / 3, 1),
            "delta_points": round(sum(row["accuracy"] - base
                                      for row, base in zip(rows, baselines)) / 3, 2),
            "delta_span": round(max(row["accuracy"] - base for row, base in zip(rows, baselines))
                                - min(row["accuracy"] - base
                                      for row, base in zip(rows, baselines)), 2),
        })

    per_row = []
    for position, share in enumerate(BUDGETS):
        rows = [payload["per_row"]["checkpoints"][position] for payload in seeds]
        per_row.append({
            "budget_share": share,
            "rows_at": rows[0]["rows_at"],
            "payload_bytes": round(sum(row["payload_bytes"] for row in rows) / 3, 1),
            "delta_points": round(sum(row["accuracy"] - base
                                      for row, base in zip(rows, baselines)) / 3, 2),
            "delta_span": round(max(row["accuracy"] - base for row, base in zip(rows, baselines))
                                - min(row["accuracy"] - base
                                      for row, base in zip(rows, baselines)), 2),
        })

    payload = {
        "task": "per-row codebooks inside fc1 of the 52k conv net, means of three seeds",
        "model": "conv",
        "target": TARGET,
        "rows": seeds[0]["rows"],
        "row_weights": seeds[0]["row_weights"],
        "levels": list(LEVELS),
        "budgets": list(BUDGETS),
        "walk_steps": seeds[0]["per_row"]["steps"],
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "baselines": baselines,
        "whole": whole,
        "per_row": per_row,
    }
    (DATA / f"{output}_means.json").write_text(json.dumps(payload, indent=2) + "\n",
                                               encoding="utf-8")
    (DATA / f"{output}_means.js").write_text(
        "window.BAT_ROW_CODEBOOK_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {DATA / (output + '_means.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
