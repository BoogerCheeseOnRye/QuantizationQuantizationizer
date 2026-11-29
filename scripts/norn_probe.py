#!/usr/bin/env python3
"""A Norn-sized learner: 5,000 synapses, online, with Grand's three mechanisms.

§5.40 measured Creatures' *storage* layout. The other half of that design was that the brain
learned while the creature lived, at 30 Hz, on a machine with no floating-point unit worth
the name — and Grand's account of it is three mechanisms: reinforcement (a synapse that helps
gets stronger), atrophy (one that does not is dropped), and migration (a dropped synapse is
reborn somewhere it can help). That is a sparse *support* that moves during a lifetime, which
is exactly what §5.39 found a transformer could not do with a level constraint.

So this probe rebuilds the smallest version of it and asks two questions this paper's format
cares about:

1. What does a 5,000-synapse online learner actually score, and how does that scale with the
   synapse budget? The reference is the dense perceptron on the same task.
2. Does a brain that learns become more or less compressible? A fixed support with strengths
   quantised to one byte is a constant size by construction, so the only variable is the
   entropy of the strengths themselves: random strengths are incompressible, and if learning
   produces structure the byte stream should shrink.

Everything is numpy, one pass over MNIST per epoch, no autograd.

Writes docs/data/norn.json (and a .js twin).

Usage:
    python scripts/norn_probe.py --epochs 5
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import dataset  # noqa: E402
from weight_sharing import HuffmanCoder  # noqa: E402

OUT = ROOT / "docs" / "data"


class Norn:
    """Fixed-budget sparse learner: one synapse is an (input, class, strength) triple."""

    def __init__(self, features: int, classes: int, synapses: int, seed: int = 0,
                 migrate: bool = True):
        self.features = features
        self.classes = classes
        self.per_class = synapses // classes
        self.migrate = migrate
        rng = np.random.default_rng(seed)
        self.index = rng.integers(0, features, size=(classes, self.per_class))
        self.weight = np.zeros((classes, self.per_class), dtype=np.float64)
        self.usage = np.zeros((classes, self.per_class), dtype=np.float64)

    def scores(self, x: np.ndarray) -> np.ndarray:
        # x: (batch, features) -> (batch, classes)
        picked = x[:, self.index]                       # (batch, classes, per_class)
        return np.einsum("bcp,cp->bc", picked, self.weight)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.scores(x).argmax(axis=1)

    def learn(self, x: np.ndarray, y: np.ndarray, lr: float = 0.05) -> None:
        """Reward the true class, punish the winner. One sample at a time, as in 1996."""
        for row, label in zip(x, y):
            guess = int(np.argmax(self.scores(row[None, :])[0]))
            if guess == label:
                continue
            self.weight[label] += lr * row[self.index[label]]
            self.weight[guess] -= lr * row[self.index[guess]]
            self.usage[label] += 1.0
            self.usage[guess] += 1.0

    def atrophy_and_migrate(self, x: np.ndarray, y: np.ndarray, fraction: float = 0.05) -> int:
        """Drop the least-used synapses and rebirth them where the input still correlates."""
        if not self.migrate:
            return 0
        drop = max(1, int(self.per_class * fraction))
        moved = 0
        for cls in range(self.classes):
            dead = np.argsort(self.usage[cls])[:drop]
            rows = x[y == cls]
            if rows.size == 0:
                continue
            correlation = np.abs(rows.mean(axis=0))
            live = np.setdiff1d(np.arange(self.features), self.index[cls])
            if live.size == 0:
                continue
            count = min(len(dead), live.size)
            dead = dead[:count]
            born = live[np.argsort(correlation[live])[-count:]]
            self.index[cls, dead] = born
            self.weight[cls, dead] = 0.0
            moved += count
        self.usage[:] = 0.0
        return moved


def quantise(weight: np.ndarray) -> np.ndarray:
    """One byte per synapse, exactly the 1996 int8 the storage probe priced."""
    scale = np.abs(weight).max() or 1.0
    return np.clip(np.round(weight / scale * 127.0), -127, 127).astype(np.int8)


def entropy_bits(values: np.ndarray) -> float:
    """Shannon entropy of a byte stream, in bits per symbol — the floor a coder can reach."""
    counts = np.bincount(values, minlength=256).astype(np.float64)
    probs = counts[counts > 0] / values.size
    return float(-(probs * np.log2(probs)).sum())


def index_bytes(index: np.ndarray, features: int) -> Dict[str, float]:
    """Cost of the support itself, unsorted and sorted.

    Unsorted, the addresses look random. Sorted within each class, the same addresses become
    small deltas with many repeats, which is the one layout change a 1996 string table would
    have made for free — and it is the thing §5.41 initially missed.
    """
    values = index.reshape(-1).astype(np.int64)
    coder = HuffmanCoder.from_symbols(values, features)
    bits = coder.encoded_bits(values)

    deltas = np.sort(index, axis=1)
    deltas = np.diff(deltas, axis=1)
    # one leading absolute address per class, then non-negative deltas
    delta_symbols = np.concatenate([deltas.reshape(-1).astype(np.int64),
                                    np.zeros(index.shape[0], dtype=np.int64)])
    delta_coder = HuffmanCoder.from_symbols(delta_symbols, features)
    delta_bits = delta_coder.encoded_bits(delta_symbols)
    return {"index_bits_per_synapse": round(bits / values.size, 3),
            "index_huffman_bytes": int(math.ceil(bits / 8)),
            "index_delta_bits_per_synapse": round(
                delta_bits / values.size, 3),
            "index_delta_huffman_bytes": int(math.ceil(delta_bits / 8))}


def coded_bytes(codes: np.ndarray) -> Dict[str, float]:
    values = codes.reshape(-1).astype(np.int64) + 128          # 0..255
    coder = HuffmanCoder.from_symbols(values, 256)
    bits = coder.encoded_bits(values)
    symbols = values.size
    return {"symbols": int(symbols), "huffman_bytes": int(math.ceil(bits / 8)),
            "bits_per_synapse": round(bits / symbols, 3),
            "entropy_bits": round(float(entropy_bits(values)), 3)}


def accuracy(model: Norn, x: np.ndarray, y: np.ndarray) -> float:
    return float((model.predict(x) == y).mean())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--budgets", type=int, nargs="+", default=[1000, 5000, 20000])
    parser.add_argument("--seeds", type=int, default=1,
                        help="repeat every budget with this many supports and report the spread")
    parser.add_argument("--ablate", type=int, default=5000,
                        help="also train this budget with atrophy/migration switched off")
    args = parser.parse_args()

    data = dataset()
    x_train = data["x_train"].numpy().reshape(-1, 784)
    y_train = data["y_train"].numpy()
    x_test = data["x_test"].numpy().reshape(-1, 784)
    y_test = data["y_test"].numpy()

    # Dense reference: the same perceptron with every input wired.
    rng = np.random.default_rng(0)
    dense_w = np.zeros((784, 10))
    started = time.perf_counter()
    for _ in range(args.epochs):
        order = rng.permutation(len(x_train))
        for i in order:
            row, label = x_train[i], y_train[i]
            guess = int(np.argmax(row @ dense_w))
            if guess != label:
                dense_w[:, label] += 0.05 * row
                dense_w[:, guess] -= 0.05 * row
    dense_acc = float(((x_test @ dense_w).argmax(axis=1) == y_test).mean())
    dense_seconds = time.perf_counter() - started
    print(f"dense perceptron: {dense_acc:.4f} in {dense_seconds:.1f}s")

    budgets: List[Dict[str, float]] = []
    for synapses in args.budgets:
        runs = []
        for run in range(args.seeds):
            model = Norn(784, 10, synapses, seed=synapses + 7919 * run, migrate=True)
            snapshots = []
            started = time.perf_counter()
            for epoch in range(args.epochs):
                order = rng.permutation(len(x_train))
                for start in range(0, len(order), 256):
                    idx = order[start:start + 256]
                    model.learn(x_train[idx], y_train[idx])
                moved = model.atrophy_and_migrate(x_train, y_train)
                codes = quantise(model.weight)
                coded = coded_bytes(codes)
                acc = accuracy(model, x_test, y_test)
                snapshots.append({"epoch": epoch + 1, "accuracy": round(acc, 4),
                                  "migrated": int(moved), **coded})
            seconds = time.perf_counter() - started
            final = snapshots[-1]
            per_sample_us = seconds / (args.epochs * len(x_train)) * 1e6
            print(f"  {synapses:>6,} synapses, seed {run}: {final['accuracy']:.4f} "
                  f"({final['bits_per_synapse']:.2f} bits/synapse, {per_sample_us:.1f} us/sample)")
            runs.append({"seed": run, "accuracy": final["accuracy"],
                         "per_sample_us": round(per_sample_us, 1),
                         "archive_bytes": int(synapses * 3),
                         "huffman_bytes": final["huffman_bytes"],
                         "bits_per_synapse": final["bits_per_synapse"],
                         "coded_bytes": int(final["huffman_bytes"]
                                            + index_bytes(model.index, 784)["index_huffman_bytes"]),
                         "coded_bytes_sorted": int(final["huffman_bytes"]
                                                   + index_bytes(model.index, 784)
                                                   ["index_delta_huffman_bytes"]),
                         "index": index_bytes(model.index, 784),
                         "snapshots": snapshots})
        accuracies = [r["accuracy"] for r in runs]
        snapshot = runs[0]
        print(f"  {synapses:>6,} synapses: {snapshot['accuracy']:.4f} "
              f"({snapshot['bits_per_synapse']:.2f} bits/synapse, "
              f"{snapshot['per_sample_us']:.1f} us/sample)"
              + (f"  spread {min(accuracies):.4f}..{max(accuracies):.4f}" if len(runs) > 1 else ""))
        first = runs[0]
        budgets.append({
            "synapses": synapses,
            "accuracy": first["accuracy"],
            "per_sample_us": first["per_sample_us"],
            "archive_bytes": first["archive_bytes"],     # int8 strength + 16-bit index
            "huffman_bytes": first["huffman_bytes"],
            "bits_per_synapse": first["bits_per_synapse"],
            "coded_bytes": first["coded_bytes"],
            "coded_bytes_sorted": first["coded_bytes_sorted"],
            "index": first["index"],
            "snapshots": first["snapshots"],
            "accuracies": accuracies,
            "seed_spread": round(max(accuracies) - min(accuracies), 4),
            "runs": runs,
        })

    # Does Grand's atrophy/migration earn its keep? Same budget, no rebirth.
    ablated = Norn(784, 10, args.ablate, seed=args.ablate, migrate=False)
    for _ in range(args.epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            ablated.learn(x_train[idx], y_train[idx])
    ablated_acc = accuracy(ablated, x_test, y_test)
    print(f"  {args.ablate:,} synapses, no migration: {ablated_acc:.4f}")

    # Random support, untrained strengths, as the control for the entropy claim.
    control = Norn(784, 10, 5000, seed=99, migrate=False)
    control.weight[:] = np.random.default_rng(7).normal(0, 0.05, control.weight.shape)
    control_coded = coded_bytes(quantise(control.weight))
    print(f"  untrained control: {control_coded['bits_per_synapse']} bits/synapse")

    payload = {
        "task": "MNIST, online perceptron with a fixed 5,000-synapse budget (Creatures-style)",
        "epochs": args.epochs,
        "dense": {"params": 7840, "accuracy": round(dense_acc, 4),
                  "train_seconds": round(dense_seconds, 1),
                  "bytes_fp32": 784 * 10 * 4},
        "budgets": budgets,
        "untrained_control": control_coded,
        "ablation": {"synapses": args.ablate, "migrate": False,
                     "accuracy": round(ablated_acc, 4)},
        "reference_hz": 30,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "norn.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT / "norn.js").write_text("window.BAT_NORN = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {OUT / 'norn.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
