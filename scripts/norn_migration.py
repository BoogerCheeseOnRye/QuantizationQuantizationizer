#!/usr/bin/env python3
"""Does Grand's atrophy-and-migration earn its points? A paired test, because the first one did not.

§5.41 reported migration as worth 2.51 points, from one run with migration and one without. Then
the three-seed run of §5.43 produced a no-migration arm that beat it — a sign the comparison was
two draws from a distribution with a 1.7-point spread, not a paired effect. The fix is to pair:
same initial support, same data order, same epochs, the flag as the only difference.

Writes docs/data/norn_migration.json (and a .js twin).

Usage:
    python scripts/norn_migration.py --pairs 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from norn_probe import Norn, accuracy  # noqa: E402
from real_task import dataset  # noqa: E402

OUT = ROOT / "docs" / "data"


def run(data: Dict[str, np.ndarray], synapses: int, seed: int, migrate: bool,
        epochs: int) -> float:
    """One arm: fixed support, fixed data order, migration on or off."""
    x_train, y_train = data["x_train"], data["y_train"]
    rng = np.random.default_rng(2024 + seed)          # identical for both arms of a pair
    model = Norn(784, 10, synapses, seed=synapses + 7919 * seed, migrate=migrate)
    for _ in range(epochs):
        order = rng.permutation(len(x_train))
        for start in range(0, len(order), 256):
            idx = order[start:start + 256]
            model.learn(x_train[idx], y_train[idx])
        model.atrophy_and_migrate(x_train, y_train)
    return accuracy(model, data["x_test"], data["y_test"])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--synapses", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()

    torch.set_num_threads(1)
    raw = dataset()
    data = {"x_train": raw["x_train"].numpy().reshape(-1, 784),
            "y_train": raw["y_train"].numpy(),
            "x_test": raw["x_test"].numpy().reshape(-1, 784),
            "y_test": raw["y_test"].numpy()}

    pairs: List[Dict[str, float]] = []
    for seed in range(args.pairs):
        with_migration = run(data, args.synapses, seed, True, args.epochs)
        without = run(data, args.synapses, seed, False, args.epochs)
        pairs.append({"seed": seed,
                      "with_migration": round(with_migration, 4),
                      "without": round(without, 4),
                      "delta": round(with_migration - without, 4)})
        print(f"  pair {seed}: {with_migration:.4f} with, {without:.4f} without "
              f"({with_migration - without:+.4f})")

    deltas = [row["delta"] for row in pairs]
    payload = {
        "task": "MNIST, 5,000-synapse Norn, migration on vs off, paired on support and data order",
        "synapses": args.synapses,
        "epochs": args.epochs,
        "pairs": pairs,
        "mean_delta": round(float(np.mean(deltas)), 4),
        "min_delta": round(float(np.min(deltas)), 4),
        "max_delta": round(float(np.max(deltas)), 4),
        "wins": int(sum(1 for delta in deltas if delta > 0)),
    }
    print(f"  mean {payload['mean_delta']:+.4f}, {payload['wins']}/{len(pairs)} pairs positive")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "norn_migration.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT / "norn_migration.js").write_text("window.BAT_NORN_MIGRATION = "
                                           + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {OUT / 'norn_migration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
