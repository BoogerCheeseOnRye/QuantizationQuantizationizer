#!/usr/bin/env python3
"""The row layer at 1,024 rows of 64 weights, where §5.57 said it should stop.

§5.57 closed with a prediction rather than a measurement: a matrix with 1,024 rows of 64
weights would pay 1,024 codebooks and tables, and at that width the row stops being the
cheap unit. Every row measured since is 96 to 784 weights wide. This probe builds the shape
the prediction is about: MNIST downsampled to 8×8 (64 features) through a 64 → 1,024 → 10
MLP, whose fc1 holds 1,024 rows of 64 and 86.5% of the model's weights. Its archive is
measured at both codebook sizes, under the bare and loosened guards, and at five forced row
budgets, each decoded and scored on the held-out digits.

Writes docs/data/<output>{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/<output>_means.json through the row-archive meaner.

Usage:
    python scripts/narrow_rows.py --seed 0 --train
    python scripts/narrow_rows.py --seed 1 --tag _s1 --train
    python scripts/narrow_rows.py --means
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from row_archive import LEVELS, SHARES, means, measure, policy_label, row_scales  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
TARGET = "fc1.weight"


class NarrowMLP(nn.Module):
    """64 → 1,024 → 10: a wide hidden layer over 8×8 digits, so fc1 is 1,024 rows of 64."""

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(64, 1024)
        self.fc2 = nn.Linear(1024, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def downsample(x: torch.Tensor) -> torch.Tensor:
    pooled = F.adaptive_avg_pool2d(x.reshape(-1, 1, 28, 28), (8, 8))
    return pooled.reshape(x.shape[0], 64)


def data() -> dict:
    raw = dataset()
    return {
        "x_train": downsample(raw["x_train"]),
        "y_train": raw["y_train"],
        "x_test": downsample(raw["x_test"]),
        "y_test": raw["y_test"],
    }


def train_narrow(digits: dict, epochs: int, seed: int) -> NarrowMLP:
    """The same recipe as §5.31's MLP, on the 8×8 features and the wider hidden layer."""
    torch.manual_seed(seed)
    model = NarrowMLP()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    x, y = digits["x_train"], digits["y_train"]
    batch = 128
    for epoch in range(epochs):
        perm = torch.randperm(x.shape[0])
        total = 0.0
        for start in range(0, x.shape[0], batch):
            idx = perm[start: start + batch]
            optimiser.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * idx.numel()
        print(f"  epoch {epoch + 1}/{epochs}: train loss {total / x.shape[0]:.4f}")
    return model


def cache_for(tag: str) -> Path:
    return ROOT / "tmp" / f"narrow_state{tag}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train", action="store_true", help="train the weights if not cached")
    parser.add_argument("--reuse", action="store_true", help="load the cached weights")
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="narrow_rows", help="data file prefix")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    digits = data()
    cache = cache_for(args.tag)
    if args.train and not cache.exists():
        model = train_narrow(digits, args.epochs, args.seed)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if not cache.exists():
        print(f"no trained weights at {cache}: pass --train or run the job that trains them "
              f"(seed {args.seed})", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)

    parameters = sum(value.numel() for value in state.values())
    model = NarrowMLP()
    model.load_state_dict(state)
    baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
    print(f"narrow seed {args.seed}: {parameters:,} weights, FP32 test accuracy {baseline:.2f}%")

    rows = []
    for level in LEVELS:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, NarrowMLP, digits["x_test"], digits["y_test"], compressor,
                            f"one codebook, K = {level}", TARGET))
    for sentinel in ("auto", "auto:0.10:1.00"):
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={"*": sentinel})
        rows.append(measure(state, NarrowMLP, digits["x_test"], digits["y_test"], compressor,
                            policy_label(sentinel), TARGET))
    for share in SHARES:
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={TARGET: share})
        rows.append(measure(state, NarrowMLP, digits["x_test"], digits["y_test"], compressor,
                            f"rows {TARGET} at {share:.0%}", TARGET))
    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline, 2)
        print(f"  {row['label']:<26} {row['zip_bytes']:>7,} B zip {row['deflate_bytes']:>7,} B "
              f"deflate  {row['accuracy']:.2f}%  {row['delta_points']:+.2f}  {row['rows_at']}")

    payload = {
        "task": "the row layer on a 1,024×64 hidden layer, MNIST at 8×8",
        "model": "narrow",
        "rows": row_scales(state),
        "seed": args.seed,
        "targets": [TARGET],
        "shares": list(SHARES),
        "levels": list(LEVELS),
        "machine": provenance(),
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_accuracy": round(baseline, 2),
        "archives": rows,
        "note": ("every archive is decoded and scored on the held-out digits; the two guards "
                 "decline or accept per tensor and record the policy they took"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_NARROW_ROWS = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
