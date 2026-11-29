#!/usr/bin/env python3
"""Compress a model that learned a real task, and check whether the task survives.

Every accuracy number in Part I so far comes from §5.25's synthetic ten-class problem: a
random projection of random inputs, where the "label" is argmax of the projected features.
That measures whether a correction restores a function, but not whether a compressed model
still does anything useful, and the companion paper's §7 says so in the limitations.

This probe uses MNIST — real pixels, real labels, a model small enough to train on a laptop
CPU and compress in a second. It reports test accuracy for each setting beside the bytes and
the output drift, so the two axes Part I keeps apart stay apart.

The dataset is fetched once from the canonical mirror and cached; no new dependency is
needed (torch + numpy parse the idx files directly), and nothing is committed.

Writes docs/data/real_task.json (and a .js twin).

Usage:
    python scripts/real_task.py            # train, then score every setting
    python scripts/real_task.py --epochs 5
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantization import OneBitQuantizer, flatten_out_channels  # noqa: E402
from weight_sharing import CodebookGenerator, ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CACHE = Path("/tmp/bat_mnist")
MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images": "t10k-images-idx3-ubyte.gz",
    "test_labels": "t10k-labels-idx1-ubyte.gz",
}


def fetch(name: str) -> bytes:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / FILES[name]
    if not path.exists():
        url = MIRROR + FILES[name]
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return gzip.decompress(path.read_bytes())


def images(blob: bytes) -> np.ndarray:
    count = int.from_bytes(blob[4:8], "big")
    side = int.from_bytes(blob[8:12], "big")
    return np.frombuffer(blob[16:], dtype=np.uint8).reshape(count, side * side)


def labels(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob[8:], dtype=np.uint8)


def dataset() -> Dict[str, torch.Tensor]:
    x_train = images(fetch("train_images")).astype(np.float32) / 255.0
    y_train = labels(fetch("train_labels")).astype(np.int64)
    x_test = images(fetch("test_images")).astype(np.float32) / 255.0
    y_test = labels(fetch("test_labels")).astype(np.int64)
    return {
        "x_train": torch.from_numpy(x_train),
        "y_train": torch.from_numpy(y_train),
        "x_test": torch.from_numpy(x_test),
        "y_test": torch.from_numpy(y_test),
    }


def quantize_per_channel_threshold(weight: torch.Tensor, threshold: float):
    """Ternary codes with the zeroing cut taken against each channel's own maximum."""
    flat = flatten_out_channels(weight).to(torch.float32)
    scale = torch.clamp(flat.abs().mean(dim=1), min=1e-8)
    normalized = flat / scale.unsqueeze(1)
    cut = threshold * normalized.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    ternary = torch.sign(normalized).masked_fill(normalized.abs() < cut, 0.0)
    return ternary.reshape(weight.shape), scale


class QuantisedLinear(nn.Linear):
    """A linear layer that trains through the ternary quantiser (straight-through).

    The forward pass uses the weights the codec will actually store; the gradient is passed
    to the full-precision master weight unchanged, which is the standard estimator. Without
    this, section 5.31 can only report what post-training quantisation costs — and the
    literature's best ratios all assume the quantiser was in the loop.
    """

    threshold = 0.2
    per_channel_threshold = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantizer = OneBitQuantizer(threshold=self.threshold)
        if not self.per_channel_threshold:
            codes, scale = quantizer.quantize_tensor(self.weight)
        else:
            codes, scale = quantize_per_channel_threshold(self.weight, self.threshold)
        quantised = codes * scale.reshape(-1, *([1] * (self.weight.dim() - 1)))
        straight = self.weight + (quantised - self.weight).detach()
        return F.linear(x, straight, self.bias)


class CodebookLinear(nn.Linear):
    """A linear layer that trains through k-means weight sharing (straight-through).

    Section 5.31 showed what happens when a threshold quantiser is allowed to shape the
    weights during training: the damage at terny 0.2 fell from 21.2 accuracy points to 2.0.
    This is the same experiment for the mode that does not need it — codebook sharing, which
    costs 0.21 points post-training at K = 16 — and for the size where it does: K = 8. The
    codebook is refitted from the live weights every `refit_every` steps and cached between
    refits, because a full Lloyd fit per step costs more than the epoch it belongs to.
    """

    codebook_size = 8
    refit_every = 100

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._codebook = None
        self._steps = 0

    def _fit(self) -> torch.Tensor:
        generator = CodebookGenerator(self.codebook_size)
        codebook, _ = generator.fit(self.weight.detach())
        return codebook.reshape(-1).detach()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._codebook is None or self._steps % self.refit_every == 0:
            self._codebook = self._fit()
        self._steps += 1
        flat = self.weight.reshape(-1)
        book = self._codebook
        chunks = []
        for start in range(0, flat.numel(), 20000):
            piece = flat[start : start + 20000]
            nearest = (piece[:, None] - book[None, :]).abs().argmin(dim=1)
            chunks.append(book[nearest])
        quantised = torch.cat(chunks).reshape(self.weight.shape)
        straight = self.weight + (quantised - self.weight).detach()
        return F.linear(x, straight, self.bias)


class SparseLinear(nn.Linear):
    """A linear layer that trains under magnitude pruning (straight-through).

    This is the third mode, and the one whose post-training failure is total: at 95%
    sparsity the trained classifier kept 16.7% of its accuracy, which is below the 10% a
    constant predictor scores only because the pruner leaves a bias. The mask is recomputed
    from the live magnitudes every forward pass, so the survivor set is free to move during
    training rather than being fixed by the initialisation — which is the whole question
    §5.31 leaves open for sparse mode.
    """

    sparsity = 0.9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = self.weight.reshape(-1)
        keep = max(1, int(round((1.0 - self.sparsity) * flat.numel())))
        survivors = torch.topk(flat.abs(), keep).indices
        mask = torch.zeros_like(flat)
        mask[survivors] = 1.0
        pruned = (flat * mask).reshape(self.weight.shape)
        straight = self.weight + (pruned - self.weight).detach()
        return F.linear(x, straight, self.bias)


class DigitMLP(nn.Module):
    """784 → 128 → 10, the same shape as the paper's synthetic model, on real pixels."""

    def __init__(self, quantised: bool = False, codebook_size: int = 0,
                 sparsity: float = 0.0) -> None:
        super().__init__()
        if sparsity:
            layer = type("SparseLayer", (SparseLinear,), {"sparsity": sparsity})
        elif codebook_size:
            layer = type("CodebookLayer", (CodebookLinear,), {"codebook_size": codebook_size})
        elif quantised:
            layer = QuantisedLinear
        else:
            layer = nn.Linear
        self.fc1 = layer(784, 128)
        self.fc2 = layer(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def train(data: Dict[str, torch.Tensor], epochs: int, seed: int = 0,
          quantised: bool = False, codebook_size: int = 0,
          sparsity: float = 0.0) -> DigitMLP:
    torch.manual_seed(seed)
    model = DigitMLP(quantised=quantised, codebook_size=codebook_size, sparsity=sparsity)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    x, y = data["x_train"], data["y_train"]
    batch = 128
    for epoch in range(epochs):
        perm = torch.randperm(x.shape[0])
        total = 0.0
        for start in range(0, x.shape[0], batch):
            idx = perm[start : start + batch]
            optimiser.zero_grad()
            loss = loss_fn(model(x[idx]), y[idx])
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * idx.numel()
        print(f"  epoch {epoch + 1}/{epochs}: train loss {total / x.shape[0]:.4f}")
    return model


def accuracy(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> float:
    with torch.no_grad():
        return float((model(x).argmax(dim=1) == y).float().mean())


def drift(model: nn.Module, other: nn.Module, x: torch.Tensor) -> float:
    with torch.no_grad():
        clean = model(x)
        damaged = other(x)
        return float(((damaged - clean) ** 2).mean() / clean.var())


def settings() -> Dict[str, Dict[str, object]]:
    return {
        "ternary 0.1": dict(mode="ternary", threshold=0.1),
        "ternary 0.2": dict(mode="ternary", threshold=0.2),
        "ternary 0.3": dict(mode="ternary", threshold=0.3),
        "codebook 8": dict(mode="codebook", codebook_size=8),
        "codebook 16": dict(mode="codebook", codebook_size=16),
        "sparse 0.9": dict(mode="sparse", sparsity=0.9),
        "sparse 0.95": dict(mode="sparse", sparsity=0.95),
        "sparse 0.95, full stack": dict(
            mode="sparse",
            sparsity=0.95,
            container="deflate",
            code_values=True,
            side_dtype="fp16",
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--qat", action="store_true",
                        help="also train a model with the ternary quantiser in the loop")
    parser.add_argument("--qat-codebook", type=int, nargs="+", default=[],
                        metavar="K", help="also train with a K-entry codebook in the loop")
    parser.add_argument("--qat-sparse", type=float, nargs="+", default=[],
                        metavar="S", help="also train with a sparsity-S mask in the loop")
    args = parser.parse_args()

    print("fetching MNIST and training")
    data = dataset()
    model = train(data, args.epochs)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    fp32_bytes = sum(v.numel() * 4 for v in state.values())
    baseline = accuracy(model, data["x_test"], data["y_test"])
    print(f"baseline test accuracy {baseline:.4f}, fp32 {fp32_bytes:,} B")

    rows = []
    for label, kwargs in settings().items():
        started = time.perf_counter()
        compressor = ModelCompressor(**kwargs)
        compressed = compressor.compress(state)
        artifact = compressed["artifact"]
        restored = compressor.decompress(artifact)
        elapsed = time.perf_counter() - started
        size = compressor.artifact_bytes(artifact, kwargs.get("container", "zip"))
        clone = DigitMLP()
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        top1 = accuracy(clone, data["x_test"], data["y_test"])
        row = {
            "setting": label,
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "accuracy": round(top1, 4),
            "drop": round(baseline - top1, 4),
            "drift": round(drift(model, clone, data["x_test"]), 5),
            "roundtrip_seconds": round(elapsed, 3),
        }
        rows.append(row)
        print(
            f"  {label:<24} {row['archive_bytes']:>8,} B  {row['ratio']:6.2f}x  "
            f"acc {row['accuracy']:.4f}  drop {row['drop']:+.4f}  drift {row['drift']:.5f}"
        )

    if args.qat:
        print("training with the ternary quantiser in the loop (tau = 0.2)")
        qat_model = train(data, args.epochs, quantised=True)
        full = {k: v.detach().clone() for k, v in qat_model.state_dict().items()}
        compressed = ModelCompressor(mode="ternary", threshold=0.2).compress(full)
        artifact = compressed["artifact"]
        restored = ModelCompressor(mode="ternary", threshold=0.2).decompress(artifact)
        clone = DigitMLP()
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        top1 = accuracy(clone, data["x_test"], data["y_test"])
        drift_value = drift(qat_model, clone, data["x_test"])
        size = ModelCompressor.artifact_bytes(artifact, "zip")
        rows.append({
            "setting": "ternary 0.2, trained through the quantiser",
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "accuracy": round(top1, 4),
            "drop": round(baseline - top1, 4),
            "drift": round(drift_value, 5),
            "roundtrip_seconds": 0.0,
        })
        print(f"  {'ternary 0.2, QAT':<24} {size:>8,} B  {fp32_bytes / size:6.2f}x  "
              f"acc {top1:.4f}  drop {baseline - top1:+.4f}  drift {drift_value:.5f}")

    for size in args.qat_codebook:
        print(f"training with a {size}-entry codebook in the loop")
        book_model = train(data, args.epochs, codebook_size=size)
        full = {k: v.detach().clone() for k, v in book_model.state_dict().items()}
        compressor = ModelCompressor(mode="codebook", codebook_size=size)
        compressed = compressor.compress(full)
        artifact = compressed["artifact"]
        restored = compressor.decompress(artifact)
        clone = DigitMLP()
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        top1 = accuracy(clone, data["x_test"], data["y_test"])
        drift_value = drift(book_model, clone, data["x_test"])
        size_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
        rows.append({
            "setting": f"codebook {size}, trained through the codebook",
            "archive_bytes": int(size_bytes),
            "ratio": round(fp32_bytes / size_bytes, 2),
            "accuracy": round(top1, 4),
            "drop": round(baseline - top1, 4),
            "drift": round(drift_value, 5),
            "roundtrip_seconds": 0.0,
        })
        print(f"  {f'codebook {size}, QAT':<24} {size_bytes:>8,} B  "
              f"{fp32_bytes / size_bytes:6.2f}x  acc {top1:.4f}  "
              f"drop {baseline - top1:+.4f}  drift {drift_value:.5f}")

    for value in args.qat_sparse:
        print(f"training under a sparsity-{value} mask")
        sparse_model = train(data, args.epochs, sparsity=value)
        full = {k: v.detach().clone() for k, v in sparse_model.state_dict().items()}
        compressor = ModelCompressor(mode="sparse", sparsity=value,
                                     container="zip")
        compressed = compressor.compress(full)
        artifact = compressed["artifact"]
        restored = compressor.decompress(artifact)
        clone = DigitMLP()
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        top1 = accuracy(clone, data["x_test"], data["y_test"])
        drift_value = drift(sparse_model, clone, data["x_test"])
        size_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
        rows.append({
            "setting": f"sparse {value}, trained under the mask",
            "archive_bytes": int(size_bytes),
            "ratio": round(fp32_bytes / size_bytes, 2),
            "accuracy": round(top1, 4),
            "drop": round(baseline - top1, 4),
            "drift": round(drift_value, 5),
            "roundtrip_seconds": 0.0,
        })
        print(f"  {f'sparse {value}, QAT':<24} {size_bytes:>8,} B  "
              f"{fp32_bytes / size_bytes:6.2f}x  acc {top1:.4f}  "
              f"drop {baseline - top1:+.4f}  drift {drift_value:.5f}")

        if abs(value - 0.95) < 1e-9:
            # The options are lossless, so the stack must not move accuracy at all; the
            # point of the row is the size, and that it can be the smallest archive measured.
            stack = ModelCompressor(mode="sparse", sparsity=value, container="deflate",
                                    code_values=True, side_dtype="fp16")
            stacked = stack.compress(full)["artifact"]
            stack_size = ModelCompressor.artifact_bytes(stacked, "deflate")
            rows.append({
                "setting": f"sparse {value}, trained under the mask, full stack",
                "archive_bytes": int(stack_size),
                "ratio": round(fp32_bytes / stack_size, 2),
                "accuracy": round(top1, 4),
                "drop": round(baseline - top1, 4),
                "drift": round(drift_value, 5),
                "roundtrip_seconds": 0.0,
            })
            print(f"  {f'sparse {value}, QAT, stack':<24} {stack_size:>8,} B  "
                  f"{fp32_bytes / stack_size:6.2f}x  acc {top1:.4f}")

    payload = {
        "task": "MNIST 10-class, 784-128-10 MLP, 60,000 train / 10,000 test",
        "qat": bool(args.qat),
        "qat_codebook": list(args.qat_codebook),
        "qat_sparse": list(args.qat_sparse),
        "source": "https://storage.googleapis.com/cvdf-datasets/mnist/",
        "epochs": args.epochs,
        "parameters": int(sum(v.numel() for v in state.values())),
        "fp32_bytes": int(fp32_bytes),
        "baseline_accuracy": round(baseline, 4),
        "rows": rows,
    }
    (DATA / "real_task.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "real_task.js").write_text("window.BAT_REAL_TASK = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'real_task.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
