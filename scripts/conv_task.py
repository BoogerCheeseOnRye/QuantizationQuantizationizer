#!/usr/bin/env python3
"""Compress a convolutional classifier, where the weights are 4-D kernels.

Every real-task number in the paper before this one comes from linear layers: an MNIST MLP
(§5.31, §5.37, §5.38) or a char transformer (§5.33, §5.35). The codec claims to encode
"every tensor with at least two dimensions alike", and a convolution is the geometry that
claim has never been tested on — a 3x3x8 kernel has 72 weights per output channel, so the
per-channel scale and the framing cost are amortised over far fewer weights than a 784x64
matrix.

This probe trains the smallest honest CNN that reaches the high nineties on MNIST, then
charges it the same prices as the rest of the paper: post-training codebook, ternary and
sparse archives, and the three trained arms, each scored on held-out accuracy next to the
bytes the archive actually takes.

Writes docs/data/conv_task.json (and a .js twin).

Usage:
    python scripts/conv_task.py                 # 2 epochs, every setting
    python scripts/conv_task.py --epochs 3 --tag _e3
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from quantization import OneBitQuantizer  # noqa: E402
from real_task import (  # noqa: E402
    CodebookLinear,
    QuantisedLinear,
    SparseLinear,
    accuracy,
    dataset,
)
from weight_sharing import CodebookGenerator, ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"


class QuantisedConv2d(nn.Conv2d):
    """A convolution that trains through the ternary quantiser (straight-through)."""

    threshold = 0.2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantizer = OneBitQuantizer(threshold=self.threshold)
        codes, scale = quantizer.quantize_tensor(self.weight)
        quantised = codes * scale.reshape(-1, 1, 1, 1)
        weight = self.weight + (quantised - self.weight).detach()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class CodebookConv2d(nn.Conv2d):
    """A convolution trained through k-means weight sharing, refitted periodically."""

    codebook_size = 16
    refit_every = 100

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._book = None
        self._steps = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._book is None or self._steps % self.refit_every == 0:
            generator = CodebookGenerator(self.codebook_size)
            book, _ = generator.fit(self.weight.detach())
            self._book = book.reshape(-1).detach()
        self._steps += 1
        flat = self.weight.reshape(-1)
        chunks = []
        for start in range(0, flat.numel(), 20000):
            piece = flat[start : start + 20000]
            chunks.append(self._book[(piece[:, None] - self._book[None, :]).abs().argmin(dim=1)])
        quantised = torch.cat(chunks).reshape(self.weight.shape)
        weight = self.weight + (quantised - self.weight).detach()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class SparseConv2d(nn.Conv2d):
    """A convolution trained under magnitude pruning, mask recomputed every pass."""

    sparsity = 0.9

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = self.weight.reshape(-1)
        keep = max(1, int(round((1.0 - self.sparsity) * flat.numel())))
        mask = torch.zeros_like(flat)
        mask[torch.topk(flat.abs(), keep).indices] = 1.0
        pruned = (flat * mask).reshape(self.weight.shape)
        weight = self.weight + (pruned - self.weight).detach()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding,
                        self.dilation, self.groups)


class SmallCNN(nn.Module):
    """8 and 16 channels of 3x3, then two linear layers: the smallest honest MNIST CNN."""

    def __init__(self, quantised: bool = False, codebook_size: int = 0,
                 sparsity: float = 0.0, threshold: float = 0.2) -> None:
        super().__init__()
        if sparsity:
            conv = type("SparseConv", (SparseConv2d,), {"sparsity": sparsity})
            linear = type("SparseFc", (SparseLinear,), {"sparsity": sparsity})
        elif codebook_size:
            conv = type("CodebookConv", (CodebookConv2d,), {"codebook_size": codebook_size})
            linear = type("CodebookFc", (CodebookLinear,), {"codebook_size": codebook_size})
        elif quantised:
            conv = type("TernaryConv", (QuantisedConv2d,), {"threshold": threshold})
            linear = type("TernaryFc", (QuantisedLinear,), {"threshold": threshold})
        else:
            conv, linear = nn.Conv2d, nn.Linear
        self.conv1 = conv(1, 8, 3, padding=1)
        self.conv2 = conv(8, 16, 3, padding=1)
        self.fc1 = linear(16 * 7 * 7, 64)
        self.fc2 = linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))


def train(model: nn.Module, data: Dict[str, torch.Tensor], epochs: int) -> None:
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    x, y = data["x_train"], data["y_train"]
    for epoch in range(epochs):
        perm = torch.randperm(x.shape[0])
        total = 0.0
        for start in range(0, x.shape[0], 128):
            index = perm[start : start + 128]
            optimiser.zero_grad()
            loss = loss_fn(model(x[index]), y[index])
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * index.numel()
        print(f"  epoch {epoch + 1}/{epochs}: train loss {total / x.shape[0]:.4f}")


def provenance() -> Dict[str, object]:
    """Which machine produced a run: a second CPU is a different draw, not a bug."""
    cpu = platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"cpu": cpu, "threads": int(torch.get_num_threads()), "torch": torch.__version__}


def cosine(reference: Dict[str, torch.Tensor], restored: Dict[str, torch.Tensor]) -> float:
    left = torch.cat([restored[name].float().reshape(-1) for name in reference])
    right = torch.cat([reference[name].float().reshape(-1) for name in reference])
    return float(F.cosine_similarity(left, right, dim=0))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    data = dataset()
    # real_task's loader returns flattened pixels; a conv net needs the 28x28 grid back.
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    torch.manual_seed(args.seed)
    model = SmallCNN()
    parameters = sum(p.numel() for p in model.parameters())
    fp32_bytes = parameters * 4
    print(f"model {parameters:,} parameters, {fp32_bytes:,} B fp32")
    started = time.perf_counter()
    train(model, data, args.epochs)
    print(f"trained in {time.perf_counter() - started:.0f}s")
    baseline = accuracy(model, x_test, y_test)
    print(f"baseline test accuracy {baseline * 100:.2f}%")

    conv_params = sum(m.numel() for name, m in model.named_parameters()
                      if name.startswith("conv"))
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    rows = [{
        "setting": "uncompressed",
        "archive_bytes": fp32_bytes,
        "ratio": 1.0,
        "accuracy": round(baseline * 100, 2),
        "delta_points": 0.0,
        "cosine": 1.0,
    }]

    settings = {
        "codebook 16": dict(mode="codebook", codebook_size=16),
        "codebook 8": dict(mode="codebook", codebook_size=8),
        "ternary 0.1": dict(mode="ternary", threshold=0.1),
        "ternary 0.2": dict(mode="ternary", threshold=0.2),
        "ternary 0.3": dict(mode="ternary", threshold=0.3),
        "sparse 0.9": dict(mode="sparse", sparsity=0.9),
        "sparse 0.95": dict(mode="sparse", sparsity=0.95),
        "sparse 0.95, full stack": dict(mode="sparse", sparsity=0.95, container="deflate",
                                        code_values=True, side_dtype="fp16"),
    }
    per_layer: Dict[str, Dict[str, float]] = {}
    for label, kwargs in settings.items():
        compressor = ModelCompressor(**kwargs)
        result = compressor.compress(state)
        artifact = result["artifact"]
        if label == "codebook 16":
            # Conv kernels amortise their per-channel scale over 72 weights, not 784.
            per_layer = {
                name: {
                    "kind": stats["kind"],
                    "numel": int(stats["numel"]),
                    "bits_per_weight": round(float(stats["bits_per_weight"]), 3),
                    "ratio": round(float(stats["ratio"]), 2),
                }
                for name, stats in result["report"]["layers"].items()
                if stats["kind"] != "raw"
            }
        restored = compressor.decompress(artifact)
        clone = SmallCNN()
        clone.load_state_dict({name: value.float() for name, value in restored.items()})
        score = accuracy(clone, x_test, y_test)
        size = ModelCompressor.artifact_bytes(artifact, kwargs.get("container", "zip"))
        row = {
            "setting": label,
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "accuracy": round(score * 100, 2),
            "delta_points": round((score - baseline) * 100, 2),
            "cosine": round(cosine(state, restored), 5),
        }
        rows.append(row)
        print(f"  {label:<24} {size:>7,} B {row['ratio']:6.2f}x {row['accuracy']:6.2f}% "
              f"{row['delta_points']:+6.2f}")

    trained = {
        "ternary": dict(kwargs=dict(mode="ternary", threshold=0.2),
                        build=dict(quantised=True, threshold=0.2)),
        "codebook 16": dict(kwargs=dict(mode="codebook", codebook_size=16),
                            build=dict(codebook_size=16)),
        "sparse 0.95": dict(kwargs=dict(mode="sparse", sparsity=0.95),
                            build=dict(sparsity=0.95)),
    }
    for label, spec in trained.items():
        print(f"training with {label} in the loop")
        torch.manual_seed(args.seed)
        candidate = SmallCNN(**spec["build"])
        train(candidate, data, args.epochs)
        candidate_state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
        compressor = ModelCompressor(**spec["kwargs"])
        artifact = compressor.compress(candidate_state)["artifact"]
        restored = compressor.decompress(artifact)
        clone = SmallCNN()
        clone.load_state_dict({name: value.float() for name, value in restored.items()})
        score = accuracy(clone, x_test, y_test)
        size = ModelCompressor.artifact_bytes(artifact, "zip")
        row = {
            "setting": f"{label}, trained through the quantiser",
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "accuracy": round(score * 100, 2),
            "delta_points": round((score - baseline) * 100, 2),
            "cosine": None,
        }
        rows.append(row)
        print(f"  {row['setting']:<44} {size:>7,} B {row['ratio']:6.2f}x {row['accuracy']:6.2f}% "
              f"{row['delta_points']:+6.2f}")

    payload = {
        "task": "MNIST conv net: 8 and 16 channels of 3x3, 64-unit hidden layer",
        "parameters": int(parameters),
        "conv_parameters": int(conv_params),
        "conv_share_percent": round(100.0 * conv_params / parameters, 2),
        "fp32_bytes": int(fp32_bytes),
        "epochs": int(args.epochs),
        "seed": int(args.seed),
        "machine": provenance(),
        "baseline_accuracy": round(baseline * 100, 2),
        "per_layer_codebook": per_layer,
        "rows": rows,
    }
    name = f"conv_task{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_CONV = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
