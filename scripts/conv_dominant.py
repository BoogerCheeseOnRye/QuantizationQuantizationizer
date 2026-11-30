#!/usr/bin/env python3
"""Compress a conv-dominant classifier, where the kernels *are* the archive.

§5.48 compressed a conv net and found the codebook transfers to 3x3 kernels, but the
kernels were 2.39% of that model's parameters: conv1's 12.889 bits/weight was a rounding
error against 50,176 linear weights. This probe removes the linear layers from the
argument. Global average pooling replaces the 784x64 hidden layer, so the same frontier
is charged against a model whose weights are 93.6% convolutions, and the first layer has
nine weights per output channel — the regime where one fp32 scale per channel is 3.56
bits/weight before a single codebook index is stored.

The question is whether the ratio survives when every tensor is small. It does not have
to: a 16-entry fp32 codebook is 512 bits per encoded tensor whatever the tensor's size,
and §5.28's shared-table ceiling was 0.56% on the conv net because four tensors were
carrying 52k weights. Here the same four tensors carry 5k.

Writes docs/data/conv_dominant.json (and a .js twin).

Usage:
    python scripts/conv_dominant.py                 # 3 epochs, every setting
    python scripts/conv_dominant.py --epochs 3 --tag _s1 --seed 1
"""
from __future__ import annotations

import argparse
import json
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

from conv_task import (  # noqa: E402
    CodebookConv2d,
    QuantisedConv2d,
    SparseConv2d,
    cosine,
    provenance,
    train,
)
from real_task import CodebookLinear, QuantisedLinear, SparseLinear, accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"


class ConvHeavy(nn.Module):
    """16, 32 and 48 channels of 3x3, pooled to 3x3, then a 432-weight head.

    §5.48's trunk with its 784x64 hidden layer replaced by a third convolution and a small
    classifier, so the kernels carry 81% of the weights where they carried 2.4% there.
    """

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
        self.conv1 = conv(1, 16, 3, padding=1)
        self.conv2 = conv(16, 32, 3, padding=1)
        self.conv3 = conv(32, 48, 3, padding=1)
        self.fc = linear(48 * 3 * 3, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return self.fc(x.flatten(1))


def per_container(artifact: Dict[str, object], fp32_bytes: int,
                  kwargs: Dict[str, object]) -> Dict[str, Dict[str, float]]:
    """Every container for one artifact, so the frontier can be read in the one you ship.

    The full-stack row is already deflate-specific (coded values, fp16 side channels), so
    only its own container is meaningful for it.
    """
    names = ("deflate",) if kwargs.get("container", "zip") != "zip" else ("zip", "deflate", "packed")
    measured = {}
    for name in names:
        size = int(ModelCompressor.artifact_bytes(artifact, name))
        measured[name] = {"bytes": size, "ratio": round(fp32_bytes / size, 2)}
    return measured


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()

    data = dataset()
    # real_task's loader returns flattened pixels; a conv net needs the 28x28 grid back.
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    torch.manual_seed(args.seed)
    model = ConvHeavy()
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
    per_layer: Dict[str, Dict[str, Dict[str, float]]] = {"16": {}, "8": {}}
    for label, kwargs in settings.items():
        compressor = ModelCompressor(**kwargs)
        result = compressor.compress(state)
        artifact = result["artifact"]
        if label in ("codebook 16", "codebook 8"):
            # Nine weights per output channel in conv1: this is where a per-channel
            # scale stops being free.
            per_layer[label.split()[-1]] = {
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
        clone = ConvHeavy()
        clone.load_state_dict({name: value.float() for name, value in restored.items()})
        score = accuracy(clone, x_test, y_test)
        size = ModelCompressor.artifact_bytes(artifact, kwargs.get("container", "zip"))
        containers = per_container(artifact, fp32_bytes, kwargs)
        row = {
            "setting": label,
            "bytes_by_container": containers,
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
        candidate = ConvHeavy(**spec["build"])
        train(candidate, data, args.epochs)
        candidate_state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
        compressor = ModelCompressor(**spec["kwargs"])
        artifact = compressor.compress(candidate_state)["artifact"]
        restored = compressor.decompress(artifact)
        clone = ConvHeavy()
        clone.load_state_dict({name: value.float() for name, value in restored.items()})
        score = accuracy(clone, x_test, y_test)
        size = ModelCompressor.artifact_bytes(artifact, "zip")
        containers = per_container(artifact, fp32_bytes, spec["kwargs"])
        row = {
            "setting": f"{label}, trained through the quantiser",
            "bytes_by_container": containers,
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
        "task": (
            "MNIST conv-dominant net: 16, 32 and 48 channels of 3x3, pooled to 3x3, "
            "432-weight head"
        ),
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
    name = f"conv_dominant{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_CONV_DOMINANT = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
