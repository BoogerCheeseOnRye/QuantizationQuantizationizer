#!/usr/bin/env python3
"""Does a smaller codebook buy bytes without costing accuracy?

§5.49 measured K = 16 at −0.04 points and K = 8 at −0.21, and then spent its rounds on the
fixed cost. This asks the payload question instead: hold the model, the seed and the task
fixed and sweep the codebook, so the ratio and the accuracy points are read off one curve
rather than across sections measured months apart.

The scheme choice is finite — a handful of K values and the ternary threshold — which is the
same shape as the combinatorial framing in arXiv:2609.37693 (a finite family of low-precision
schemes, chosen to minimise work). That paper is about emulating FP64 matmuls, not about
storing weights, so nothing here replicates it; it is cited for the framing only.

Writes docs/data/codebook_sweep.json (and a .js twin).

Usage:
    python scripts/codebook_sweep.py [--seed 0] [--tag e200ha]

On a second machine pass --tag: the default name is the seed file the published means are built
from, and a re-run on another CPU must not silently replace it.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import cosine, provenance, train  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
SIZES = (4, 8, 16, 32, 64)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--tag", default=None,
                        help="filename suffix for a run that must not replace a seed file, "
                             "without the underscore (--tag e200ha writes "
                             "codebook_sweep_e200ha.json for seed 0 and "
                             "codebook_sweep_e200ha_s1.json for seed 1)")
    args = parser.parse_args()

    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    torch.manual_seed(args.seed)
    model = ConvHeavy()
    train(model, data, args.epochs)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    weights = sum(value.numel() for value in state.values())
    fp32_bytes = weights * 4
    baseline = accuracy(model, x_test, y_test)
    print(f"seed {args.seed}: {weights:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    rows = []
    for size in SIZES:
        compressor = ModelCompressor(mode="codebook", codebook_size=size)
        artifact = compressor.compress(state)["artifact"]
        restored = compressor.decompress(artifact)
        clone = ConvHeavy()
        clone.load_state_dict({name: value.float() for name, value in restored.items()})
        score = accuracy(clone, x_test, y_test)
        row = {
            "codebook_size": size,
            "bits_per_symbol": round(math.log2(size), 2),
            "archive_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
            "ratio": round(fp32_bytes / ModelCompressor.artifact_bytes(artifact, "zip"), 2),
            "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
            "deflate_ratio": round(fp32_bytes / ModelCompressor.artifact_bytes(artifact, "deflate"), 2),
            "accuracy": round(score * 100, 2),
            "delta_points": round((score - baseline) * 100, 2),
            "cosine": round(cosine(state, restored), 5),
        }
        rows.append(row)
        print(f"  K = {size:<3} {row['ratio']:6.2f}x zip  {row['deflate_ratio']:6.2f}x deflate  "
              f"{row['accuracy']:6.2f}%  {row['delta_points']:+6.2f}  cos {row['cosine']:.5f}")

    payload = {
        "task": "conv-dominant codebook sweep, accuracy and bytes at a fixed seed",
        "seed": args.seed,
        "epochs": args.epochs,
        "machine": provenance(),
        "baseline_accuracy": round(baseline * 100, 2),
        "parameters": int(weights),
        "note": "codebook mode only; ratios are FP32 bytes over the archive in zip (the frontier "
                "tables' container) and in deflate (the CLI default), and every row decodes its own "
                "artifact before the accuracy is taken",
        "rows": rows,
    }
    suffix = "" if args.seed == 0 else f"_s{args.seed}"
    tag = f"_{args.tag}{suffix}" if args.tag else suffix
    (DATA / f"codebook_sweep{tag}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"codebook_sweep{tag}.js").write_text(
        "window.BAT_CODEBOOK_SWEEP = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / f'codebook_sweep{tag}.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
