#!/usr/bin/env python3
"""The budgeted block layer on a second 784-wide architecture.

§5.65's win came from one 784-wide tensor on a conv net. This probe repeats the same
configurations on the digit MLP's 128x784 fc1, so the 784 line is measured on two model
families with different row counts, and the width effect can be told apart from the
architecture. Accuracy is the held-out metric here, as in §5.65.

Writes docs/data/block_digit{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_digit_means.json.

Usage:
    python scripts/block_digit.py --seed 0 --reuse
    python scripts/block_digit.py --means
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

from conv_task import provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from row_archive import MODELS, means, measure, row_scales  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CONFIGS = (("plain, K = 16", {}),
           ("blocks 16, budget 0.9", dict(codebook_blocks=16, block_share=0.9)),
           ("blocks 16, budget 0.8", dict(codebook_blocks=16, block_share=0.8)),
           ("blocks 16, budget 0.7", dict(codebook_blocks=16, block_share=0.7)),
           ("blocks 32, budget 0.8", dict(codebook_blocks=32, block_share=0.8)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--means", action="store_true")
    parser.add_argument("--output", default="block_digit")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    spec = MODELS["digit"]
    target = spec["targets"][0]
    cache = ROOT / "tmp" / f"{spec['cache']}{args.tag}.pt"
    if not cache.exists():
        print(f"no trained weights at {cache}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    digits = dataset()
    build = spec["build"]
    model = build()
    model.load_state_dict(state)
    baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
    print(f"digit MLP seed {args.seed}: {sum(v.numel() for v in state.values()):,} weights, "
          f"{baseline:.2f}%")

    rows = []
    for label, options in CONFIGS:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            label, target))
    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline, 2)
        print(f"  {row['label']:<24} {row['deflate_bytes']:>7,} B  {row['accuracy']:.2f}%  "
              f"{row['delta_points']:+.2f}  {row['block_rows']}")

    payload = {
        "task": "the budgeted block layer on a second 784-wide tensor",
        "model": "digit",
        "targets": [target],
        "shares": [],
        "levels": [16],
        "rows": row_scales(state),
        "seed": args.seed,
        "configs": [label for label, _ in CONFIGS],
        "machine": provenance(),
        "parameters": int(sum(value.numel() for value in state.values())),
        "baseline_accuracy": round(baseline, 2),
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_DIGIT = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
