#!/usr/bin/env python3
"""Block codebooks: N contiguous groups of rows, one table per group.

The per-row layer pays one codebook and one Huffman table per row, which §5.63 measured as
1.7× the plain archive at 64 weights a row. Sharing the tables across a group of rows is the
natural repair: adaptivity in N tables instead of one per row. This probe measures it on the
two ends of the width range — the 52k conv net's 64×784 fc1 (where per-row coding wins 13.1%)
and the narrow net's 1,024×64 fc1 (where it loses by 70%) — at block counts from 2 to 64,
each archive decoded and scored, beside the per-row budgets for reference.

Writes docs/data/<output>{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/<output>_means.json through the row-archive meaner.

Usage:
    python scripts/block_archive.py --model narrow --seed 0 --reuse
    python scripts/block_archive.py --model conv --seed 0 --reuse
    python scripts/block_archive.py --model narrow --means --output block_narrow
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

from conv_task import SmallCNN, provenance, train as conv_train  # noqa: E402
from narrow_rows import NarrowMLP, data as narrow_data, train_narrow  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from row_archive import means, measure, row_scales  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
BLOCKS = (2, 4, 8, 16, 32, 64)
# The plain codebook grid the block layer has to beat, not just K = 8 and K = 16.
PLAIN = (8, 16, 24, 32, 48, 64)
ROW_SHARES = (0.7, 0.6)
MODELS = {
    "conv": {"build": SmallCNN, "cache": "conv_grid_state", "target": "fc1.weight"},
    "narrow": {"build": NarrowMLP, "cache": "narrow_state", "target": "fc1.weight"},
}


def inputs(model: str) -> tuple[dict, callable]:
    """The model's dataset and training entry point, both cached like §5.57's probes."""
    if model == "narrow":
        return narrow_data(), train_narrow
    digits = dataset()
    for split in ("x_train", "x_test"):
        digits[split] = digits[split].reshape(-1, 1, 28, 28)
    return digits, None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="conv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train", action="store_true", help="train the weights if not cached")
    parser.add_argument("--reuse", action="store_true", help="load the cached weights")
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="", help="data file prefix (default block_<model>)")
    args = parser.parse_args()
    output = args.output or f"block_{args.model}"

    if args.means:
        return means(output)

    spec = MODELS[args.model]
    build = spec["build"]
    target = spec["target"]
    digits, trainer = inputs(args.model)
    cache = ROOT / "tmp" / f"{spec['cache']}{args.tag}.pt"
    if args.train and not cache.exists():
        if args.model == "narrow":
            model = trainer(digits, args.epochs, args.seed)
        else:
            torch.manual_seed(args.seed)
            model = build()
            conv_train(model, digits, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if not cache.exists():
        print(f"no trained weights at {cache}: pass --train or run the job that trains them "
              f"(seed {args.seed})", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)

    parameters = sum(value.numel() for value in state.values())
    model = build()
    model.load_state_dict(state)
    baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
    print(f"{args.model} seed {args.seed}: {parameters:,} weights, "
          f"FP32 test accuracy {baseline:.2f}%")

    rows = []
    for level in PLAIN:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            f"one codebook, K = {level}", target))
    for count in BLOCKS:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, codebook_blocks=count)
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            f"blocks, {count} of rows, K = 16", target))
    for share in ROW_SHARES:
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={target: share})
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            f"rows {target} at {share:.0%}", target))
    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline, 2)
        print(f"  {row['label']:<30} {row['zip_bytes']:>8,} B zip {row['deflate_bytes']:>8,} B "
              f"deflate  {row['accuracy']:.2f}%  {row['delta_points']:+.2f}  {row['rows_at']}"
              f" {row['block_rows']}")

    payload = {
        "task": f"block codebooks on the {args.model} net",
        "model": args.model,
        "rows": row_scales(state),
        "seed": args.seed,
        "targets": [target],
        "shares": list(ROW_SHARES),
        "levels": list(PLAIN),
        "blocks": list(BLOCKS),
        "machine": provenance(),
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_accuracy": round(baseline, 2),
        "archives": rows,
        "note": ("each archive is decoded and scored; a block layer stores N codebooks and N "
                 "tables instead of one per row, so adaptivity is bought in N"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_ARCHIVE = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
