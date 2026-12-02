#!/usr/bin/env python3
"""The block layer with a budget: per-block K chosen by the row layer's walk.

§5.64 found that grouping rows into blocks without a budget only ever spends bytes, because
the row layer's win at 784 weights was the per-row K, not the shared table. This probe gives
the blocks the mechanism they were missing: every block is fitted at K = 4, 8 and 16, then
walked down against a share of the all-at-16 cost, exactly as the row layer walks its rows.
The tables stay shared, so a block pays one book per group instead of one per row.

Grid: blocks in {8, 16, 32} times budgets in {1.0, 0.9, 0.8, 0.7, 0.6}, with the plain
codebook and the row layer at 70% and 60% as references, on the 52k conv net and the narrow
1,024x64 net. Every archive is decoded and scored.

Writes docs/data/block_budget_<model>{,_s1,_s2}.json (each with a .js twin), and from
--means docs/data/block_budget_<model>_means.json.

Usage:
    python scripts/block_budget.py --model conv --seed 0 --reuse
    python scripts/block_budget.py --model conv --means --output block_budget_conv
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

from block_archive import MODELS, inputs  # noqa: E402
from conv_task import provenance  # noqa: E402
from real_task import accuracy  # noqa: E402
from row_archive import means, measure, row_scales  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
BLOCKS = (8, 16, 32)
BUDGETS = (1.0, 0.9, 0.8, 0.7, 0.6)
PLAIN = (8, 16)
ROW_SHARES = (0.7, 0.6)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="conv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--tag", default="")
    parser.add_argument("--means", action="store_true")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    output = args.output or f"block_budget_{args.model}"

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
            from conv_task import train as conv_train
            conv_train(model, digits, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if not cache.exists():
        print(f"no trained weights at {cache}: pass --train (seed {args.seed})", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    parameters = sum(value.numel() for value in state.values())
    model = build()
    model.load_state_dict(state)
    baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
    print(f"{args.model} seed {args.seed}: {parameters:,} weights, FP32 {baseline:.2f}%")

    rows = []
    for level in PLAIN:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            f"one codebook, K = {level}", target))
    for share in ROW_SHARES:
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={target: share})
        rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                            f"rows {target} at {share:.0%}", target))
    for blocks in BLOCKS:
        for budget in BUDGETS:
            compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                         codebook_blocks=blocks, block_share=budget)
            label = f"blocks {blocks}, budget {budget:.1f}"
            rows.append(measure(state, build, digits["x_test"], digits["y_test"], compressor,
                                label, target))

    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline, 2)
        print(f"  {row['label']:<30} {row['deflate_bytes']:>8,} B  {row['accuracy']:.2f}%  "
              f"{row['delta_points']:+.2f}  {row['block_rows']}")

    payload = {
        "task": f"the block layer with a per-block budget on the {args.model} net",
        "model": args.model,
        "rows": row_scales(state),
        "seed": args.seed,
        "targets": [target],
        "shares": list(ROW_SHARES),
        "levels": list(PLAIN),
        "blocks": list(BLOCKS),
        "budgets": list(BUDGETS),
        "machine": provenance(),
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_accuracy": round(baseline, 2),
        "archives": rows,
        "note": ("each block is fitted at K = 4, 8 and 16 and walked down against the budget; "
                 "the tables stay shared, so the layer allocates rate at block granularity"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_BUDGET = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
