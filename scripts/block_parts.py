#!/usr/bin/env python3
"""Which tensors carried §5.65's conv win: fc1, or the three small matrices too?

The global block option blocks every encoded tensor. On the conv net that includes conv1
(8 rows), conv2 (16) and fc2 (10), each cut to one-row groups at budget 0.8 — effectively a
codebook per row at a reduced K. This probe separates the contributions: plain, the global
archive, the same setting forced on every tensor through the per-tensor policy, forced on
fc1 alone, and the per-tensor 'auto' guard, all on the same three trainined seeds.

Writes docs/data/block_parts{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_parts_means.json.

Usage:
    python scripts/block_parts.py --seed 0 --reuse
    python scripts/block_parts.py --means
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
from row_archive import means, measure  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CACHE = ROOT / "tmp" / "conv_grid_state"
CONFIGS = (
    ("plain, K = 16", {}),
    ("global blocks 16 @ 0.8", dict(codebook_blocks=16, block_share=0.8)),
    ("policy every tensor @ 0.8", dict(block_policies={"*": "16:0.8"})),
    ("policy fc1 only @ 0.8", dict(block_policies={"fc1.weight": "16:0.8"})),
    ("policy auto", dict(block_policies={"*": "auto"})),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--means", action="store_true")
    parser.add_argument("--output", default="block_parts")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    cache = Path(str(CACHE) + f"{args.tag}.pt")
    if not cache.exists():
        print(f"no trained weights at {cache}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    digits = dataset()
    digits["x_test"] = digits["x_test"].reshape(-1, 1, 28, 28)
    from conv_task import SmallCNN

    model = SmallCNN()
    model.load_state_dict(state)
    baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])

    rows = []
    for label, options in CONFIGS:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
        entry = measure(state, SmallCNN, digits["x_test"], digits["y_test"], compressor,
                        label, "fc1.weight")
        entry["delta_points"] = round(entry["accuracy"] - baseline, 2)
        rows.append(entry)
        blocked = [name for name, kind in entry["kinds"].items()
                   if kind == "codebook-blocks"]
        print(f"  {label:<28} {entry['deflate_bytes']:>7,} B  {entry['accuracy']:.2f}%  "
              f"{entry['delta_points']:+.2f}  blocked {len(blocked)}")

    payload = {
        "task": "which tensors carry the conv net's block win",
        "model": "conv",
        "targets": ["fc1.weight"],
        "shares": [],
        "levels": [16],
        "rows": {"fc1.weight": {"width": 784}},
        "seed": args.seed,
        "machine": provenance(),
        "parameters": int(sum(value.numel() for value in state.values())),
        "baseline_accuracy": round(baseline, 2),
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_PARTS = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
