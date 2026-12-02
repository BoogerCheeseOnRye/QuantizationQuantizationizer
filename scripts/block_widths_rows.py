#!/usr/bin/env python3
"""Does the row rule hold below 784? The same sweep with the block policy on 384/96-wide rows.

§5.69 found the block saving growing with the tensor at 784 wide. If that is weights per book,
a 384- or 96-wide tensor with more rows should show the same trend; if not, 784 is a
precondition and the title should say so. This probe trains funnel MLPs 784 -> FIRST -> R -> 10
for FIRST in {384, 96} and R in {32, 64, 96, 256}, applies the block policy to the
FIRST-wide tensor only (fc2.weight), and reports that tensor's payload beside the whole
archive and the held-out accuracy.

Writes docs/data/block_widths_rows_<first>{,_s1,_s2}.json (each with a .js twin), and from
--means docs/data/block_widths_rows_<first>_means.json.

Usage:
    python scripts/block_widths_rows.py --width 384 --seed 0 --train
    python scripts/block_widths_rows.py --width 384 --means
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from row_archive import measure  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
ROWS = (32, 64, 96, 256)
TARGET = "fc2.weight"
CONFIGS = (("plain, K = 16", {}),
           ("block auto", dict(block_policies={TARGET: "auto"})),
           ("block auto:2", dict(block_policies={TARGET: "auto:2"})))


class FunnelMLP(nn.Module):
    def __init__(self, first: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(784, first)
        self.fc2 = nn.Linear(first, hidden)
        self.fc3 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc3(torch.relu(self.fc2(x)))


def train(first: int, hidden: int, digits, seed: int, epochs: int = 3) -> dict:
    torch.manual_seed(seed)
    model = FunnelMLP(first, hidden)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    x, y = digits["x_train"], digits["y_train"]
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        order = torch.randperm(x.shape[0], generator=generator)
        for start in range(0, x.shape[0], 128):
            batch = order[start: start + 128]
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=(384, 96), default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--means", action="store_true")
    args = parser.parse_args()

    if args.means:
        return means(args.width)

    digits = dataset()
    rows = []
    for hidden in ROWS:
        cache = ROOT / "tmp" / f"block_widths_rows_{args.width}_{hidden}{args.tag}.pt"
        if args.train or not cache.exists():
            state = train(args.width, hidden, digits, args.seed)
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, cache)
        state = torch.load(cache, map_location="cpu", weights_only=True)
        model = FunnelMLP(args.width, hidden)
        model.load_state_dict(state)
        baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
        for label, options in CONFIGS:
            compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
            entry = measure(state, lambda: FunnelMLP(args.width, hidden), digits["x_test"],
                            digits["y_test"], compressor, label, TARGET)
            entry.update({
                "hidden": hidden,
                "width": args.width,
                "parameters": int(sum(value.numel() for value in state.values())),
                "baseline": round(baseline, 2),
                "delta_points": round(entry["accuracy"] - baseline, 2),
            })
            rows.append(entry)
            print(f"  R={hidden:>3} {label:<14} {entry['deflate_bytes']:>7,} B  "
                  f"payload {entry['layer_payload_bytes']:>8,}  {entry['accuracy']:.2f}%  "
                  f"{entry['delta_points']:+.2f}")

    payload = {
        "task": f"the block policy on {args.width}-wide tensors at four row counts",
        "model": "funnel-mlp",
        "width": args.width,
        "target": TARGET,
        "seed": args.seed,
        "rows": {f"R={hidden}": {"width": args.width} for hidden in ROWS},
        "configs": [label for label, _ in CONFIGS],
        "machine": provenance(),
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"block_widths_rows_{args.width}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text(
        "window.BAT_BLOCK_WIDTHS_ROWS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(width: int) -> int:
    seeds = [json.loads((DATA / f"block_widths_rows_{width}{tag}.json").read_text(
        encoding="utf-8")) for tag in ("", "_s1", "_s2")]
    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["delta_points"] for pick in picks]
        archives.append({
            "hidden": row["hidden"],
            "width": row["width"],
            "parameters": row["parameters"],
            "label": row["label"],
            "kinds": row["kinds"],
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "layer_payload_bytes": round(
                sum(pick["layer_payload_bytes"] for pick in picks) / 3, 1),
            "accuracy": round(sum(pick["accuracy"] for pick in picks) / 3, 2),
            "delta_points": round(sum(deltas) / 3, 2),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "baselines": [pick["baseline"] for pick in picks],
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
        })
    payload = {
        "task": seeds[0]["task"] + ", means of three seeds",
        "model": seeds[0]["model"],
        "width": width,
        "target": seeds[0]["target"],
        "seeds": [payload["seed"] for payload in seeds],
        "rows": seeds[0]["rows"],
        "configs": seeds[0]["configs"],
        "machine": provenance(),
        "archives": archives,
    }
    path = DATA / f"block_widths_rows_{width}_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"block_widths_rows_{width}_means.js").write_text(
        "window.BAT_BLOCK_WIDTHS_ROWS_MEANS = " + json.dumps(payload) + ";\n",
        encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
