#!/usr/bin/env python3
"""Is the digit MLP's block win a rule about rows? Same width, four hidden sizes.

§5.67 found one model where the block layer is both smaller and no worse: the digit MLP,
whose 128x784 fc1 is 18.5% smaller for 0.02 points. §5.66's mechanism says the deciding
quantity is weights behind each book, so the same width with more or fewer rows should move the
outcome. This probe trains 784 -> R -> 10 MLPs for R in {32, 64, 96, 256} on MNIST, three seeds
each, and measures the plain codebook against the per-tensor auto guard at bands 1.0 and 2.0.

Writes docs/data/block_rows784{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_rows784_means.json.

Usage:
    python scripts/block_rows784.py --seed 0 --train
    python scripts/block_rows784.py --means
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
CONFIGS = (("plain, K = 16", {}),
           ("block auto", dict(block_policies={"*": "auto"})),
           ("block auto:2", dict(block_policies={"*": "auto:2"})))


class WideMLP(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(784, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def train(hidden: int, digits, seed: int, epochs: int = 3) -> dict:
    torch.manual_seed(seed)
    model = WideMLP(hidden)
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--means", action="store_true")
    args = parser.parse_args()

    if args.means:
        return means()

    digits = dataset()
    rows = []
    for hidden in ROWS:
        cache = ROOT / "tmp" / f"block_rows784_{hidden}{args.tag}.pt"
        if args.train or not cache.exists():
            state = train(hidden, digits, args.seed)
            cache.parent.mkdir(parents=True, exist_ok=True)
            torch.save(state, cache)
        state = torch.load(cache, map_location="cpu", weights_only=True)
        model = WideMLP(hidden)
        model.load_state_dict(state)
        baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
        for label, options in CONFIGS:
            compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
            entry = measure(state, lambda: WideMLP(hidden), digits["x_test"],
                            digits["y_test"], compressor, label, "fc1.weight")
            entry.update({
                "hidden": hidden,
                "parameters": int(sum(value.numel() for value in state.values())),
                "baseline": round(baseline, 2),
                "delta_points": round(entry["accuracy"] - baseline, 2),
            })
            rows.append(entry)
            print(f"  R={hidden:>3} {label:<14} {entry['deflate_bytes']:>7,} B  "
                  f"{entry['accuracy']:.2f}%  {entry['delta_points']:+.2f}  "
                  f"{[n for n, k in entry['kinds'].items() if k == 'codebook-blocks']}")

    payload = {
        "task": "the block policy at 784 weights and four row counts",
        "model": "wide-mlp",
        "seed": args.seed,
        "rows": {f"R={hidden}": {"width": 784} for hidden in ROWS},
        "configs": [label for label, _ in CONFIGS],
        "machine": provenance(),
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"block_rows784{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_ROWS784 = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means() -> int:
    seeds = [json.loads((DATA / f"block_rows784{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["delta_points"] for pick in picks]
        archives.append({
            "hidden": row["hidden"],
            "parameters": row["parameters"],
            "label": row["label"],
            "kinds": row["kinds"],
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "accuracy": round(sum(pick["accuracy"] for pick in picks) / 3, 2),
            "delta_points": round(sum(deltas) / 3, 2),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "baselines": [pick["baseline"] for pick in picks],
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
        })
    payload = {
        "task": seeds[0]["task"] + ", means of three seeds",
        "model": seeds[0]["model"],
        "seeds": [payload["seed"] for payload in seeds],
        "rows": seeds[0]["rows"],
        "configs": seeds[0]["configs"],
        "machine": provenance(),
        "archives": archives,
    }
    path = DATA / "block_rows784_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "block_rows784_means.js").write_text(
        "window.BAT_BLOCK_ROWS784_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
