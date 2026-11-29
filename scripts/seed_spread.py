#!/usr/bin/env python3
"""The same frontier three times, to see which claims survive a different seed.

Every accuracy number in Part I is one run of one seed. That is the cheapest objection a reviewer
can make and this paper has never answered it. This script retrains the MNIST classifier on three
seeds and re-measures the six settings that carry the paper's claims: the codebook, ternary and
sparse frontier post-training, and the trained versions of the same three.

It reports each seed, then the spread. A claim survives if the *ordering* survives — e.g. "trained
ternary is better than rounded ternary", "codebook 16 is the near-lossless corner" — not if the
mean happens to be close.

Usage:
    python scripts/seed_spread.py                 # seeds 0, 1, 2
Writes docs/data/seeds.json (and a .js twin).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import accuracy, dataset, drift, train  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
SEEDS = [0, 1, 2]

# (label, compressor kwargs, trained-with)
CONFIGS = [
    ("codebook 16", dict(mode="codebook", codebook_size=16), None),
    ("ternary 0.2", dict(mode="ternary", threshold=0.2), None),
    ("sparse 0.95, full stack", dict(mode="sparse", sparsity=0.95, container="deflate",
                                     code_values=True, side_dtype="fp16"), None),
    ("codebook 16, trained", dict(mode="codebook", codebook_size=16), "codebook"),
    ("ternary 0.2, trained", dict(mode="ternary", threshold=0.2), "ternary"),
    ("sparse 0.95, trained + stack", dict(mode="sparse", sparsity=0.95, container="deflate",
                                          code_values=True, side_dtype="fp16"), "sparse"),
]


def measure(data, state: Dict[str, torch.Tensor], kwargs: Dict[str, object],
            clean) -> Dict[str, object]:
    compressor = ModelCompressor(**kwargs)
    artifact = compressor.compress(state)["artifact"]
    restored = compressor.decompress(artifact)
    from real_task import DigitMLP  # noqa: E402
    clone = DigitMLP()
    clone.load_state_dict({k: v.float() for k, v in restored.items()})
    size = ModelCompressor.artifact_bytes(artifact, kwargs.get("container", "zip"))
    fp32 = sum(v.numel() * 4 for v in state.values())
    return {
        "archive_bytes": int(size),
        "ratio": round(fp32 / size, 2),
        "accuracy": round(accuracy(clone, data["x_test"], data["y_test"]), 4),
        "drift": round(drift(clean, clone, data["x_test"]), 5),
    }


def main() -> int:
    started = time.perf_counter()
    data = dataset()
    per_setting: Dict[str, List[Dict[str, object]]] = {label: [] for label, _, _ in CONFIGS}
    baselines: List[Dict[str, object]] = []

    for seed in SEEDS:
        print(f"seed {seed}")
        dense = train(data, 3, seed=seed)
        state = {k: v.detach().clone() for k, v in dense.state_dict().items()}
        baseline = accuracy(dense, data["x_test"], data["y_test"])
        baselines.append({"seed": seed, "accuracy": round(baseline, 4)})
        print(f"  dense baseline {baseline:.4f}")

        for label, kwargs, trained in CONFIGS:
            if trained is None:
                row = measure(data, state, kwargs, dense)
            else:
                if trained == "codebook":
                    keyword = dict(codebook_size=kwargs.get("codebook_size", 16))
                elif trained == "ternary":
                    keyword = {}
                else:
                    keyword = dict(sparsity=kwargs["sparsity"])
                quantised = train(data, 3, seed=seed, quantised=(trained == "ternary"),
                                  **keyword)
                trained_state = {k: v.detach().clone()
                                 for k, v in quantised.state_dict().items()}
                row = measure(data, trained_state, kwargs, dense)
            row["seed"] = seed
            row["delta"] = round(row["accuracy"] - baseline, 4)
            per_setting[label].append(row)
            print(f"  {label:<30} {row['ratio']:>6.2f}x  acc {row['accuracy']:.4f}  "
                  f"delta {row['delta']:+.4f}")

    summary = []
    for label, rows in per_setting.items():
        deltas = [r["delta"] for r in rows]
        accuracies = [r["accuracy"] for r in rows]
        summary.append({
            "setting": label,
            "seeds": rows,
            "mean_delta": round(sum(deltas) / len(deltas), 4),
            "worst_delta": min(deltas),
            "best_delta": max(deltas),
            "mean_accuracy": round(sum(accuracies) / len(accuracies), 4),
            "spread_accuracy": round(max(accuracies) - min(accuracies), 4),
            "mean_ratio": round(sum(r["ratio"] for r in rows) / len(rows), 2),
        })
        print(f"{label:<32} mean {summary[-1]['mean_delta']:+.4f}  "
              f"range {summary[-1]['worst_delta']:+.4f}..{summary[-1]['best_delta']:+.4f}")

    payload = {
        "task": "MNIST 784-128-10, 3 epochs, Adam 1e-3",
        "seeds": SEEDS,
        "baselines": baselines,
        "rows": summary,
        "elapsed_seconds": round(time.perf_counter() - started),
    }
    (DATA / "seeds.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "seeds.js").write_text("window.BAT_SEEDS = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'seeds.json'} in {payload['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
