#!/usr/bin/env python3
"""An absolute yardstick: does block error relative to the tensor's variance predict the cost?

§5.71 showed the guard's relative-to-plain error tightens as plain improves, so it refuses
exactly where the saving is largest. The candidate replacement is absolute in the only sense
that travels between tensors: the block layer's squared error as a fraction of the tensor's own
variance. This probe recomputes, for every tensor the last four sections trained, the plain
codebook error, the forced block error (16 blocks, budget 0.8), the tensor variance and the
held-out accuracy cost of forcing that layer, across three seeds.

Writes docs/data/block_absolute.json and its .js twin.

Usage:
    python scripts/block_absolute.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from block_rows784 import WideMLP  # noqa: E402
from block_wide import Wide  # noqa: E402
from block_widths_rows import FunnelMLP  # noqa: E402
from conv_task import provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
TAGS = ("", "_s1", "_s2")

# (family, cache stem, width, rows, target, builder)
TENSORS = [
    *(("784", f"block_rows784_{rows}", 784, rows, "fc1.weight",
       (lambda rows=rows: WideMLP(rows))) for rows in (32, 64, 96, 256)),
    *(("funnel", f"block_widths_rows_{width}_{rows}", width, rows, "fc2.weight",
       (lambda width=width, rows=rows: FunnelMLP(width, rows)))
      for width in (384, 96) for rows in (32, 64, 96, 256)),
    *(("wide", f"block_wide_{width}", width, width, "fc1.weight",
       (lambda width=width: Wide(width))) for width in (1024, 2048)),
]


def squared_error(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a.float() - b.float()) ** 2).sum())


def main() -> int:
    digits = dataset()
    rows = []
    for family, stem, width, size, target, build in TENSORS:
        points = []
        for tag in TAGS:
            cache = ROOT / "tmp" / f"{stem}{tag}.pt"
            state = torch.load(cache, map_location="cpu", weights_only=True)
            model = build()
            model.load_state_dict(state)
            baseline = 100 * accuracy(model, digits["x_test"], digits["y_test"])
            weight = state[target].float()
            variance = squared_error(weight, weight.mean())
            plain = ModelCompressor(mode="codebook", codebook_size=16)
            plain_artifact = plain.compress(state)["artifact"]
            plain_state = plain.decompress(plain_artifact)
            blocked = ModelCompressor(mode="codebook", codebook_size=16,
                                      block_policies={target: "16:0.8"})
            blocked_artifact = blocked.compress(state)["artifact"]
            blocked_state = blocked.decompress(blocked_artifact)
            model.load_state_dict(blocked_state)
            scored = 100 * accuracy(model, digits["x_test"], digits["y_test"])
            points.append({
                "err_plain": squared_error(weight, plain_state[target]),
                "err_block": squared_error(weight, blocked_state[target]),
                "variance": variance,
                "delta": scored - baseline,
                "payload": float(blocked_artifact["layers"][target].get("payload_bits", 0)) / 8,
                "payload_plain": float(plain_artifact["layers"][target].get(
                    "payload_bits", 0)) / 8,
            })
            model.load_state_dict(state)

        mean = {key: sum(point[key] for point in points) / len(points) for key in points[0]}
        means = [point["delta"] for point in points]
        rows.append({
            "family": family,
            "width": width,
            "rows": size,
            "tensor": target,
            "weights": int(width * size),
            "err_plain": round(mean["err_plain"], 6),
            "err_block": round(mean["err_block"], 6),
            "variance": round(mean["variance"], 6),
            "block_over_plain": round(mean["err_block"] / mean["err_plain"], 3),
            "nrmse": round((mean["err_block"] / mean["variance"]) ** 0.5, 5),
            "payload_bytes": round(mean["payload"], 1),
            "payload_plain_bytes": round(mean["payload_plain"], 1),
            "saved": round(1 - mean["payload"] / mean["payload_plain"], 4),
            "delta_points": round(mean["delta"], 2),
            "delta_span": round(max(means) - min(means), 2),
        })
        entry = rows[-1]
        print(f"  {family:>6} W={width:>5} R={size:>4}  weights {entry['weights']:>7,}  "
              f"nrmse {entry['nrmse']:.4f}  ratio {entry['block_over_plain']:.2f}  "
              f"Δ {entry['delta_points']:+.2f}")

    payload = {
        "task": "block error relative to tensor variance against the accuracy cost",
        "policy": "16 blocks, budget 0.8, forced",
        "machine": provenance(),
        "seeds": [0, 1, 2],
        "rows": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "block_absolute.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")
    (DATA / "block_absolute.js").write_text("window.BAT_BLOCK_ABSOLUTE = " + json.dumps(payload)
                                            + ";\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
