#!/usr/bin/env python3
"""The sparse code §6 priced, stored: the payload is reachable and the ratio is not.

§6's Table 121 prices an ideal sparse index — a mask at its entropy h(p0) plus one sign per
survivor — and prints the ratio 32 / (h(p0) + 1 - p0) beside it. Nothing had stored that code.
The archive already contains one: ternary mode is a mask plus a sign, and the rANS payload of
§5.47 charges exactly -log2 p for the symbols it is given. So the table's first two columns can
be turned into a measurement by sweeping the threshold and reading sparsity, payload and archive
size back out of the files.

This probe does that on the 526k-parameter MLP, for a grid of thresholds that brackets 25x, 50x
and 100x, and records per stop:

  sparsity      measured, from the zero counts recorded in the artifact
  ideal         h(p0) + (1 - p0), the rate §6's table assumes, in bits/weight
  payload       measured, rANS bytes plus the frequency tables, in bits/weight
  archive       measured, the packed container
  ratio         fp32 bytes / archive bytes
  non-payload   archive - payload: scales, verbatim tensors and framing, which sparsity cannot touch

Every rANS stream is decoded back and compared to its recorded zero count, and each archive is
decompressed so the cosine is measured on restored weights.

Writes docs/data/sparse_ideal.json (and a .js twin).

Usage:
    python scripts/sparse_ideal.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor, RansCoder  # noqa: E402

DATA = ROOT / "docs" / "data"
MODEL = ROOT / "test_model.pt"

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.85, 0.86, 0.88, 0.9, 0.91, 0.92, 0.95]
ZERO_SYMBOL = 1


def mask_entropy(p0: float) -> float:
    """Bits per weight for a binary mask whose zero fraction is ``p0``."""
    if p0 <= 0.0 or p0 >= 1.0:
        return 0.0
    return -p0 * math.log2(p0) - (1.0 - p0) * math.log2(1.0 - p0)


def main() -> int:
    torch.set_num_threads(1)
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    parameters = int(sum(value.numel() for value in state.values()))
    fp32_bytes = parameters * 4

    rows = []
    for threshold in THRESHOLDS:
        compressor = ModelCompressor(mode="ternary", threshold=threshold, entropy="rans",
                                     container="packed")
        artifact = compressor.compress(state)["artifact"]
        size = ModelCompressor.artifact_bytes(artifact, "packed")

        encoded = zeros = payload_bits = scale_bytes = raw_bytes = 0
        for name, layer in artifact["layers"].items():
            if layer["kind"] == "raw":
                raw_bytes += int(layer["tensor"].numel()) * int(layer["tensor"].element_size())
                continue
            symbols = RansCoder.decode(
                np.asarray(layer["data"], dtype=np.uint8), int(layer["numel"]),
                np.asarray(layer["freqs"], dtype=np.int64))
            # Codes are {-1, 0, +1} stored as {0, 1, 2}, so the zero symbol is index 1.
            if int((symbols == ZERO_SYMBOL).sum()) != int(layer["zeros"]):
                raise ValueError(f"decoded zero count disagrees with the archive on {name}")
            encoded += int(layer["numel"])
            zeros += int(layer["zeros"])
            payload_bits += int(layer["nbits"])
            scale_bytes += int(layer["channels"]) * 4

        p0 = zeros / encoded
        ideal = mask_entropy(p0) + (1.0 - p0)
        payload = payload_bits / 8.0
        other = size - payload - scale_bytes - raw_bytes

        restored = compressor.decompress(artifact)
        cosine = float(torch.nn.functional.cosine_similarity(
            torch.cat([restored[name].float().reshape(-1) for name in state]),
            torch.cat([state[name].float().reshape(-1) for name in state]), dim=0))

        row = {
            "threshold": threshold,
            "sparsity": round(p0, 5),
            "survivors": int(encoded - zeros),
            "ideal_bits_per_weight": round(ideal, 4),
            "payload_bits_per_weight": round(payload_bits / encoded, 4),
            "ideal_payload_bytes": round(ideal * encoded / 8, 1),
            "payload_bytes": round(payload, 1),
            "payload_shortfall_percent": round(100 * (payload_bits / encoded - ideal) / ideal, 2)
            if ideal else 0.0,
            "archive_packed_bytes": int(size),
            "non_payload_bytes": int(round(other + scale_bytes + raw_bytes)),
            "scales_bytes": int(scale_bytes),
            "verbatim_bytes": int(raw_bytes),
            "framing_bytes": int(round(other)),
            "ratio": round(fp32_bytes / size, 2),
            "ideal_ratio": round(fp32_bytes / (ideal * encoded / 8), 1) if ideal else None,
            "cosine": round(cosine, 5),
            "round_trip": True,
        }
        rows.append(row)
        print(f"  tau {threshold:<5} sparsity {p0:6.2%}  ideal {ideal:.4f}  payload "
              f"{payload_bits / encoded:.4f} b/w  archive {size:,} B ({row['ratio']:.2f}x)  "
              f"non-payload {row['non_payload_bytes']:,} B  cos {cosine:.4f}")

    # What the ratio can never pass: the bytes sparsity does not touch, taken at their smallest.
    floor_bytes = min(row["non_payload_bytes"] for row in rows)
    ceiling = fp32_bytes / floor_bytes

    def crossing(level: int) -> dict:
        for index, row in enumerate(rows):
            if row["ratio"] >= level:
                below = rows[index - 1] if index else None
                return {"level": level, "threshold": row["threshold"],
                        "sparsity": row["sparsity"], "ratio": row["ratio"],
                        "cosine": row["cosine"], "archive_packed_bytes": row["archive_packed_bytes"],
                        "between": None if below is None else
                        {"threshold_below": below["threshold"], "sparsity_below": below["sparsity"],
                         "ratio_below": below["ratio"]}}
        return {"level": level, "threshold": None}

    payload = {
        "task": "526k-parameter MLP; the ideal sparse code of §6 stored with the archive's rANS "
                "coder, sparsity read from the artifacts",
        "model_parameters": parameters,
        "fp32_bytes": fp32_bytes,
        "container": "packed",
        "coder": {"name": "rans", "model": "static order-0",
                  "scale_bits": RansCoder.SCALE_BITS},
        "ideal": "h(p0) + (1 - p0) bits per weight, as §6's Table 121 prices it",
        "non_payload_floor_bytes": int(floor_bytes),
        "ratio_ceiling": round(ceiling, 1),
        "crossings": [crossing(level) for level in (25, 50, 100)],
        "rows": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sparse_ideal.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "sparse_ideal.js").write_text("window.BAT_SPARSE_IDEAL = " + json.dumps(payload) + ";\n",
                                          encoding="utf-8")
    print(f"  non-payload floor {floor_bytes:,} B, so the ratio cannot pass {ceiling:.1f}x")
    for entry in payload["crossings"]:
        if entry["threshold"] is None:
            print(f"  {entry['level']}x is never reached")
        else:
            print(f"  {entry['level']}x at sparsity {entry['sparsity']:.2%} "
                  f"(tau {entry['threshold']}), cosine {entry['cosine']}")
    print(f"wrote {DATA / 'sparse_ideal.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
