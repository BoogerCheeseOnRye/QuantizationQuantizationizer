#!/usr/bin/env python3
"""Score decode work instead of decode time, so the score can be reproduced.

Section 5.27 showed W_D moving by 2.5x between runs of the same code, because it divides
by log10(T + 1) and T is wall-clock. That makes the published score a measurement of the
machine's load as much as of the codec. This probe keeps the structure of W_D and replaces
its time term with a *count*: how many elementary decode steps the codec performs.

The count is derived from the archive itself, not from a stopwatch:

* ternary and codebook layers decode one Huffman symbol per weight;
* sparse layers decode one position symbol per survivor (in 255-chunks) plus one value each;
* raw layers copy one float per parameter;
* the gzip reference decodes one symbol per output byte.

W_work = gain * log10(1 + W_ref) / log10(1 + W), where W is that count. It is exactly
reproducible: same archive, same number, every machine, every run. What it gives up is
constant factors — a table lookup and a range-coder shift are both "one step" here — so it
measures work, not seconds, and the two differ by whatever the implementation costs.

Writes docs/data/work_score.json (and a .js twin).

Usage:
    python scripts/work_probe.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from example import create_test_model  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CANDIDATES: List[Dict[str, object]] = [
    {"mode": "ternary", "threshold": 0.1},
    {"mode": "ternary", "threshold": 0.3},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "codebook", "codebook_size": 64},
    {"mode": "sparse", "sparsity": 0.90},
    {"mode": "sparse", "sparsity": 0.95},
]


def decode_work(artifact: Dict[str, object]) -> int:
    """Elementary decode steps implied by the archive, counted from its own metadata."""
    steps = 0
    for layer in artifact["layers"].values():
        kind = layer.get("kind")
        numel = int(layer.get("numel", 0))
        if kind in ("ternary", "codebook"):
            steps += numel
        elif kind == "sparse":
            nnz = int(layer.get("nnz", 0))
            positions = layer.get("position_symbols")
            if isinstance(positions, int):
                steps += positions
            else:
                steps += nnz
            steps += nnz
        else:
            steps += numel
    return steps


def main() -> int:
    model = create_test_model("small")
    state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    fp32_bytes = 4 * sum(int(v.numel()) for v in state.values())
    reference_work = fp32_bytes  # gzip emits one symbol per output byte

    published = {}
    shape_path = DATA / "lossy_shape.json"
    if shape_path.exists():
        published = {
            row["setting"]: row
            for row in json.loads(shape_path.read_text(encoding="utf-8"))["rows"]
        }

    rows = []
    for setting in CANDIDATES:
        compressor = ModelCompressor(**setting)
        artifact = compressor.compress(state)["artifact"]
        work = decode_work(artifact)
        label = f"{setting['mode']} " + str(
            setting.get("threshold")
            or setting.get("codebook_size")
            or setting.get("sparsity")
        )
        prior = published.get(label, {})
        gain_raw = prior.get("gain_raw")
        gain_shape = prior.get("gain_shape")
        factor = math.log10(1 + reference_work) / math.log10(1 + max(work, 1))
        rows.append(
            {
                "setting": label,
                "ratio": round(prior.get("ratio", 0.0), 2),
                "archive_bytes": int(compressor.compress(state)["report"]["compressed_bytes"]),
                "decode_work": work,
                "work_per_weight": round(work / sum(int(v.numel()) for v in state.values()), 3),
                "gain_raw": gain_raw,
                "W_work_raw": None if gain_raw is None else round(gain_raw * factor, 2),
                "W_work_shape": None if gain_shape is None else round(gain_shape * factor, 2),
                "W_wall_raw": prior.get("W_raw"),
            }
        )

    # the two competitors: dequantising a 4-bit weight is one step per weight
    for name in ("RTN-4bit, gzip", "GPTQ-4bit, gzip"):
        prior = published.get(name)
        if not prior:
            continue
        work = sum(int(v.numel()) for v in state.values())
        factor = math.log10(1 + reference_work) / math.log10(1 + max(work, 1))
        rows.append(
            {
                "setting": name,
                "ratio": prior["ratio"],
                "archive_bytes": None,
                "decode_work": work,
                "work_per_weight": 1.0,
                "gain_raw": prior["gain_raw"],
                "W_work_raw": round(prior["gain_raw"] * factor, 2),
                "W_work_shape": round(prior["gain_shape"] * factor, 2),
                "W_wall_raw": prior["W_raw"],
            }
        )

    for row in rows:
        print(
            f"{row['setting']:12s} ratio {row['ratio']:6.2f}x  work {row['decode_work']:>9,} "
            f"({row['work_per_weight']:.3f}/w)  gain {row['gain_raw']}  "
            f"W_work {row['W_work_raw']}  W_wall {row['W_wall_raw']}"
        )

    payload = {
        "definition": (
            "W_D with decode time replaced by a countable number of elementary decode "
            "steps: one Huffman symbol per weight (ternary/codebook), positions plus values "
            "(sparse), one symbol per output byte for the gzip reference."
        ),
        "reference_work": reference_work,
        "rows": rows,
    }
    (DATA / "work_score.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "work_score.js").write_text(
        "window.BAT_WORK = " + json.dumps(payload) + ";\n"
    )
    print(f"wrote {DATA / 'work_score.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
