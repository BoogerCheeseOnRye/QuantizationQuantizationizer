#!/usr/bin/env python3
"""Measure the three roadmap items the paper names.

1. Sparse-index coding (Section 6 asks for it): a real sparse codec, measured at
   90/95/97/99% sparsity, so the ideal-code table becomes an archive figure.
2. Least-squares scales (Section 5.8: "not implemented"): the headroom between
   the mean-magnitude scale and ``s* = (q . w)/(q . q)``, now that it is stored.
3. Delta patches (Section 7.3: "the sharpest open problem"): the cost of
   replaying individual weight edits instead of re-encoding a whole layer.

Writes docs/data/roadmap.json (and a .js twin for the static pages).

Usage:
    python scripts/roadmap.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from make_report import build_models  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

SPARSITIES = (0.90, 0.95, 0.97, 0.99)
SCALE_THRESHOLDS = (0.1, 0.3)
PATCH_SIZES = (1, 10, 100, 1000)


def sparse_rows(state) -> List[Dict[str, float]]:
    rows = []
    for sparsity in SPARSITIES:
        compressor = ModelCompressor(mode="sparse", sparsity=sparsity)
        artifact = compressor.compress(state)["artifact"]
        report = compressor.compress(state)["report"]
        metrics = compressor.verify(artifact, state)
        again = compressor.compress(state)["artifact"]
        rows.append(
            {
                "sparsity": sparsity,
                "archive_bytes": int(report["compressed_bytes"]),
                "ratio": report["ratio"],
                "bits_per_weight": report["bits_per_weight"],
                "cosine": metrics["cosine_similarity_encoded"],
                "rmse": metrics["rmse_encoded"],
                "deterministic": ModelCompressor.artifact_bytes(again)
                == ModelCompressor.artifact_bytes(artifact),
            }
        )
    return rows


def scale_rows(state) -> List[Dict[str, float]]:
    rows = []
    for threshold in SCALE_THRESHOLDS:
        entry: Dict[str, float] = {"threshold": threshold}
        for scale in ("mean", "ls"):
            compressor = ModelCompressor(threshold=threshold, scale=scale)
            artifact = compressor.compress(state)["artifact"]
            metrics = compressor.verify(artifact, state)
            entry[scale] = {
                "rmse": metrics["rmse_encoded"],
                "cosine": metrics["cosine_similarity_encoded"],
                "archive_bytes": int(ModelCompressor.artifact_bytes(artifact)),
            }
        entry["rmse_change_percent"] = (
            entry["ls"]["rmse"] / entry["mean"]["rmse"] - 1.0
        ) * 100.0
        rows.append(entry)
    return rows


def patch_rows(state) -> List[Dict[str, float]]:
    compressor = ModelCompressor(threshold=0.1)
    artifact = compressor.compress(state)["artifact"]
    archive_bytes = ModelCompressor.artifact_bytes(artifact)

    name = max(
        (n for n in artifact["tensor_order"] if artifact["layers"][n]["kind"] != "raw"),
        key=lambda n: int(artifact["layers"][n]["numel"]),
    )
    layer = artifact["layers"][name]
    decoded = compressor._decode_layer(layer).reshape(-1)
    total = int(layer["numel"])

    rows = []
    generator = torch.Generator().manual_seed(0)
    for k in PATCH_SIZES:
        if k > total:
            continue
        indices = torch.randperm(total, generator=generator)[:k].sort().values
        values = decoded[indices] + 0.05
        start = time.perf_counter()
        patch = ModelCompressor.make_patch(artifact, {name: (indices, values)})
        patched = ModelCompressor.apply_patch(artifact, patch)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        applied = compressor._decode_layer(patched["layers"][name]).reshape(-1)
        touched = int((applied != decoded).sum().item())
        rows.append(
            {
                "edits": k,
                "patch_bytes": int(ModelCompressor.artifact_bytes(patch)),
                "patched_archive_bytes": int(ModelCompressor.artifact_bytes(patched)),
                "base_archive_bytes": int(archive_bytes),
                "layer_bytes": int(torch.as_tensor(layer["data"]).numel()),
                "apply_ms": round(elapsed_ms, 1),
                "positions_changed": touched,
            }
        )
    return {"layer": name, "layer_numel": total, "rows": rows}


def main() -> int:
    payload: Dict[str, object] = {"generated_by": "scripts/roadmap.py", "models": []}
    for entry in build_models():
        state = entry["model"].state_dict()
        payload["models"].append(
            {
                "id": entry["id"],
                "label": entry["label"],
                "params": entry["params"],
                "sparse": sparse_rows(state),
                "scales": scale_rows(state),
                "patches": patch_rows(state),
            }
        )

    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roadmap.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "roadmap.js").write_text(
        "window.BAT_ROADMAP = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )

    for model in payload["models"]:
        print(f"\n== {model['id']} ({model['params']:,} params) ==")
        print("sparse-index coding:")
        for row in model["sparse"]:
            print(
                f"  {row['sparsity'] * 100:>4.0f}% sparsity  {row['archive_bytes']:>8,} B  "
                f"{row['ratio']:6.2f}x  {row['bits_per_weight']:5.2f} b/w  "
                f"cos {row['cosine']:.4f}  deterministic {row['deterministic']}"
            )
        print("least-squares scale:")
        for row in model["scales"]:
            print(
                f"  tau={row['threshold']:<4} rmse {row['mean']['rmse']:.6f} -> "
                f"{row['ls']['rmse']:.6f}  ({row['rmse_change_percent']:+.2f}%)  "
                f"shortfall {100 * (1 - row['ls']['rmse'] / row['mean']['rmse']):.2f}% relative"
            )
        print(f"delta patches (layer {model['patches']['layer']}):")
        for row in model["patches"]["rows"]:
            print(
                f"  {row['edits']:>5} edits  patch {row['patch_bytes']:>6,} B  "
                f"archive {row['base_archive_bytes']:,} -> {row['patched_archive_bytes']:,} B  "
                f"{row['apply_ms']:>6.1f} ms"
            )
    print("\nwrote docs/data/roadmap.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
