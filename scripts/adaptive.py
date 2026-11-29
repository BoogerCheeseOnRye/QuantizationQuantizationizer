"""Per-layer thresholds against one global threshold.

The codec normally uses a single relative cut-off for every tensor. ``threshold="auto"``
lets each tensor pick its own from a grid, subject to spending no more bits than the
reference threshold would spend on that tensor. That constraint makes the result
guaranteed: no layer is larger, and no layer is worse under the allocator's own
objective, than at the reference.

The objective matters, so both are measured:
    sse     minimise squared error per layer (the usual distortion measure)
    cosine  minimise one minus the layer's cosine similarity

    python scripts/adaptive.py
    python scripts/adaptive.py --mandala ../mandala-gnn

Writes docs/data/adaptive.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from weight_sharing import AUTO_OBJECTIVES, AUTO_REFERENCE, ModelCompressor  # noqa: E402


def mlp_models():
    from make_report import build_models

    return [(entry["id"], entry["model"]) for entry in build_models()]


def gnn_models(mandala: Path):
    if not (mandala / "runs").is_dir():
        return []
    models = []
    for run in ("main-chart", "synth-gnn"):
        payload = torch.load(mandala / "runs" / run / "model.pt",
                             map_location="cpu", weights_only=False)
        models.append((f"mandalanet-{run}",
                       {k: v.float() for k, v in payload["state_dict"].items()}))
    return models


def state_of(model):
    if isinstance(model, dict):
        return dict(model)
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def measure(state, threshold, objective="sse"):
    compressor = ModelCompressor(threshold=threshold, auto_objective=objective)
    started = time.perf_counter()
    result = compressor.compress(state)
    seconds = time.perf_counter() - started
    artifact, report = result["artifact"], result["report"]
    metrics = compressor.verify(artifact, state)

    taus = [layer["threshold"] for layer in report["layers"].values()
            if "threshold" in layer]
    return {
        "label": ("global" if not isinstance(threshold, str)
                  else f"auto-{objective}"),
        "threshold": threshold if isinstance(threshold, str) else float(threshold),
        "archive_bytes": report["compressed_bytes"],
        "ratio": round(report["ratio"], 3),
        "bits_per_weight": round(report["bits_per_weight"], 3),
        "sparsity": round(report["sparsity"], 4),
        "cosine": round(metrics["cosine_similarity_encoded"], 4),
        "rmse": round(metrics["rmse_encoded"], 6),
        "encode_seconds": round(seconds, 2),
        "layers": len(taus),
        "thresholds_used": sorted({float(t) for t in taus}),
        "median_threshold": (round(statistics.median(taus), 3) if taus else None),
    }


def delta(base, row, key):
    return round(100 * (row[key] - base[key]) / base[key], 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mandala", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "adaptive.json")
    args = parser.parse_args()

    models = mlp_models() + (gnn_models(args.mandala) if args.mandala else [])
    entries = []
    for model_id, model in models:
        state = state_of(model)
        base = measure(state, AUTO_REFERENCE)
        variants = []
        for objective in AUTO_OBJECTIVES:
            row = measure(state, "auto", objective)
            row["delta_bytes_pct"] = delta(base, row, "archive_bytes")
            row["delta_rmse_pct"] = delta(base, row, "rmse")
            row["delta_cosine_pct"] = delta(base, row, "cosine")
            row["cost_ratio"] = round(row["encode_seconds"] / max(base["encode_seconds"], 1e-6), 1)
            variants.append(row)
            print(f"{model_id:<22} {row['label']:<12} "
                  f"bytes {row['delta_bytes_pct']:+6.2f}%  rmse {row['delta_rmse_pct']:+6.2f}%  "
                  f"cosine {row['delta_cosine_pct']:+6.2f}%  taus {row['thresholds_used']}")
        entries.append({"id": model_id, "tensors": len(state), "base": base,
                        "variants": variants})

    data = {
        "reference_threshold": AUTO_REFERENCE,
        "guarantee": "each layer's chosen threshold spends no more bits, and scores no "
                     "worse under the chosen objective, than the reference threshold",
        "models": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    args.out.with_suffix(".js").write_text("window.BAT_ADAPTIVE = " + json.dumps(data) + ";\n")
    print(f"wrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
