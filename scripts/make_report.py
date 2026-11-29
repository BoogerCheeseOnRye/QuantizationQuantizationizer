#!/usr/bin/env python3
"""Measure the compressor and write the dataset behind the docs pages.

Runs a configuration grid on two models (one randomly initialised, one trained),
checks the archive round trip, and writes:

    docs/data/results.json   machine-readable measurements
    docs/data/results.js     the same data as ``window.BAT_RESULTS`` for the
                             static pages (so they also work from file://)

Usage:
    python scripts/make_report.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Mapping

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import (  # noqa: E402
    bit_budget,
    channel_optimal_scale,
    code_length_histogram,
    cosine_similarity,
    huffman_efficiency,
    rmse,
    scale_ablation,
    ternary_rmse,
)
from example import create_test_model  # noqa: E402
from quantization import OneBitQuantizer, StructuredPruner  # noqa: E402
from weight_sharing import HuffmanCoder, ModelCompressor  # noqa: E402

CONFIGS: List[Dict] = [
    {"mode": "ternary", "threshold": 0.0, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.05, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.1, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.2, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.3, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.5, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.7, "prune_ratio": 0.0},
    {"mode": "ternary", "threshold": 0.1, "prune_ratio": 0.25},
    {"mode": "ternary", "threshold": 0.1, "prune_ratio": 0.5},
    {"mode": "ternary", "threshold": 0.1, "prune_ratio": 0.75},
    {"mode": "codebook", "codebook_size": 4},
    {"mode": "codebook", "codebook_size": 8},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "codebook", "codebook_size": 32},
    {"mode": "codebook", "codebook_size": 64},
]


def train_mlp(steps: int = 600, seed: int = 1) -> tuple[nn.Module, float]:
    """Distil a random teacher into a 3-layer MLP on synthetic inputs.

    This is not a benchmark task; it exists to produce weight statistics that
    look like a trained network rather than fresh initialisation.
    """
    torch.manual_seed(seed)
    teacher = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 16))
    inputs = torch.randn(256, 16)
    with torch.no_grad():
        targets = teacher(inputs)

    student = nn.Sequential(
        nn.Linear(16, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 16),
    )
    optimiser = torch.optim.Adam(student.parameters(), lr=3e-3)
    loss = torch.tensor(float("nan"))
    for _ in range(steps):
        optimiser.zero_grad()
        loss = torch.nn.functional.mse_loss(student(inputs), targets)
        loss.backward()
        optimiser.step()
    student.eval()
    return student, float(loss.item())


def build_models():
    random_mlp = create_test_model("small")

    trained_mlp, final_loss = train_mlp()

    return [
        {
            "id": "mlp_random",
            "label": "MLP, default initialisation",
            "description": (
                "256-512-512-256 with LayerNorm, parameters drawn from PyTorch's "
                "default initialisation. Near worst case for an entropy coder: the "
                "weights are close to uniform, so the ternary symbol distribution is "
                "not very skewed."
            ),
            "model": random_mlp,
            "params": sum(p.numel() for p in random_mlp.parameters()),
            "extra": {},
        },
        {
            "id": "mlp_trained",
            "label": "MLP, trained (distillation)",
            "description": (
                "16-256-256-16 MLP trained for 600 Adam steps to imitate a random "
                "teacher on 256 synthetic inputs. A stand-in for a trained network, "
                "not a benchmark task; final MSE {:.5f}.".format(final_loss)
            ),
            "model": trained_mlp,
            "params": sum(p.numel() for p in trained_mlp.parameters()),
            "extra": {"steps": 600, "final_mse": final_loss},
        },
    ]


def symbolic_statistics(artifact: Mapping) -> Dict:
    """Decode each encoded layer once more to measure Huffman performance."""
    layers = []
    histogram: Dict[int, int] = {}
    total_symbols = 0
    total_bits = 0.0
    total_entropy_lower = 0.0
    for name in artifact["tensor_order"]:
        layer = artifact["layers"][name]
        if layer["kind"] == "raw":
            continue
        count = int(torch.as_tensor(layer["shape"]).prod().item())
        coder = HuffmanCoder(layer["code_lengths"])
        symbols = coder.decode(layer["data"], int(layer["nbits"]), count)
        alphabet = 3 if layer["kind"] == "ternary" else int(layer["codebook"].numel())
        stats = huffman_efficiency(symbols, int(layer["nbits"]), alphabet)
        layers.append({"name": name, **stats, "alphabet": alphabet})
        total_symbols += stats["symbols"]
        total_bits += stats["achieved_bits"]
        total_entropy_lower += stats["lower_bound_bits"]
        for length, occurrences in code_length_histogram({"layers": {name: layer}}).items():
            histogram[length] = histogram.get(length, 0) + occurrences

    return {
        "layers": layers,
        "code_length_histogram": {str(k): v for k, v in sorted(histogram.items())},
        "total_symbols": total_symbols,
        "total_achieved_bits": total_bits,
        "total_entropy_lower_bits": total_entropy_lower,
        "overhead_over_entropy_percent": (
            (total_bits / total_entropy_lower - 1.0) * 100.0
            if total_entropy_lower > 0
            else 0.0
        ),
    }


def analytic_check(model: nn.Module, artifact: Mapping, config: Mapping) -> Dict:
    """Recompute the error from the stored codes and compare with the decode.

    For ternary layers this reproduces the pruning and quantisation, then uses
    ``s* = (q . w) / (q . q)`` to report the headroom of a least-squares scale.
    """
    quantizer = OneBitQuantizer(config.get("threshold", 0.1))
    pruner = StructuredPruner(8)
    prune_ratio = float(config.get("prune_ratio", 0.0))

    predicted = 0.0
    best = 0.0
    numel = 0
    rows = []
    state = model.state_dict()
    for name, layer in artifact["layers"].items():
        if layer["kind"] != "ternary":
            continue
        # The codes are chosen from the pruned weight, but the error that matters
        # is measured against the original (unpruned) tensor, so pruning error is
        # included rather than hidden.
        original = state[name].detach().to(torch.float32)
        coded = original
        if prune_ratio > 0.0:
            coded = pruner.prune_by_saliency(original, prune_ratio)
        ternary, scale = quantizer.quantize_tensor(coded)
        ablation = scale_ablation(original, ternary, scale)
        optimal = channel_optimal_scale(original, ternary)
        predicted += ternary_rmse(original, ternary, scale) ** 2 * original.numel()
        best += ternary_rmse(original, ternary, optimal) ** 2 * original.numel()
        numel += original.numel()
        rows.append({"name": name, **ablation})

    return {
        "predicted_rmse": (predicted / numel) ** 0.5 if numel else 0.0,
        "least_squares_rmse": (best / numel) ** 0.5 if numel else 0.0,
        "numel": numel,
        "layers": rows,
    }


def run_config(model: nn.Module, config: Mapping) -> Dict:
    compressor = ModelCompressor(**config)
    state = model.state_dict()

    encode_start = time.perf_counter()
    result = compressor.compress(state)
    encode_seconds = time.perf_counter() - encode_start
    artifact, report = result["artifact"], result["report"]

    decode_start = time.perf_counter()
    rebuilt = compressor.decompress(artifact)
    decode_seconds = time.perf_counter() - decode_start

    metrics = compressor.verify(artifact, state)

    # Determinism: re-encoding the same weights must produce the same archive.
    second = compressor.compress(state)
    deterministic = ModelCompressor.artifact_bytes(
        second["artifact"]
    ) == ModelCompressor.artifact_bytes(artifact)
    second_state = compressor.decompress(second["artifact"])
    deterministic = deterministic and all(
        torch.equal(rebuilt[name], second_state[name]) for name in rebuilt
    )

    total_numel = sum(t.numel() for t in rebuilt.values())

    layers = []
    for name, layer in artifact["layers"].items():
        original = state[name]
        candidate = rebuilt[name]
        entry = {
            "name": name,
            "kind": layer["kind"],
            "shape": list(original.shape),
            "numel": int(original.numel()),
            "dtype": str(original.dtype).replace("torch.", ""),
            "exact": bool(torch.equal(original, candidate)),
            "cosine": cosine_similarity(original, candidate),
            "rmse": rmse(original, candidate),
        }
        if layer["kind"] != "raw":
            entry.update(
                {
                    "bits": int(layer["payload_bits"]),
                    "bits_per_weight": int(layer["payload_bits"])
                    / max(int(original.numel()), 1),
                    "sparsity": (
                        int(layer["zeros"]) / int(original.numel())
                        if layer["kind"] == "ternary"
                        else 0.0
                    ),
                }
            )
        layers.append(entry)

    # Fidelity over the *encoded* weights. Including exactly-stored biases and
    # LayerNorm parameters inflates cosine similarity (their magnitudes dominate
    # the norm) and dilutes RMSE, so those are reported separately.
    encoded_names = [entry["name"] for entry in layers if entry["kind"] != "raw"]
    encoded_numel = sum(entry["numel"] for entry in layers if entry["kind"] != "raw")
    encoded_sq_error = sum(
        entry["rmse"] ** 2 * entry["numel"]
        for entry in layers
        if entry["kind"] != "raw"
    )
    if encoded_names:
        encoded_original = torch.cat(
            [state[name].detach().float().reshape(-1) for name in encoded_names]
        )
        encoded_rebuilt = torch.cat(
            [rebuilt[name].detach().float().reshape(-1) for name in encoded_names]
        )
        cosine_encoded = cosine_similarity(encoded_original, encoded_rebuilt)
    else:
        cosine_encoded = 1.0

    symbols = symbolic_statistics(artifact)
    budget = bit_budget(artifact)
    analytic = (
        analytic_check(model, artifact, config) if compressor.mode == "ternary" else None
    )

    # Compare the analytic per-layer errors with the errors measured after
    # decoding. Raw tensors are exact for both, so they are excluded.
    relative = None
    if analytic:
        predicted = {row["name"]: row["rmse_stored"] for row in analytic["layers"]}
        gaps = [
            abs(predicted[entry["name"]] - entry["rmse"]) / entry["rmse"]
            for entry in layers
            if entry["kind"] == "ternary" and entry["rmse"] > 0
        ]
        relative = max(gaps) if gaps else 0.0

    return {
        "mode": compressor.mode,
        "config": config,
        "label": config_label(config),
        "archive_bytes": report["compressed_bytes"],
        "fp32_bytes": report["original_bytes"],
        "ratio": report["ratio"],
        "bits_per_weight": report["bits_per_weight"],
        "sparsity": report["sparsity"],
        "encoded_params": report["encoded_params"],
        "total_params": report["total_params"],
        "cosine": cosine_encoded,
        "rmse": (encoded_sq_error / encoded_numel) ** 0.5 if encoded_numel else 0.0,
        "cosine_including_raw": metrics["cosine_similarity"],
        "rmse_including_raw": metrics["rmse"],
        "encoded_numel": encoded_numel,
        "max_abs_error": metrics["max_abs_error"],
        "encode_seconds": encode_seconds,
        "decode_seconds": decode_seconds,
        "weights_per_second": total_numel / max(decode_seconds, 1e-9),
        "bit_budget": budget,
        "huffman": symbols,
        "analytic": analytic,
        "analytic_relative_gap": relative,
        "layers": layers,
        "checks": {
            "deterministic": bool(deterministic),
            "structure_preserved": not metrics["missing"]
            and not metrics["shape_mismatch"],
            "save_load_bit_exact": save_load_check(compressor, artifact, rebuilt, state),
            "raw_tensors_exact": all(
                entry["exact"] for entry in layers if entry["kind"] == "raw"
            ),
            # Not applicable to codebook layers: the no-analytic-model case passes.
            "analytic_error_matches": relative is None or relative < 1e-4,
        },
    }


def save_load_check(compressor: ModelCompressor, artifact, rebuilt, state) -> bool:
    """Save to a real file, reload, decompress, and compare bit for bit."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".thebat", delete=True) as handle:
        compressor.save(artifact, handle.name)
        loaded = ModelCompressor.load(handle.name)
    decoded = compressor.decompress(loaded)
    if set(decoded) != set(rebuilt):
        return False
    return all(torch.equal(decoded[name], rebuilt[name]) for name in decoded)


def config_label(config: Mapping) -> str:
    if config["mode"] == "codebook":
        return f"codebook k={config['codebook_size']}"
    threshold = config.get("threshold", 0.1)
    prune = config.get("prune_ratio", 0.0)
    if prune:
        return f"ternary t={threshold:g} prune={int(prune * 100)}%"
    return f"ternary t={threshold:g}"


def main() -> int:
    models = build_models()
    runs: List[Dict] = []

    for entry in models:
        print(f"\n=== {entry['label']} ({entry['params']:,} params) ===")
        print(f"{'configuration':<32} {'archive':>10} {'ratio':>8} {'bits/w':>7} {'cos':>7} {'rmse':>9}")
        for config in CONFIGS:
            run = run_config(entry["model"], config)
            run["model"] = entry["id"]
            runs.append(run)
            print(
                f"{run['label']:<32} {run['archive_bytes']:>9,}B "
                f"{run['ratio']:>7.2f}x {run['bits_per_weight']:>7.2f} "
                f"{run['cosine']:>7.4f} {run['rmse']:>9.5f}"
            )

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "models": [
            {
                "id": entry["id"],
                "label": entry["label"],
                "description": entry["description"],
                "params": entry["params"],
                "fp32_bytes": sum(
                    t.numel() * t.element_size() for t in entry["model"].state_dict().values()
                ),
                **entry["extra"],
            }
            for entry in models
        ],
        "runs": runs,
    }

    data_dir = ROOT / "docs" / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2)
    (data_dir / "results.json").write_text(text + "\n", encoding="utf-8")
    (data_dir / "results.js").write_text(
        "window.BAT_RESULTS = " + text + ";\n", encoding="utf-8"
    )

    failures = [
        (run["model"], run["label"], key)
        for run in runs
        for key, passed in run["checks"].items()
        if not passed
    ]
    print(f"\nwrote {data_dir / 'results.json'} and results.js ({len(runs)} runs)")
    if failures:
        print("FAILED CHECKS:")
        for failure in failures:
            print("  ", failure)
        return 1
    print("all archive checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
