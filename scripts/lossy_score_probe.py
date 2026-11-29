"""Measure a distortion-matched Weissman score, with distortion defined on the model.

Weissman's ratio term rewards any ratio, and a weight-space distortion is no better: the
first version of this probe used weight RMSE and concluded that pruning 75% of the
weights then 1-bit quantising beats the ternary codec, because deleting small weights
barely moves RMSE while destroying the function. So distortion here is the drift of the
model's own output on held-out inputs, relative to the variance of that output.

The reference family is uniform quantisation at 1-8 bits crossed with magnitude pruning
at 0-95%, each followed by gzip -9: a grid of real lossy codecs. A candidate is scored
against the cheapest reference point that reaches its drift (or better), and the time
factor is Weissman's.

    python scripts/lossy_score_probe.py

Writes docs/data/lossy.json.
"""
from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lossy_score import (  # noqa: E402
    bytes_at_distortion,
    lossy_weissman,
    uniform_quantise,
)
from weight_sharing import ModelCompressor  # noqa: E402
from make_report import build_models  # noqa: E402

REPEATS = 5
BITS = range(1, 9)
PRUNES = (0.0, 0.5, 0.75, 0.9, 0.95)
CANDIDATES = [
    {"mode": "ternary", "threshold": 0.1},
    {"mode": "ternary", "threshold": 0.2},
    {"mode": "ternary", "threshold": 0.3},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "codebook", "codebook_size": 64},
    {"mode": "sparse", "sparsity": 0.90},
    {"mode": "sparse", "sparsity": 0.95},
]


def best_time(fn):
    fn()
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def outputs(model, state, inputs):
    with torch.no_grad():
        model.load_state_dict({k: v.float().clone() for k, v in state.items()})
        return model(inputs).clone()


def drift(model, state, inputs, reference, variance):
    return float(torch.mean((outputs(model, state, inputs) - reference) ** 2).item() / variance)


def pruned_state(state, fraction: float):
    if fraction <= 0:
        return {k: v.clone() for k, v in state.items()}
    flat = torch.cat([v.reshape(-1) for v in state.values()])
    keep = max(int(round(flat.numel() * (1.0 - fraction))), 1)
    threshold = float(flat.abs().kthvalue(flat.numel() - keep + 1).values.item())
    return {k: torch.where(v.abs() >= threshold, v, torch.zeros_like(v)) for k, v in state.items()}


def quantised_state(state, bits: int):
    rebuilt, payloads = {}, []
    for name, tensor in state.items():
        values, payload = uniform_quantise(tensor, bits)
        rebuilt[name] = values.reshape(tensor.shape)
        payloads.append(payload)
    return rebuilt, b"".join(payloads)


def main() -> None:
    entry = build_models()[0]
    model = entry["model"]
    # clone: .float() on a float32 tensor returns the same storage, and load_state_dict
    # would then write the quantised weights back into what we treat as the original.
    state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    first_linear = next(m for m in model.modules() if isinstance(m, torch.nn.Linear))
    in_dim = int(first_linear.in_features)
    inputs = torch.randn(256, in_dim, generator=torch.Generator().manual_seed(999))
    reference = outputs(model, state, inputs)
    variance = float(torch.var(reference).item())
    fp32_bytes = 4 * sum(v.numel() for v in state.values())

    points = []
    for fraction in PRUNES:
        pruned = pruned_state(state, fraction)
        for bits in BITS:
            rebuilt, payload = quantised_state(pruned, bits)
            points.append(
                {
                    "label": f"{bits}-bit, prune {fraction:g}",
                    "drift": round(drift(model, rebuilt, inputs, reference, variance), 6),
                    "bytes": len(gzip.compress(payload, 9)),
                }
            )
    gzip_points = [(p["drift"], p["bytes"]) for p in points]

    raw = b"".join(v.numpy().tobytes() for v in state.values())

    def reference_roundtrip(payload=raw):
        return len(gzip.decompress(gzip.compress(payload, 9)))

    reference_seconds, _ = best_time(lambda: reference_roundtrip(raw))
    raw_gzip = len(gzip.compress(raw, 9))
    weissman_ratio = fp32_bytes / raw_gzip

    rows = []
    for setting in CANDIDATES:
        compressor = ModelCompressor(**setting)
        artifact = compressor.compress(state)["artifact"]
        rebuilt = compressor.decompress(artifact)
        damage = drift(model, rebuilt, inputs, reference, variance)
        encode_seconds, _ = best_time(lambda: compressor.compress(state))
        decode_seconds, _ = best_time(lambda: compressor.decompress(artifact))
        archive_bytes = ModelCompressor.artifact_bytes(artifact)
        rmse = float(
            torch.sqrt(
                torch.mean(
                    (
                        torch.cat([v.reshape(-1) for v in rebuilt.values()])
                        - torch.cat([v.reshape(-1) for v in state.values()])
                    )
                    ** 2
                )
            ).item()
        )

        matched = bytes_at_distortion(gzip_points, damage)
        gain = None if matched is None else matched / archive_bytes
        total = encode_seconds + decode_seconds
        ratio = fp32_bytes / archive_bytes

        rows.append(
            {
                "setting": f"{setting['mode']} "
                + str(setting.get("threshold") or setting.get("codebook_size") or setting.get("sparsity")),
                "drift": round(damage, 6),
                "rmse": round(rmse, 5),
                "archive_bytes": archive_bytes,
                "ratio": round(ratio, 2),
                "reference_bytes_at_drift": None if matched is None else int(matched),
                "gain": None if gain is None else round(gain, 3),
                "total_ms": round(total * 1e3, 1),
                "W_lossy": None if gain is None else round(
                    lossy_weissman(gain, total, reference_seconds), 2
                ),
                "W_weissman": round(
                    lossy_weissman(ratio / weissman_ratio, total, reference_seconds), 2
                ),
            }
        )

    payload = {
        "definition": (
            "W_D = gain * log10(T_ref + 1) / log10(T + 1); gain = bytes_ref(drift) / "
            "archive_bytes at the candidate's output drift; reference is uniform "
            "quantisation x magnitude pruning + gzip -9, scored on the cheapest point "
            "that reaches that drift"
        ),
        "distortion": "MSE(model(x) compressed, model(x) original) / var(model(x) original), 256 held-out inputs",
        "reference": {
            "points": points,
            "fp32_bytes": fp32_bytes,
            "gzip_bytes": raw_gzip,
            "seconds": round(reference_seconds, 5),
        },
        "rows": rows,
    }

    out = ROOT / "docs" / "data" / "lossy.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_LOSSY = " + json.dumps(payload) + ";\n")

    print("reference grid (cheapest per drift):")
    for point in sorted(points, key=lambda p: p["drift"]):
        print(f"   drift {point['drift']:.6f}  {point['bytes']:>9,} B  {point['label']}")
    print(f"gzip on raw fp32: {raw_gzip:,} B")
    for row in rows:
        print(
            f"{row['setting']:14s} drift {row['drift']:.5f}  archive {row['archive_bytes']:>7,}  "
            f"ref@drift {str(row['reference_bytes_at_drift']):>8}  gain {str(row['gain']):>6}  "
            f"W_D {str(row['W_lossy']):>6}  (W {row['W_weissman']})"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
