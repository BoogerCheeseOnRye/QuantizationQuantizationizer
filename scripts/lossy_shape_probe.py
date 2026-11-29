"""Recompute the distortion-matched score on a scale-invariant distortion axis.

Section 5.21 scores a candidate by the reference bytes needed to reach its *output drift*.
Section 5.25 then showed that drift is dominated by output scale: a classifier kept 90.5%
accuracy at drift 0.950 because its logits were 16.5x too small, and one optimal
rescaling removed 76% of the figure. That makes the distortion axis of W_D suspect, so
this probe recomputes the same score twice — once on raw drift, once on *shape* drift,
the error that remains after the best positive rescaling of the outputs — and reports
where the ranking moves.

    python scripts/lossy_shape_probe.py

Writes docs/data/lossy_shape.json.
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

from competitors import gptq_quantise, rtn_quantise  # noqa: E402
from lossy_score import bytes_at_distortion, lossy_weissman, uniform_quantise  # noqa: E402
from make_report import build_models  # noqa: E402
from steering import shape_drift  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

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
        fn()
        times.append(time.perf_counter() - start)
    return min(times)


def outputs(model, state, inputs):
    with torch.no_grad():
        model.load_state_dict({k: v.float().clone() for k, v in state.items()})
        return model(inputs).clone()


def distortions(model, state, inputs, reference, variance):
    """(raw drift, shape drift, best rescaling factor)."""
    out = outputs(model, state, inputs)
    raw = float(torch.mean((out - reference) ** 2).item() / variance)
    alpha, residual = shape_drift(out, reference)
    return raw, float(residual / variance), float(alpha)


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
    state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    in_dim = int(next(m for m in model.modules() if isinstance(m, torch.nn.Linear)).in_features)
    inputs = torch.randn(256, in_dim, generator=torch.Generator().manual_seed(999))
    reference = outputs(model, state, inputs)
    variance = float(torch.var(reference).item())
    fp32_bytes = 4 * sum(v.numel() for v in state.values())

    points = []
    for fraction in PRUNES:
        pruned = pruned_state(state, fraction)
        for bits in BITS:
            rebuilt, payload = quantised_state(pruned, bits)
            raw, shape, _ = distortions(model, rebuilt, inputs, reference, variance)
            points.append(
                {
                    "label": f"{bits}-bit, prune {fraction:g}",
                    "drift": round(raw, 6),
                    "shape_drift": round(shape, 6),
                    "bytes": len(gzip.compress(payload, 9)),
                }
            )
    raw_points = [(p["drift"], p["bytes"]) for p in points]
    shape_points = [(p["shape_drift"], p["bytes"]) for p in points]

    raw_bytes = b"".join(v.numpy().tobytes() for v in state.values())
    reference_seconds = best_time(lambda: len(gzip.decompress(gzip.compress(raw_bytes, 9))))
    weissman_ratio = fp32_bytes / len(gzip.compress(raw_bytes, 9))

    published = {}
    published_path = ROOT / "docs" / "data" / "lossy.json"
    if published_path.exists():
        published = {
            row["setting"]: row for row in json.loads(published_path.read_text())["rows"]
        }

    rows = []
    for setting in CANDIDATES:
        compressor = ModelCompressor(**setting)
        artifact = compressor.compress(state)["artifact"]
        rebuilt = compressor.decompress(artifact)
        raw, shape, alpha = distortions(model, rebuilt, inputs, reference, variance)
        archive_bytes = ModelCompressor.artifact_bytes(artifact)
        total = best_time(lambda: compressor.compress(state)) + best_time(
            lambda: compressor.decompress(artifact)
        )
        ratio = fp32_bytes / archive_bytes

        def score(drift_value, table):
            matched = bytes_at_distortion(table, drift_value)
            if matched is None:
                return None, None
            gain = matched / archive_bytes
            return gain, lossy_weissman(gain, total, reference_seconds)

        gain_raw, w_raw = score(raw, raw_points)
        gain_shape, w_shape = score(shape, shape_points)
        label = f"{setting['mode']} " + str(
            setting.get("threshold") or setting.get("codebook_size") or setting.get("sparsity")
        )
        rows.append(
            {
                "setting": label,
                "family": "codebook pipeline",
                "ratio": round(ratio, 2),
                "drift": round(raw, 5),
                "shape_drift": round(shape, 5),
                "logit_scale": round(alpha, 3),
                "gain_raw": None if gain_raw is None else round(gain_raw, 3),
                "gain_shape": None if gain_shape is None else round(gain_shape, 3),
                "W_raw": None if w_raw is None else round(w_raw, 2),
                "W_shape": None if w_shape is None else round(w_shape, 2),
                "published_W": (published.get(label) or {}).get("W_lossy"),
            }
        )
        print(
            f"{label:14s} ratio {ratio:6.2f}x  drift {raw:.5f} (shape {shape:.5f}, "
            f"scale {alpha:.2f}x)  W_D raw {str(rows[-1]['W_raw']):>6}  "
            f"shape {str(rows[-1]['W_shape']):>6}  published {str(rows[-1]['published_W']):>6}"
        )

    for name, encode in (
        ("RTN-4bit, gzip", rtn_quantise),
        ("GPTQ-4bit, gzip", gptq_quantise),
    ):
        rebuilt, payload, encode_seconds, decode = encode(model, state, inputs, bits=4)
        raw, shape, alpha = distortions(model, rebuilt, inputs, reference, variance)
        archive_bytes = len(gzip.compress(payload, 9))
        decode_seconds = best_time(decode)
        total = encode_seconds + decode_seconds
        ratio = fp32_bytes / archive_bytes

        def competitor_score(drift_value, table):
            matched = bytes_at_distortion(table, drift_value)
            if matched is None:
                return None, None
            gain = matched / archive_bytes
            return gain, lossy_weissman(gain, total, reference_seconds)

        weight_cosine = float(
            torch.nn.functional.cosine_similarity(
                torch.cat([v.reshape(-1) for v in rebuilt.values()]).to(torch.float64),
                torch.cat([v.reshape(-1) for v in state.values()]).to(torch.float64),
                dim=0,
            )
        )
        gain_raw, w_raw = competitor_score(raw, raw_points)
        gain_shape, w_shape = competitor_score(shape, shape_points)
        rows.append(
            {
                "setting": name,
                "family": "competitor",
                "ratio": round(ratio, 2),
                "drift": round(raw, 5),
                "shape_drift": round(shape, 5),
                "logit_scale": round(alpha, 3),
                "gain_raw": None if gain_raw is None else round(gain_raw, 3),
                "gain_shape": None if gain_shape is None else round(gain_shape, 3),
                "W_raw": None if w_raw is None else round(w_raw, 2),
                "W_shape": None if w_shape is None else round(w_shape, 2),
                "published_W": None,
                "weight_cosine": round(weight_cosine, 5),
                "encode_seconds": round(encode_seconds, 5),
                "decode_seconds": round(decode_seconds, 5),
            }
        )
        print(
            f"{name:18s} ratio {ratio:6.2f}x  drift {raw:.5f} (shape {shape:.5f})  "
            f"W_D raw {str(rows[-1]['W_raw']):>6}  shape {str(rows[-1]['W_shape']):>6}"
        )

    out = ROOT / "docs" / "data" / "lossy_shape.json"
    payload = {
        "definition": (
            "W_D recomputed on a scale-invariant distortion axis: the error remaining "
            "after the best positive rescaling of the outputs, normalised by output variance"
        ),
        "reference": {"points": points, "fp32_bytes": fp32_bytes, "seconds": round(reference_seconds, 5)},
        "weissman_ratio": round(weissman_ratio, 3),
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_LOSSY_SHAPE = " + json.dumps(payload) + ";\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
