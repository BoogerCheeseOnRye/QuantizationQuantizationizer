#!/usr/bin/env python3
"""Store the uncoded float32 side channels as fp16, and measure what it buys.

Section 5.22 found that 18% of the sparse archive is sitting in plain sight: the per-channel
scales, the codebooks and the passthrough tensors (biases, LayerNorm) are float32 and were
never entropy-coded. Section 5.26 coded the sparse value stream; this does the other half.

The float32 payload in these archives is three things per encoded layer — a scale per
output channel, an optional codebook, and, for raw tensors, the tensor itself. None of them
is a weight: they are 1-D side channels whose precision the codec does not need. fp16 halves
each one, is exactly representable for every scale here (no overflow, no reaching the
subnormal range), and changes the broadcast weights not at all.

Opt-in, because it is lossy: `side_dtype="fp16"`, CLI `--side-dtype fp16`. The default path
adds no config key, so every earlier archive stays byte-identical.

Writes docs/data/side_channels.json (and a .js twin).

Usage:
    python scripts/side_probe.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from example import create_test_model  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CASES: List[Dict[str, object]] = [
    {"label": "ternary 0.2", "kwargs": {"mode": "ternary", "threshold": 0.2}},
    {"label": "codebook 16", "kwargs": {"mode": "codebook", "codebook_size": 16}},
    {"label": "sparse 0.90", "kwargs": {"mode": "sparse", "sparsity": 0.90}},
    {"label": "sparse 0.95", "kwargs": {"mode": "sparse", "sparsity": 0.95}},
]


def main() -> int:
    model = create_test_model("small")
    state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    fp32_bytes = 4 * sum(int(v.numel()) for v in state.values())

    rows = []
    for case in CASES:
        entry = {"setting": case["label"], "configurations": []}
        for side in ("fp32", "fp16"):
            for container in ("zip", "deflate"):
                for code_values in ((False, True) if "sparse" in case["label"] else (False,)):
                    compressor = ModelCompressor(
                        side_dtype=side, container=container, code_values=code_values,
                        **case["kwargs"],
                    )
                    result = compressor.compress(state)
                    artifact = result["artifact"]
                    metrics = compressor.verify(artifact, state)
                    size = ModelCompressor.artifact_bytes(artifact, container)
                    entry["configurations"].append(
                        {
                            "side_dtype": side,
                            "container": container,
                            "code_values": bool(code_values),
                            "bytes": int(size),
                            "ratio": round(fp32_bytes / max(size, 1), 2),
                            "cosine": round(metrics["cosine_similarity_encoded"], 6),
                            "rmse": round(metrics["rmse_encoded"], 6),
                        }
                    )
        rows.append(entry)

    for entry in rows:
        baseline = next(
            c for c in entry["configurations"]
            if c["side_dtype"] == "fp32" and c["container"] == "zip" and not c["code_values"]
        )
        for config in entry["configurations"]:
            config["delta_vs_fp32_percent"] = round(
                100.0 * (config["bytes"] - baseline["bytes"]) / baseline["bytes"], 2
            )
            print(
                f"{entry['setting']:12s} {config['side_dtype']} {config['container']:7s} "
                f"values={int(config['code_values'])}: {config['bytes']:>7,} B  "
                f"{config['ratio']:6.2f}x  ({config['delta_vs_fp32_percent']:+.2f}%)  "
                f"cos {config['cosine']:.6f}"
            )

    payload = {
        "model": {"id": "mlp_random", "weights": 526_080, "fp32_bytes": fp32_bytes},
        "field_share": (
            "fp32 side channels are the per-channel scale, the codebook and the passthrough "
            "tensors; they are halved by storing them as fp16 and upcast on decode"
        ),
        "rows": rows,
    }
    (DATA / "side_channels.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "side_channels.js").write_text(
        "window.BAT_SIDE = " + json.dumps(payload) + ";\n"
    )
    print(f"wrote {DATA / 'side_channels.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
