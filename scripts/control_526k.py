#!/usr/bin/env python3
"""Re-measure the 526k control in the container the archive actually ships in.

Table 18 and results.json quote ternary τ = 0.2 at 123,001 B (17.11×) in the zip
container. That container is a torch.save pickle whose byte count moves about a percent
between processes, and the shipped default has been deflate since §5.49, which is
byte-stable. The codes are the same; only the wrapper differs. This script records the
deflate measurement so the README's number has a data file behind it.

Usage:
    python scripts/control_526k.py
"""
from __future__ import annotations

import json
import platform
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bat import build_compressor  # noqa: E402
from local_models import load  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

CHECKPOINT = ROOT / "test_model.pt"
OUT = ROOT / "docs" / "data" / "control_526k.json"
BENCH = Path(tempfile.mkdtemp(prefix="control-526k-"))


def codec(state, mode, threshold, container):
    compressor = build_compressor(mode=mode, threshold=threshold, codebook_size=16,
                                  block_size=8, prune_ratio=0.0, container=container)
    result = compressor.compress(state)
    archive = BENCH / f"control-{mode}-{container}.thebat"
    written = ModelCompressor.save(result["artifact"], archive, container=container)
    return written, result["report"], archive


def main():
    state, aliases = load(CHECKPOINT)
    fp32 = sum(tensor.numel() * tensor.element_size() for tensor in state.values())

    lossless_bytes, _, archive = codec(state, "lossless", 0.0, "deflate")
    restored = ModelCompressor(mode="lossless", container="deflate").decompress(
        ModelCompressor.load(archive))
    exact = all(torch.equal(restored[name], tensor) for name, tensor in state.items())

    ternary_bytes, report, archive = codec(state, "ternary", 0.2, "deflate")
    restored = ModelCompressor(mode="ternary", threshold=0.2, container="deflate").decompress(
        ModelCompressor.load(archive))
    flat = torch.cat([state[name].reshape(-1) for name in sorted(state)])
    coded = torch.cat([restored[name].reshape(-1) for name in sorted(state)])
    cosine = float(torch.dot(flat, coded) / (flat.norm() * coded.norm()))
    payload = {name: layer["payload_bits"] for name, layer in report["layers"].items()
               if layer["kind"] == "ternary"}

    data = {
        "task": "the 526k MLP control in the shipped deflate container",
        "generated_by": "scripts/control_526k.py",
        "checkpoint": CHECKPOINT.name,
        "aliases": aliases,
        "fp32_bytes": fp32,
        "tensors": len(state),
        "parameters": int(sum(tensor.numel() for tensor in state.values())),
        "container_note": (
            "Table 18 and results.json record this configuration in the zip container: "
            "123,001 B, 17.11x. zip is a torch.save pickle whose storage ordering moves "
            "about a percent between processes; deflate has been the shipped default since "
            "section 5.49 and is byte-stable. The payload bits are identical in both."
        ),
        "lossless": {
            "deflate": lossless_bytes,
            "ratio": round(fp32 / lossless_bytes, 4),
            "exact": exact,
        },
        "ternary": {
            "threshold": 0.2,
            "scale": "mean",
            "deflate": ternary_bytes,
            "ratio": round(fp32 / ternary_bytes, 4),
            "zip_published": 123001,
            "zip_published_ratio": 17.108,
            "bits_per_weight": round(8 * ternary_bytes / report["encoded_params"], 4),
            "sparsity": report["sparsity"],
            "payload_bits": payload,
            "cosine_all": round(cosine, 6),
        },
        "machine": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
        },
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({ternary_bytes} B, {data['ternary']['ratio']:.3f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
