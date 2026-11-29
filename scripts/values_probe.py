"""What coding the sparse value stream is worth, with and without the deflate container.

    python scripts/values_probe.py

Compares a sparse archive whose 8-bit values are stored raw against one where they are
Huffman-coded, in both the zip and deflate containers, and times the decode. Writes
docs/data/values.json.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_report import build_models  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

SPARSITIES = (0.90, 0.95, 0.99)
DECODE_RUNS = 21


def entropy_bits(values) -> float:
    counts = np.bincount(np.asarray(values).reshape(-1), minlength=256).astype(np.float64)
    total = counts.sum()
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def timed_pair(plain, plain_artifact, coded, coded_artifact):
    """Decode both archives interleaved.

    Absolute milliseconds move with machine load (section 5.20 documents a 2x swing on
    the same code), so the pair is measured back to back and the ratio is taken per
    repetition; that cancels most of the drift between runs.
    """
    plain.decompress(plain_artifact)
    coded.decompress(coded_artifact)
    raw, coded_ms = [], []
    for _ in range(DECODE_RUNS):
        started = time.perf_counter()
        plain.decompress(plain_artifact)
        raw.append((time.perf_counter() - started) * 1e3)
        started = time.perf_counter()
        coded.decompress(coded_artifact)
        coded_ms.append((time.perf_counter() - started) * 1e3)
    ratio = statistics.median([c / r for r, c in zip(raw, coded_ms)])
    return statistics.median(raw), statistics.median(coded_ms), ratio


def main() -> None:
    entry = build_models()[0]
    state = {k: v.detach().clone().float() for k, v in entry["model"].state_dict().items()}
    fp32_bytes = 4 * sum(int(t.numel()) for t in state.values())
    rows = []

    for sparsity in SPARSITIES:
        plain = ModelCompressor(mode="sparse", sparsity=sparsity)
        coded = ModelCompressor(mode="sparse", sparsity=sparsity, code_values=True)
        plain_artifact = plain.compress(state)["artifact"]
        coded_artifact = coded.compress(state)["artifact"]

        reference = plain.decompress(plain_artifact)
        rebuilt = coded.decompress(coded_artifact)
        assert all(torch.equal(reference[k], rebuilt[k]) for k in reference), sparsity

        # the raw 8-bit values, straight off a sparse layer
        values = torch.cat([
            layer["values"] for layer in plain_artifact["layers"].values()
            if layer.get("kind") == "sparse"
        ]).numpy()
        bits = entropy_bits(values)

        def size(compressor, artifact, container):
            return ModelCompressor.artifact_bytes(artifact, container)

        plain_ms, coded_ms, decode_ratio = timed_pair(
            plain, plain_artifact, coded, coded_artifact
        )
        row = {
            "sparsity": sparsity,
            "values": int(values.size),
            "value_entropy_bits": round(bits, 2),
            "plain_zip": size(plain, plain_artifact, "zip"),
            "coded_zip": size(coded, coded_artifact, "zip"),
            "plain_deflate": size(plain, plain_artifact, "deflate"),
            "coded_deflate": size(coded, coded_artifact, "deflate"),
            "plain_decode_ms": round(plain_ms, 1),
            "coded_decode_ms": round(coded_ms, 1),
            "decode_ratio": round(decode_ratio, 2),
        }
        row["vs_plain_zip"] = round(100 * (row["coded_zip"] - row["plain_zip"]) / row["plain_zip"], 2)
        row["vs_plain_deflate"] = round(
            100 * (row["coded_deflate"] - row["plain_deflate"]) / row["plain_deflate"], 2
        )
        row["ratio_coded_zip"] = round(fp32_bytes / row["coded_zip"], 2)
        rows.append(row)
        print(
            f"sparsity {sparsity}: values {row['values']:,} @ {bits:.2f} bits | "
            f"zip {row['plain_zip']:,} -> {row['coded_zip']:,} ({row['vs_plain_zip']:+.1f}%) | "
            f"deflate {row['plain_deflate']:,} -> {row['coded_deflate']:,} "
            f"({row['vs_plain_deflate']:+.1f}%) | decode {row['plain_decode_ms']:.0f} -> "
            f"{row['coded_decode_ms']:.0f} ms ({row['decode_ratio']:.2f}x)"
        )

    out = ROOT / "docs" / "data" / "values.json"
    payload = {"model": entry.get("name", "mlp-526k"), "rows": rows}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_VALUES = " + json.dumps(payload) + ";\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
