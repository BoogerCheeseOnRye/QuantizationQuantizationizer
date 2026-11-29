"""What does it cost to read one slice of a compressed tensor?

A Huffman stream cannot be entered in the middle: the length of each code decides where
the next one starts. Recording a ``(symbol index, bit offset)`` pair every few thousand
symbols gives the decoder somewhere to start, at the cost of a few bytes per checkpoint.

This script measures that trade on a 2048x2048 layer:

    overhead   archive bytes added by the checkpoints, against the float32 tensor,
    seek       time to decode a 1,024-weight slice at a random offset,
    full       time to decode the whole layer for the same slice,

and asserts that a seeked slice equals the corresponding part of the full decode.

    python scripts/seek_probe.py
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor  # noqa: E402

SLICE = 1024
TRIALS = 12
INTERVALS = (1024, 4096, 16384)


def best_time(fn, repeats: int = 3):
    fn()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def main() -> None:
    generator = torch.Generator().manual_seed(0)
    state = {"w": torch.randn(2048, 2048, generator=generator) * 0.02}
    weights = int(state["w"].numel())

    plain = ModelCompressor(threshold=0.2)
    base_artifact = plain.compress(state)["artifact"]
    base_bytes = ModelCompressor.artifact_bytes(base_artifact)
    full_seconds, _ = best_time(lambda: plain.decompress(base_artifact))
    reference = plain.decompress(base_artifact)["w"].reshape(-1)

    positions = torch.linspace(0, weights - SLICE, TRIALS).to(torch.int64).tolist()
    rows = [
        {
            "checkpoint_every": 0,
            "checkpoints": 0,
            "overhead_bytes": 0,
            "overhead_pct": 0.0,
            "archive_bytes": base_bytes,
            "seek_ms": round(full_seconds * 1e3, 1),
            "full_ms": round(full_seconds * 1e3, 1),
            "speedup": 1.0,
        }
    ]

    for every in INTERVALS:
        compressor = ModelCompressor(threshold=0.2, checkpoint_every=every)
        artifact = compressor.compress(state)["artifact"]
        archive_bytes = ModelCompressor.artifact_bytes(artifact)
        points = int(artifact["layers"]["w"]["checkpoints"].shape[0])

        for start in positions:
            got = compressor.decompress_slice(artifact, "w", start, start + SLICE)
            assert torch.equal(got, reference[start:start + SLICE]), (every, start)

        timings = []
        for start in positions:
            seconds, _ = best_time(
                lambda s=start: compressor.decompress_slice(artifact, "w", s, s + SLICE),
                repeats=1,
            )
            timings.append(seconds)
        seek = statistics.median(timings)

        overhead = archive_bytes - base_bytes
        rows.append(
            {
                "checkpoint_every": every,
                "checkpoints": points,
                "overhead_bytes": overhead,
                "overhead_pct": round(100 * overhead / (4 * weights), 3),
                "archive_bytes": archive_bytes,
                "seek_ms": round(seek * 1e3, 2),
                "full_ms": round(full_seconds * 1e3, 1),
                "speedup": round(full_seconds / seek, 1),
            }
        )

    payload = {
        "tensor": "2048x2048 float32, ternary tau=0.2",
        "weights": weights,
        "slice_weights": SLICE,
        "method": "median of 12 random offsets, best of 1 run each; slices asserted equal to the full decode",
        "rows": rows,
    }
    out = ROOT / "docs" / "data" / "seek.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_SEEK = " + json.dumps(payload) + ";\n")

    for row in rows:
        print(
            f"every {row['checkpoint_every']:>6}  {row['checkpoints']:>5} cps  "
            f"+{row['overhead_bytes']:>6,} B ({row['overhead_pct']:.2f}%)  "
            f"slice {row['seek_ms']:>7.2f} ms vs full {row['full_ms']:>7.1f} ms  "
            f"x{row['speedup']}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
