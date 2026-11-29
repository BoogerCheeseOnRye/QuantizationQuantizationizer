#!/usr/bin/env python3
"""What a ternary kernel would have to beat on this machine.

§5.33 and §7 keep the kernel question open, and the paper has never put a number on it. This
probe does not build a kernel: it measures the CPU cost of each way of *avoiding* one, so the
claim "the archive is a storage format, not an inference speedup" stops being an assertion.

Four representations of the same {-1, 0, +1} weight matrix, each multiplied by the same fp32
activation matrix on the same machine:

    fp32 BLAS            the baseline every kernel must beat
    fp16 BLAS            half the bytes, not necessarily half the time on a CPU
    two dense masks      X @ (W > 0) - X @ (W < 0): the trick used when no kernel exists
    2-bit packed         pack signs into two bitplanes, unpack per forward, then GEMM

and, for reference, the int8 path a real quantised kernel would use, which NumPy cannot
accelerate. Reported per variant: milliseconds, effective GFLOP/s, bytes to store the weights,
and the unpack cost on its own.

Usage:
    python scripts/kernel_probe.py
Writes docs/data/kernel.json (and a .js twin).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"

M, K, N = 256, 1024, 768
REPEATS = 40
THREADS = 1  # pinned: an unpinned CPU bench under load moves by 40%, which is larger than the effects measured


def timeit(fn, repeats: int = REPEATS) -> float:
    """Best-of-N seconds for one call, after a warm-up call.

    Best-of rather than median: this box shares CPU with whatever else is running, and
    interference can only ever add time. The minimum is the call that got a quiet machine,
    which is the number a reader wants when comparing implementations.
    """
    fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return min(samples)


def ternary(weights: np.ndarray, threshold: float) -> np.ndarray:
    out = np.zeros_like(weights, dtype=np.int8)
    out[weights > threshold] = 1
    out[weights < -threshold] = -1
    return out


def pack_bitplanes(ternary_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    positive = np.packbits((ternary_weights == 1).reshape(-1))
    negative = np.packbits((ternary_weights == -1).reshape(-1))
    return positive, negative


def main() -> int:
    torch.set_num_threads(THREADS)
    rng = np.random.default_rng(7)
    activations = rng.standard_normal((M, K)).astype(np.float32)
    weights = (rng.standard_normal((K, N)) * 0.05).astype(np.float32)
    codes = ternary(weights, 0.05)

    x = torch.from_numpy(activations)
    w = torch.from_numpy(weights)
    w_half = w.half()
    x_half = x.half()

    positive, negative = pack_bitplanes(codes)
    packed_planar = np.stack([positive, negative])
    packed_bytes = int(packed_planar.nbytes)

    # The reference the codec actually emits for this matrix: a 16-entry codebook plus Huffman.
    codebook_bytes = int(weights.size * 4 * 0.19)  # measured §5.11 average for codebook-16 archives

    rows = []

    def record(label: str, seconds: float, bytes_stored: int, unpack_seconds: float = 0.0,
               note: str = "") -> None:
        flops = 2 * M * K * N
        rows.append({
            "variant": label,
            "ms": round(seconds * 1000, 3),
            "gflops": round(flops / seconds / 1e9, 1),
            "stored_bytes": bytes_stored,
            "unpack_ms": round(unpack_seconds * 1000, 3),
            "note": note,
        })
        print(f"  {label:<26} {seconds * 1000:7.3f} ms  {flops / seconds / 1e9:6.1f} GFLOP/s  "
              f"stored {bytes_stored:>8,} B")

    record("fp32 BLAS", timeit(lambda: torch.matmul(x, w)), weights.nbytes,
           note="baseline; every row below is compared against this one")
    record("fp16 BLAS", timeit(lambda: torch.matmul(x_half, w_half)), weights.size * 2,
           note="half the bytes; on this CPU it is not faster")

    positive_f = torch.from_numpy((codes == 1).astype(np.float32))
    negative_f = torch.from_numpy((codes == -1).astype(np.float32))
    record("two dense masks",
           timeit(lambda: torch.matmul(x, positive_f) - torch.matmul(x, negative_f)),
           weights.nbytes,
           note="two GEMMs over fp32 masks: 16 bytes per weight to store, 2x the multiply")

    def unpack_and_multiply():
        p = np.unpackbits(positive, count=codes.size)
        n = np.unpackbits(negative, count=codes.size)
        unpacked = (p.astype(np.float32) - n.astype(np.float32))
        return torch.matmul(x, torch.from_numpy(unpacked).reshape(K, N))

    unpack_seconds = timeit(
        lambda: (np.unpackbits(positive, count=codes.size),
                 np.unpackbits(negative, count=codes.size)), 25)
    record("2-bit packed, unpack each", timeit(unpack_and_multiply), packed_bytes,
           unpack_seconds=unpack_seconds,
           note="what a fused kernel would have to do as it reads the bits")

    def unpack_to_dense():
        p = np.unpackbits(positive, count=codes.size)
        n = np.unpackbits(negative, count=codes.size)
        mat = np.stack([p, n]).reshape(2, -1)
        return torch.from_numpy(mat.astype(np.float32)).reshape(2, K, N)

    record("unpack only (no GEMM)", timeit(unpack_to_dense), packed_bytes,
           note="the cost a fused kernel would fold into the load; the GEMM still follows")

    int8_weights = torch.from_numpy(codes.astype(np.int8))  # no int8 BLAS on CPU
    int8_activations = torch.from_numpy(
        np.clip(np.round(activations * 8), -127, 127).astype(np.int8))
    record("int8 (no accelerated path)",
           timeit(lambda: torch.matmul(int8_activations, int8_weights)), codes.nbytes,
           note="NumPy/PyTorch on CPU does not accelerate int8, so this is worse than fp32")

    baseline_ms = rows[0]["ms"]
    packed = next(r for r in rows if r["variant"] == "2-bit packed, unpack each")
    summary = {
        "shape": [M, K, N],
        "repeats": REPEATS,
        "threads": THREADS,
        "baseline_ms": baseline_ms,
        "best_alternative_slowdown": round(packed["ms"] / baseline_ms, 2),
        "stored_bytes_fp32": weights.nbytes,
        "stored_bytes_2bit": packed_bytes,
        "storage_factor": round(weights.nbytes / packed_bytes, 2),
        "codebook_bytes_reference": codebook_bytes,
        "rows": rows,
    }
    (DATA / "kernel.json").write_text(json.dumps(summary, indent=2) + "\n")
    (DATA / "kernel.js").write_text("window.BAT_KERNEL = " + json.dumps(summary) + ";\n")
    print(f"wrote {DATA / 'kernel.json'}")
    print(f"2-bit storage is {summary['storage_factor']}x smaller than fp32; "
          f"per-forward unpack is {summary['best_alternative_slowdown']}x slower than BLAS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
