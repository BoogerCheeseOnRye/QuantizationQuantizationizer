"""How fast does an archive decode?

The paper's limitations section said decoding is Python-bound at roughly 3M weights
per second. This script measures the current decoder against the straightforward
reference implementation it replaced, on a real checkpoint and on a large synthetic
layer, so the claim is a number rather than a hunch.

    python scripts/decode_probe.py --mandala ../mandala-gnn

Only ``decode`` is timed: the checkpoint load and the archive build are outside it.
Both decoders must return identical symbols or the run fails, so a speed number can
never come from a decoder that changed the answer.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import HuffmanCoder, ModelCompressor  # noqa: E402

REPEATS = 5


def reference_decode(self, data, nbits: int, count: int) -> np.ndarray:
    """The two-lookup-per-symbol decoder this repository used before the fast path."""
    bits = np.unpackbits(np.asarray(data, dtype=np.uint8).reshape(-1))
    padded = np.concatenate([bits[:nbits], np.zeros(self.max_length, np.uint8)])
    windows = np.zeros(nbits, dtype=np.int64)
    for offset in range(self.max_length):
        windows = (windows << 1) | padded[offset : offset + nbits].astype(np.int64)
    out = np.empty(count, dtype=np.int64)
    position = 0
    for index in range(count):
        window = windows[position]
        out[index] = self._lut_symbol[window]
        position += self._lut_length[window]
    return out


def best_seconds(fn):
    fn()  # warm the caches
    times = []
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def symbols_of(layer) -> int:
    """Symbols an entropy coder has to emit for this layer (raw tensors have no code)."""
    if "nnz" in layer:
        return int(layer["nnz"])
    if "numel" in layer:
        return int(layer["numel"])
    tensor = layer.get("tensor")
    return int(tensor.numel()) if tensor is not None else 0


def time_archive(artifact, label: str, params: int, tensors: int) -> dict:
    compressor = ModelCompressor()
    fast_seconds, fast_state = best_seconds(lambda: compressor.decompress(artifact))

    HuffmanCoder.decode = reference_decode
    try:
        slow_seconds, slow_state = best_seconds(lambda: compressor.decompress(artifact))
    finally:
        HuffmanCoder.decode = fast_decode

    assert all(torch.equal(fast_state[name], slow_state[name]) for name in fast_state), label
    symbols = sum(symbols_of(layer) for layer in artifact["layers"].values())
    return {
        "id": label,
        "params": params,
        "tensors": tensors,
        "symbols": symbols,
        "archive_bytes": ModelCompressor.artifact_bytes(artifact),
        "before_ms": round(slow_seconds * 1e3, 1),
        "after_ms": round(fast_seconds * 1e3, 1),
        "speedup": round(slow_seconds / fast_seconds, 2),
        "before_M_per_s": round(symbols / slow_seconds / 1e6, 2),
        "after_M_per_s": round(symbols / fast_seconds / 1e6, 2),
        "identical": True,
    }


fast_decode = HuffmanCoder.decode


def gnn_state(mandala: Path):
    runs = sorted(p for p in (mandala / "runs").iterdir() if (p / "model.pt").exists())
    run = runs[0]
    payload = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    state = {name: tensor.float() for name, tensor in payload["state_dict"].items()}
    return run.name, state, payload.get("config", {})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mandala", type=Path, default=ROOT.parent / "mandala-gnn")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "decode.json")
    args = parser.parse_args()

    rows = []
    source = {"note": "weights read from a local checkout; no files are copied"}

    if (args.mandala / "runs").is_dir():
        name, state, _ = gnn_state(args.mandala)
        params = sum(int(t.numel()) for t in state.values())
        artifact = ModelCompressor(threshold=0.2).compress(state)["artifact"]
        rows.append(time_archive(artifact, f"gnn-{name}", params, len(state)))
        source.update(
            repo="BoogerCheeseOnRye/mandala-gnn",
            commit=subprocess.run(
                ["git", "-C", str(args.mandala), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip(),
            checkpoint=f"runs/{name}/model.pt",
        )
    else:
        print(f"no mandala checkpoint at {args.mandala}, skipping the real model")

    # A large synthetic layer, to show the fast path on a size where the loop matters.
    generator = torch.Generator().manual_seed(0)
    big = {"w": torch.randn(2048, 2048, generator=generator) * 0.02}
    artifact = ModelCompressor(threshold=0.2).compress(big)["artifact"]
    rows.append(time_archive(artifact, "synthetic-2048x2048", 2048 * 2048, 1))

    payload = {
        "torch": torch.__version__,
        "source": source,
        "method": (
            "decode() only, best of %d runs per decoder; decompress() wraps decode, so "
            "these are end-to-end archive-to-tensors times" % REPEATS
        ),
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n")
    (args.out.with_suffix(".js")).write_text(
        "window.BAT_DECODE = " + json.dumps(payload) + ";\n"
    )
    for row in rows:
        print(
            f"{row['id']:28s} {row['symbols']:>9,} syms  "
            f"{row['before_ms']:8.1f} ms -> {row['after_ms']:8.1f} ms  "
            f"{row['before_M_per_s']:.2f} -> {row['after_M_per_s']:.2f}M/s  "
            f"x{row['speedup']}"
        )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
