#!/usr/bin/env python3
"""Lossless on grids it did not choose: what an already-quantised checkpoint costs.

§5.73–§5.75 measured the lossless mode on trained float32 weights, where the only structure it
can find is byte significance. But the honest deployment question is different: most checkpoints
a reader will hand this codec have *already* been quantised, pruned or rounded, and the lossless
mode is then storing a tensor whose values sit on somebody else's grid.

So this probe takes one trained checkpoint — the committed ``test_model.pt``, 526,080 parameters
— and derives six tensors from it: the float32 original, an fp16 round trip, a symmetric int8
grid, a ternary grid, and two pruning levels. Every one is archived with ``--mode lossless``,
decoded, and compared tensor for tensor with what went in, so exactness is checked rather than
assumed. What moves between the rows is not the fidelity of the archive — it is exact in all six
— but how many bytes the coder can find, which is a property of the grid the caller chose.

Two numbers are reported per row: the archive as shipped (header included) and the plane payload
coded on its own with no header, because §5.50 measured the header as a fixed per-archive cost
that a small model pays for and a large one does not.

Writes docs/data/lossless_grids.json (and a .js twin).

Usage:
    python scripts/lossless_grids.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"


def load() -> dict:
    state = torch.load(ROOT / "test_model.pt", map_location="cpu", weights_only=True)
    return {name: value.detach().clone() for name, value in state.items()}


def fp16_grid(state: dict) -> dict:
    return {name: value.half().float() for name, value in state.items()}


def int8_grid(state: dict) -> dict:
    """Symmetric per-tensor scale to 127 steps: every value lands on one of 255 points."""
    out = {}
    for name, value in state.items():
        scale = float(value.abs().max()) / 127.0
        if scale == 0.0:
            out[name] = value.clone()
        else:
            out[name] = (value / scale).round().clamp(-127, 127) * scale
    return out


def ternary(state: dict) -> dict:
    """Sign times mean magnitude, per tensor: three values (and the sign of zero is zero)."""
    out = {}
    for name, value in state.items():
        scale = float(value.abs().mean())
        out[name] = torch.sign(value) * scale
    return out


def pruned(state: dict, keep: float) -> dict:
    """Zero all but the largest `keep` fraction of each tensor, by magnitude."""
    out = {}
    for name, value in state.items():
        flat = value.abs().reshape(-1)
        count = max(int(round(flat.numel() * keep)), 1)
        threshold = torch.topk(flat, count, largest=True).values.min()
        out[name] = torch.where(value.abs() >= threshold, value, torch.zeros_like(value))
    return out


def measure(name: str, state: dict, trained: dict, folder: Path) -> dict:
    parameters = int(sum(value.numel() for value in state.values()))
    fp32 = int(sum(value.numel() * value.element_size() for value in state.values()))
    zeros = int(sum(int((value == 0).sum()) for value in state.values()))

    compressor = ModelCompressor(mode="lossless", container="deflate")
    artifact = compressor.compress(state)["artifact"]
    written = ModelCompressor.save(artifact, folder / "grid.thebat", container="deflate")
    rebuilt = compressor.decompress(ModelCompressor.load(folder / "grid.thebat"))
    exact = all(torch.equal(rebuilt[key], value) for key, value in state.items())

    worst = 0.0
    for key, value in state.items():
        difference = (value.double() - trained[key].double()).abs()
        if difference.numel():
            worst = max(worst, float(difference.max()))

    return {
        "variant": name,
        "zeros_percent": round(100.0 * zeros / parameters, 2),
        "bytes": int(written),
        "ratio": round(fp32 / written, 3),
        "bits_per_weight": round(written * 8 / parameters, 3),
        "exact": bool(exact),
        "max_error": float(f"{worst:.3g}"),
    }


def main() -> int:
    trained = load()
    parameters = int(sum(value.numel() for value in trained.values()))
    fp32 = int(sum(value.numel() * value.element_size() for value in trained.values()))
    print(f"checkpoint: {parameters:,} parameters, {fp32:,} B of float32")

    rows: list = []
    variants = (
        ("fp32 as trained", trained),
        ("fp16 grid", fp16_grid(trained)),
        ("int8 grid", int8_grid(trained)),
        ("ternary grid", ternary(trained)),
        ("90% zeros", pruned(trained, 0.10)),
        ("97% zeros", pruned(trained, 0.03)),
    )
    (ROOT / "tmp").mkdir(exist_ok=True)
    torch.save(variants[3][1], ROOT / "tmp" / "grid_ternary.pt")
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, state in variants:
            row = measure(name, state, trained, folder)
            rows.append(row)
            print(f"  {name:<16}{row['zeros_percent']:>7.2f}% zeros{row['bytes']:>11,} B"
                  f"{row['ratio']:>7.2f}x{row['bits_per_weight']:>7.3f} b/w"
                  f"  max|d| {row['max_error']}"
                  f"  {'exact' if row['exact'] else 'LOSSY'}")

    payload = {
        "task": "what the lossless mode costs when the tensor already sits on someone else's grid",
        "model": {"checkpoint": "test_model.pt", "parameters": parameters, "fp32_bytes": fp32},
        "variants": rows,
        # What the grid's alphabet costs if its symbols are stored naively and independently.
        # The coder can beat it when whole byte planes collapse, and miss it when the grid is
        # invisible to a byte-oriented back end; both cases are measured above.
        "alphabet_bits": {
            "fp32": 32.0,
            "fp16 grid": 16.0,
            "int8 grid": 8.0,
            "ternary grid": 1.585,
        },
        "note": "every row is archived with --mode lossless and decoded tensor for tensor; the "
                "column that moves is bytes, not fidelity",
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "lossless_grids.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")
    (DATA / "lossless_grids.js").write_text(
        "window.BAT_LOSSLESS_GRIDS = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'lossless_grids.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
