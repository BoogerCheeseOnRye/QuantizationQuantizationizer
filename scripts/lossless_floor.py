#!/usr/bin/env python3
"""Where a lossless archive's floor is: the entropy of the bytes it stores.

§5.73 measured the shipped lossless mode at 1.15–1.19× and found LZMA under 1% better,
which suggests the back end is not what limits it. This script prices the limit itself: the
order-0 entropy of every byte plane of every tensor, summed into bits per weight. If the
shipped deflate is close to that number there are no bytes left for a better coder to win.

It also adds the transformer §5.73 did not cover (attention and embedding tensors, 29 of
them), and breaks the bound into its four planes: the sign/exponent byte and the three
mantissa bytes, which is where the answer lives.

Writes docs/data/lossless_floor.json (and a .js twin).

Usage:
    python scripts/lossless_floor.py            # trains any model that is not cached
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import provenance  # noqa: E402
from lossless_probe import (  # noqa: E402
    coded, load_cnn, load_deep, load_mlp, plane_bytes,
)
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
TRANSFORMER = ROOT / "tmp" / "transformer_state.pt"


def load_transformer() -> dict:
    state = torch.load(TRANSFORMER, map_location="cpu", weights_only=True)
    return {name: value.detach().clone() for name, value in state.items()}


def plane_entropies(state: dict) -> list:
    """Order-0 entropy of each byte plane, in bits per weight, over the whole model.

    Byte j of a little-endian float32 is plane j for every tensor, so the four numbers
    compare like with like: plane 0 is the low mantissa byte and plane 3 carries the sign
    and the exponent.
    """
    bits = [0.0, 0.0, 0.0, 0.0]
    weights = 0
    for value in state.values():
        if value.dtype != torch.float32:
            raise ValueError(f"the probe expects float32 weights, got {value.dtype}")
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        count = int(value.numel())
        weights += count
        for plane in range(4):
            row = data.reshape(count, 4).T[plane]
            counts = np.bincount(row, minlength=256)
            mass = counts[counts > 0] / row.size
            bits[plane] += float(-(mass * np.log2(mass)).sum()) * count
    return [value / weights for value in bits]


def single_stream(state: dict, folder: Path) -> int:
    """Size of the same archive with one deflate stream over the concatenated planes.

    This is the container §5.73 measured, rebuilt here from the current artifact so the
    comparison in §5.75 is generated rather than quoted: the layer dicts keep the field
    order the old encoder wrote, because the header is JSON and its byte order is part of
    the size.
    """
    compressor = ModelCompressor(mode="lossless", container="deflate")
    artifact = dict(compressor.compress(state)["artifact"])
    layers = {}
    for name, value in state.items():
        whole = value.detach().cpu().contiguous()
        itemsize = int(whole.element_size())
        count = int(whole.numel())
        if count:
            data = whole.reshape(-1).view(torch.uint8).numpy().reshape(count, itemsize).T
            planes = data.reshape(-1).copy()
        else:
            planes = np.zeros(0, dtype=np.uint8)
        layers[name] = {
            "name": name,
            "kind": "planes",
            "shape": tuple(whole.shape),
            "dtype": str(whole.dtype).replace("torch.", ""),
            "numel": count,
            "itemsize": itemsize,
            "planes": torch.from_numpy(planes),
            "payload_bits": itemsize * count * 8,
        }
    artifact["layers"] = layers
    return ModelCompressor.save(artifact, folder / "single.thebat", container="deflate")


def measure(name: str, state: dict, folder: Path) -> dict:
    weights = int(sum(value.numel() for value in state.values()))
    fp32_bytes = 4 * weights
    compressor = ModelCompressor(mode="lossless", container="deflate")
    artifact = compressor.compress(state)["artifact"]
    archive = ModelCompressor.save(artifact, folder / "floor.thebat", container="deflate")
    single = single_stream(state, folder)
    modelled = sum(
        1 for layer in artifact["layers"].values() for coder in layer.get("coders", []) if coder == "rans"
    )
    _, xz_bytes = coded(plane_bytes(state))
    planes = plane_entropies(state)
    bound = sum(planes)

    row = {
        "name": name,
        "parameters": weights,
        "tensors": len(state),
        "fp32_bytes": fp32_bytes,
        "plane_bits": [round(value, 3) for value in planes],
        "mantissa_bits": round(sum(planes[:3]) / 3, 3),
        "entropy_bits_per_weight": round(bound, 3),
        "shipped_bytes": archive,
        "shipped_bits_per_weight": round(archive * 8 / weights, 3),
        "xz_bits_per_weight": round(xz_bytes * 8 / weights, 3),
        "single_stream_bytes": single,
        "single_stream_bits_per_weight": round(single * 8 / weights, 3),
        "single_stream_ratio": round(fp32_bytes / single, 3),
        "rans_planes": modelled,
        "plane_count": int(sum(len(layer.get("coders", [])) for layer in artifact["layers"].values())),
        "ideal_ratio": round(32 / bound, 3),
        "shipped_ratio": round(fp32_bytes / archive, 3),
        "xz_ratio": round(fp32_bytes / xz_bytes, 3),
        "gap_percent": round(100 * (archive * 8 / weights - bound) / (archive * 8 / weights), 2),
        "single_stream_gap_percent": round(
            100 * (single * 8 / weights - bound) / (single * 8 / weights), 2
        ),
        "coding_gain_percent": round(100 * (1 - archive / single), 2),
    }
    print(
        f"  {name:<18} {weights:>9,}  sign/exp {planes[3]:.2f}  mantissa "
        f"{row['mantissa_bits']:.2f}  H0 {bound:.2f}  single {row['single_stream_bits_per_weight']:.2f} "
        f"({row['single_stream_ratio']:.3f}x)  shipped {row['shipped_bits_per_weight']:.2f} "
        f"({row['shipped_ratio']:.3f}x)  gain {row['coding_gain_percent']:.2f}%  "
        f"gap {row['single_stream_gap_percent']:.2f}% -> {row['gap_percent']:.2f}%"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="retrain the MLPs and CNN")
    args = parser.parse_args()

    digits = dataset()
    models = (
        ("deep MLP", load_deep()),
        ("MNIST MLP, 96 wide", load_mlp(96, digits, args.train)),
        ("MNIST MLP, 1024 wide", load_mlp(1024, digits, args.train)),
        ("MNIST CNN", load_cnn(digits, args.train)),
        ("transformer, 242k", load_transformer()),
    )

    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for name, state in models:
            rows.append(measure(name, state, Path(folder)))

    payload = {
        "task": "the order-0 entropy floor of a lossless archive",
        "note": (
            "plane_bits are the four byte-plane entropies in bits per weight (plane 0 is the "
            "low mantissa byte, plane 3 carries sign and exponent); ideal_ratio is 32 bits "
            "over their sum, the best a memoryless coder could do on these bytes. "
            "single_stream_* is the archive with one deflate stream over the concatenated "
            "planes (the back end of section 5.73); shipped_* is the per-plane back end of "
            "section 5.75; coding_gain_percent is how much smaller the latter is"
        ),
        "machine": provenance(),
        "models": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "lossless_floor.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "lossless_floor.js").write_text(
        "window.BAT_LOSSLESS_FLOOR = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'lossless_floor.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
