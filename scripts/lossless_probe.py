#!/usr/bin/env python3
"""What a lossless archive costs: the weights, bit for bit.

Every other mode in this repository rounds the model and reports what the rounding cost.
The shipped ``--mode lossless`` rounds nothing: each tensor is stored whole, its bytes split
into significance planes, and the only saving is what a deflate back end finds in those
planes. This probe measures that on four trained models, writes each archive in all three
containers, decodes it back and compares with ``torch.equal``.

It also puts the paper's near-lossless corner beside the same weights — codebook K = 16,
deflate — so the price of exactness is a number rather than an adjective. The two payload
columns (deflate and xz over the planes) are measured outside the container, with no header,
to price the back end on its own.

Writes docs/data/lossless.json (and a .js twin).

Usage:
    python scripts/lossless_probe.py            # train what is missing, then measure
    python scripts/lossless_probe.py --train    # retrain every model first
"""

from __future__ import annotations

import argparse
import json
import lzma
import sys
import tempfile
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from block_wide import train as train_wide  # noqa: E402
from conv_task import SmallCNN, provenance, train as train_conv  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
TMP = ROOT / "tmp"
SEED = 0


def load_deep() -> dict:
    """The repository's committed checkpoints: linear, conv and normalisation layers."""
    state = torch.load(ROOT / "test_model.pt", map_location="cpu", weights_only=True)
    return {name: value.detach().clone() for name, value in state.items()}


def load_mlp(width: int, digits, train: bool) -> dict:
    cache = TMP / f"lossless_mlp_{width}.pt"
    if train or not cache.exists():
        state = train_wide(width, digits, SEED)
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    return torch.load(cache, map_location="cpu", weights_only=True)


def load_cnn(digits, train: bool, epochs: int = 2) -> dict:
    cache = TMP / "lossless_cnn.pt"
    if train or not cache.exists():
        torch.manual_seed(SEED)
        model = SmallCNN()
        train_conv(
            model,
            {"x_train": digits["x_train"].view(-1, 1, 28, 28), "y_train": digits["y_train"]},
            epochs,
        )
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    return torch.load(cache, map_location="cpu", weights_only=True)


def raw_bytes(state: dict) -> bytes:
    """The tensors as they sit in a float32 checkpoint: byte j of weight i interleaved."""
    return b"".join(
        value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        for value in state.values()
    )


def plane_bytes(state: dict) -> bytes:
    """The same bytes, regrouped so plane j holds byte j of every weight."""
    out = bytearray()
    for value in state.values():
        data = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        out += data.reshape(-1, int(value.element_size())).T.reshape(-1).tobytes()
    return bytes(out)


def coded(data: bytes) -> tuple:
    """deflate and xz over one byte stream, both checked to return it exactly."""
    packed = zlib.compress(data, 9)
    extra = lzma.compress(data, preset=9 | lzma.PRESET_EXTREME)
    assert zlib.decompress(packed) == data
    assert lzma.decompress(extra) == data
    return len(packed), len(extra)


def codec_archive(state: dict, compressor: ModelCompressor, container: str, folder: Path) -> dict:
    """Write the archive, read it back and report its exact size and exactness."""
    result = compressor.compress(state)
    path = folder / "probe.thebat"
    written = ModelCompressor.save(result["artifact"], path, container=container)
    rebuilt = compressor.decompress(ModelCompressor.load(path))
    exact = all(torch.equal(rebuilt[name], value) for name, value in state.items())
    return {"bytes": int(written), "exact": bool(exact)}


def max_abs_error(state: dict, rebuilt: dict) -> float:
    worst = 0.0
    for name, value in state.items():
        difference = (rebuilt[name].double() - value.double()).abs()
        if difference.numel():
            worst = max(worst, float(difference.max()))
    return worst


def measure(name: str, state: dict, folder: Path) -> dict:
    parameters = int(sum(value.numel() for value in state.values()))
    fp32 = int(sum(value.numel() * value.element_size() for value in state.values()))

    archives = {}
    for container in ("zip", "packed", "deflate"):
        compressor = ModelCompressor(mode="lossless", container=container)
        archives[container] = codec_archive(state, compressor, container, folder)

    interleaved_deflate, _ = coded(raw_bytes(state))
    planes = plane_bytes(state)
    planes_deflate, planes_xz = coded(planes)

    lossy = ModelCompressor(mode="codebook", codebook_size=16, container="deflate")
    rebuilt = lossy.decompress(lossy.compress(state)["artifact"])
    lossy_archive = codec_archive(state, lossy, "deflate", folder)

    row = {
        "name": name,
        "parameters": parameters,
        "tensors": len(state),
        "fp32_bytes": fp32,
        "lossless": {
            "zip": archives["zip"]["bytes"],
            "packed": archives["packed"]["bytes"],
            "deflate": archives["deflate"]["bytes"],
            "ratio": round(fp32 / archives["deflate"]["bytes"], 3),
            "bits_per_weight": round(archives["deflate"]["bytes"] * 8 / parameters, 3),
            "interleaved_deflate": interleaved_deflate,
            "planes_deflate": planes_deflate,
            "planes_xz": planes_xz,
            "plane_gain_percent": round(100 * (1 - planes_deflate / interleaved_deflate), 2),
            "exact": all(archive["exact"] for archive in archives.values()),
        },
        "lossy": {
            "label": "codebook K = 16",
            "deflate": lossy_archive["bytes"],
            "ratio": round(fp32 / lossy_archive["bytes"], 3),
            "max_abs_error": max_abs_error(state, rebuilt),
            "exact": lossy_archive["exact"],
        },
    }
    print(
        f"  {name:<22} {parameters:>9,} params  lossless {row['lossless']['deflate']:>9,} B "
        f"({row['lossless']['ratio']:.3f}x)  K=16 {row['lossy']['deflate']:>8,} B "
        f"({row['lossy']['ratio']:.2f}x, max |e| {row['lossy']['max_abs_error']:.2e})  "
        f"planes {row['lossless']['plane_gain_percent']:+.1f}%  exact {row['lossless']['exact']}"
    )
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="retrain every model first")
    args = parser.parse_args()

    digits = dataset()
    models = (
        ("deep MLP, 526k", load_deep()),
        ("MNIST MLP, 96 wide", load_mlp(96, digits, args.train)),
        ("MNIST MLP, 1024 wide", load_mlp(1024, digits, args.train)),
        ("MNIST CNN, 93k", load_cnn(digits, args.train)),
    )

    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for name, state in models:
            rows.append(measure(name, state, Path(folder)))

    payload = {
        "task": "a lossless archive of four trained models",
        "note": (
            "each lossless row is the shipped --mode lossless archive (deflate container, "
            "header included); interleaved_deflate, planes_deflate and planes_xz price the "
            "back end on the payload alone, so they carry no header"
        ),
        "seed": SEED,
        "machine": provenance(),
        "models": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "lossless.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "lossless.js").write_text(
        "window.BAT_LOSSLESS = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'lossless.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
