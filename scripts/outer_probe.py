"""Does another compression layer, or a media container, help the archive?

Two ideas recur when people see a compressed model: wrap the archive in gzip/zstd/xz,
or hide it inside an image or video file. Both are measurable, so this script measures
them on real archives:

    inner      the archive as written (torch.save or the packed container),
    outer      gzip -9, bz2 -9 and lzma -9 over those bytes,
    image      the archive laid out as RGB pixels and stored as a PNG,
    text       base64, i.e. what "save it in a JSON/text file" costs.

A gain on the outer layer would mean the entropy coder left redundancy behind. A loss
means it did its job. Media containers are only tested losslessly: a real video codec is
lossy and would corrupt the payload, which is worth stating rather than measuring.

    python scripts/outer_probe.py
"""
from __future__ import annotations

import base64
import bz2
import gzip
import json
import lzma
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from weight_sharing import ModelCompressor  # noqa: E402
from make_report import build_models  # noqa: E402

SETTINGS = [
    {"mode": "ternary", "threshold": 0.2},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "sparse", "sparsity": 0.95},
]


def png_of(payload: bytes) -> bytes:
    """Store bytes as RGB pixels in a PNG (zlib level 9, no filter)."""
    width = 256
    pixels = np.frombuffer(payload, dtype=np.uint8)
    pad = (-pixels.size) % (3 * width)
    pixels = np.concatenate([pixels, np.zeros(pad, dtype=np.uint8)])
    height = pixels.size // (3 * width)
    image = pixels.reshape(height, width, 3)

    raw = b"".join(b"\x00" + row.tobytes() for row in image)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 9))
        + chunk(b"IEND", b"")
    )


def main() -> None:
    entry = build_models()[0]
    state = {k: v.detach().clone().float() for k, v in entry["model"].state_dict().items()}

    rows = []
    for setting in SETTINGS:
        for container in ("zip", "packed"):
            compressor = ModelCompressor(container=container, **setting)
            artifact = compressor.compress(state)["artifact"]
            tmp = ROOT / "artifacts" / "_outer.tmp"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            compressor.save(artifact, tmp, container=container)
            inner = tmp.read_bytes()
            tmp.unlink()
            base = len(inner)

            variants = {
                "gzip -9": len(gzip.compress(inner, 9)),
                "bz2 -9": len(bz2.compress(inner, 9)),
                "xz -9": len(lzma.compress(inner, preset=9)),
                "png": len(png_of(inner)),
                "base64": len(base64.b64encode(inner)),
            }
            label = f"{setting['mode']} " + str(
                setting.get("threshold") or setting.get("codebook_size") or setting.get("sparsity")
            )
            rows.append(
                {
                    "setting": label,
                    "container": container,
                    "inner_bytes": base,
                    "variants": [
                        {
                            "name": name,
                            "bytes": size,
                            "delta_pct": round(100 * (size - base) / base, 2),
                        }
                        for name, size in variants.items()
                    ],
                }
            )

    payload = {
        "note": (
            "outer layers are measured on the archive bytes; a positive delta is growth. "
            "video is not tested because H.264/H.265 are lossy and would corrupt the payload"
        ),
        "rows": rows,
    }
    out = ROOT / "docs" / "data" / "outer.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_OUTER = " + json.dumps(payload) + ";\n")

    header = "  ".join(f"{n:>9s}" for n in ("gzip", "bz2", "xz", "png", "base64"))
    print(f"{'setting':18s} {'container':8s} {'inner':>9s}  " + header)
    for row in rows:
        sizes = {v["name"]: v for v in row["variants"]}
        print(
            f"{row['setting']:18s} {row['container']:8s} {row['inner_bytes']:>9,}  "
            + "  ".join(f"{sizes[n]['bytes']:>9,}" for n in ("gzip -9", "bz2 -9", "xz -9", "png", "base64"))
        )
        print(
            f"{'':27s}"
            + "  ".join(f"{sizes[n]['delta_pct']:>+8.2f}%" for n in ("gzip -9", "bz2 -9", "xz -9", "png", "base64"))
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
