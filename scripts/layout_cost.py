#!/usr/bin/env python3
"""What the layout costs, and what the redundant fields in it are worth.

§5.49 left one line item: the ~1.2 kB layout JSON. This measures it two ways before any
header is redesigned — what the whole layout costs after compression, and what the fields
that duplicate other fields are worth on their own (`tensor_order`, which the directory
order already encodes; per-layer `name`, which the key already is; `zeros`, which is
`numel - nnz`; `payload_bits`, which is arithmetic in `analyze`).

Neither answer changes an archive by default: a leaner header moves every new archive's
bytes, so it belongs with a version bump, together with the binary field layout, not as a
silent edit to the format every recorded table was measured in.

Writes docs/data/layout_cost.json (and a .js twin).

Usage:
    python scripts/layout_cost.py [--tag NAME]

On a second machine pass --tag: the default name is what the published section quotes.
    python scripts/layout_cost.py --tag e200ha     # writes layout_cost_e200ha.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import zlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
MODES = {
    "codebook 16": dict(mode="codebook", codebook_size=16),
    "ternary 0.2": dict(mode="ternary", threshold=0.2),
    "sparse 0.95": dict(mode="sparse", sparsity=0.95),
}
REDUNDANT = ("name", "zeros", "payload_bits")


def layout_blob(artifact) -> bytes:
    """The JSON the archive writes, serialised the same compact way."""
    header = {key: value for key, value in artifact.items() if key != "layers"}
    layers = {name: {key: value for key, value in layer.items()
                     if not torch.is_tensor(value) and key != "code_lengths"}
              for name, layer in artifact["layers"].items()}
    return json.dumps({"header": header, "layers": layers}, sort_keys=True,
                      default=str, separators=(",", ":")).encode()


def lean(artifact):
    """The same archive with the fields that duplicate other fields removed."""
    out = {key: value for key, value in artifact.items() if key != "tensor_order"}
    out["layers"] = {name: {key: value for key, value in layer.items() if key not in REDUNDANT}
                     for name, layer in artifact["layers"].items()}
    return out


def deflate_bytes(artifact) -> int:
    with tempfile.TemporaryDirectory() as tmp:
        return int(ModelCompressor.save(artifact, Path(tmp) / "a.thebat", container="deflate"))


def output_name(tag: str | None) -> str:
    """Reference filename without a tag; ``<name>_<tag>`` on another machine."""
    return f"layout_cost_{tag}" if tag else "layout_cost"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="suffix the output with this name (no leading underscore); "
                             "leaves the reference layout_cost.json untouched")
    args = parser.parse_args()
    name = output_name(args.tag)
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)

    models = []
    for label, build in (("§5.48 conv net", SmallCNN), ("conv-dominant", ConvHeavy)):
        torch.manual_seed(0)
        model = build()
        train(model, data, 3)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        print(f"{label}: {sum(v.numel() for v in state.values()):,} weights")
        entry = {"model": label, "modes": []}
        for mode, kwargs in MODES.items():
            artifact = ModelCompressor(**kwargs).compress(state)["artifact"]
            blob = layout_blob(artifact)
            archive = deflate_bytes(artifact)
            lean_archive = deflate_bytes(lean(artifact))
            row = {
                "mode": mode,
                "archive_bytes": int(archive),
                "layout_raw": len(blob),
                "layout_deflated": len(zlib.compress(blob, 9)),
                "layout_share_percent": round(100 * len(zlib.compress(blob, 9)) / archive, 1),
                "lean_archive_bytes": int(lean_archive),
                "lean_saving_bytes": int(archive - lean_archive),
                "lean_saving_percent": round(100 * (1 - lean_archive / archive), 1),
            }
            entry["modes"].append(row)
            print(f"   {mode:<12} archive {archive:>6,} B  layout {len(blob):>5,} raw / "
                  f"{row['layout_deflated']:>4,} deflated ({row['layout_share_percent']}%)  "
                  f"redundant fields {row['lean_saving_bytes']:>3,} B "
                  f"({row['lean_saving_percent']}%)")
        models.append(entry)

    payload = {
        "task": "layout cost and redundant-field saving, seed 0, 3 epochs",
        "machine": provenance(),
        "note": "layout_deflated is zlib -9 over the compact JSON the archive stores; "
                "lean_* measures the same archive with tensor_order, per-layer name, zeros "
                "and payload_bits removed, both saved in the shipped deflate container",
        "models": models,
    }
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    global_name = "BAT_LAYOUT_COST" + (f"_{args.tag.upper().replace('-', '_')}" if args.tag else "")
    (DATA / f"{name}.js").write_text(f"window.{global_name} = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")


if __name__ == "__main__":
    main()
