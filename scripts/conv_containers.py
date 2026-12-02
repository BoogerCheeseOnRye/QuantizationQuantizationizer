#!/usr/bin/env python3
"""Where a small conv-dominant archive spends its bytes: the code or the container.

§5.49's frontier is measured in the zip container, as every table since §5.31 is, so the
numbers stay comparable. On a 23,002-weight model that choice is not a detail: zip is
``torch.save``, and its per-entry bookkeeping is charged once per tensor whatever the
tensor's size. This probe measures the same two trained models in all three containers and
separates the coded payload from everything the archive spends outside it, so the frontier's
6.16 bits/weight can be attributed rather than asserted.

Writes docs/data/conv_containers.json (and a .js twin).

Usage:
    python scripts/conv_containers.py [--tag NAME]

On a second machine pass --tag: the default name is what the published section
quotes.
    python scripts/conv_containers.py --tag e200ha     # writes conv_containers_e200ha.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
SCHEMES = {
    "codebook 16": dict(mode="codebook", codebook_size=16),
    "codebook 8": dict(mode="codebook", codebook_size=8),
    "ternary 0.2": dict(mode="ternary", threshold=0.2),
}


def output_name(tag: str | None) -> str:
    """Reference filename without a tag; ``<name>_<tag>`` on another machine."""
    return f"conv_containers_{tag}" if tag else "conv_containers"


def measure(state: Dict[str, torch.Tensor], **kwargs) -> Dict[str, float]:
    """Sizes in every container, plus the coded payload and what is left over."""
    compressor = ModelCompressor(**kwargs)
    artifact = compressor.compress(state)["artifact"]
    payload_bits = sum(int(layer["payload_bits"]) for layer in artifact["layers"].values()
                       if layer.get("kind") in ("codebook", "ternary", "sparse"))
    payload = payload_bits / 8
    zip_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
    return {
        "zip_bytes": int(zip_bytes),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "packed_bytes": int(ModelCompressor.artifact_bytes(artifact, "packed")),
        "payload_bytes": round(payload, 1),
        "overhead_bytes": round(zip_bytes - payload, 1),
        "overhead_percent": round(100.0 * (zip_bytes - payload) / zip_bytes, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="suffix the output with this name (no leading underscore); "
                             "leaves the reference conv_containers.json untouched")
    args = parser.parse_args()
    name = output_name(args.tag)
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)

    rows = []
    for label, build, shape in (
        ("§5.48 conv net (kernels 2.39%)", SmallCNN, "16 and 8 channels of 3x3, 64-unit hidden"),
        ("conv-dominant (kernels 81.18%)", ConvHeavy, "16, 32 and 48 channels of 3x3, 432 head"),
    ):
        torch.manual_seed(0)
        model = build()
        train(model, data, 3)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        total = sum(value.numel() for value in state.values())
        fp32_bytes = total * 4
        baseline = accuracy(model, data["x_test"], data["y_test"]) * 100
        print(f"{label}: {total:,} weights, baseline {baseline:.2f}%")
        entry = {
            "model": label,
            "shape": shape,
            "parameters": int(total),
            "tensors": len(state),
            "fp32_bytes": int(fp32_bytes),
            "baseline_accuracy": round(baseline, 2),
            "schemes": [],
        }
        for scheme, kwargs in SCHEMES.items():
            measured = measure(state, **kwargs)
            measured["scheme"] = scheme
            measured["bits_per_weight"] = round(measured["zip_bytes"] * 8 / total, 2)
            measured["packed_bits_per_weight"] = round(measured["packed_bytes"] * 8 / total, 2)
            measured["ratio_zip"] = round(fp32_bytes / measured["zip_bytes"], 2)
            measured["ratio_packed"] = round(fp32_bytes / measured["packed_bytes"], 2)
            entry["schemes"].append(measured)
            print(f"   {scheme:<12} zip {measured['zip_bytes']:>7,} B  deflate {measured['deflate_bytes']:>7,} B"
                  f"  packed {measured['packed_bytes']:>7,} B  payload {measured['payload_bytes']:>8,.0f} B"
                  f"  overhead {measured['overhead_bytes']:>7,.0f} B ({measured['overhead_percent']}%)")
        rows.append(entry)

    payload = {
        "task": "container cost on the same two conv models, seed 0, 3 epochs",
        "machine": provenance(),
        "note": "zip is torch.save, the container every table since §5.31 uses; payload is the "
                "coded bits the format accounts for, and overhead is everything else in the file",
        "models": rows,
    }
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    global_name = "BAT_CONV_CONTAINERS" + (f"_{args.tag.upper().replace('-', '_')}" if args.tag else "")
    (DATA / f"{name}.js").write_text(f"window.{global_name} = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")


if __name__ == "__main__":
    main()
