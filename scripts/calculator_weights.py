#!/usr/bin/env python3
"""A calculator stored as weights, and what each encoder does to the arithmetic.

§5.76 put a router in the weights: a linear layer that decides. This probe puts the
arithmetic itself there. Two representations, both exact on their whole domain:

  * addition, as a linear map over concatenated one-hots — 2N weights. The layer's output
    is `a + b` because addition is linear in its operands, so 512 numbers suffice;
  * multiplication, as a bilinear form — an N x N table whose entry (i, j) is `i * j`. For
    one-hot operands the form returns the table entry, so the weights are literally the
    times table.

Each is run over every one of the N^2 operand pairs through each encoder: the archive is
decoded and the arithmetic re-run, so the columns are "pairs that still compute correctly",
not "weights that survived". The question is what exactness costs when the tensor is a
program rather than a model — and whether a codec can be exact by accident.

Writes tmp/calculator_weights.pt so the CLI can archive both tensors, and
docs/data/calculator_weights.json (with a .js twin).

Usage:
    python scripts/calculator_weights.py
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
DOMAIN = 256  # operands 0..255: 65,536 pairs per table


def addition() -> torch.Tensor:
    """`a + b` as a 1 x 2N linear layer over the concatenated one-hot operands."""
    index = torch.arange(DOMAIN, dtype=torch.float32)
    row = torch.cat([index, index]).reshape(1, 2 * DOMAIN)
    return row


def multiplication() -> torch.Tensor:
    """`a * b` as an N x N bilinear table: entry (i, j) is i * j."""
    index = torch.arange(DOMAIN, dtype=torch.float32)
    return torch.outer(index, index)


def addition_outputs(weight: torch.Tensor) -> torch.Tensor:
    """All N^2 sums the layer produces, from concatenated one-hot operands."""
    index = torch.arange(DOMAIN)
    left = torch.nn.functional.one_hot(index.repeat_interleave(DOMAIN), DOMAIN).float()
    right = torch.nn.functional.one_hot(index.repeat(DOMAIN), DOMAIN).float()
    operands = torch.cat([left, right], dim=1)
    return (operands @ weight.reshape(1, -1).T).reshape(-1)


def multiplication_outputs(weight: torch.Tensor) -> torch.Tensor:
    """All N^2 products the bilinear form produces, from one-hot operands."""
    left = torch.nn.functional.one_hot(
        torch.arange(DOMAIN).repeat_interleave(DOMAIN), DOMAIN
    ).float()
    right = torch.nn.functional.one_hot(
        torch.arange(DOMAIN).repeat(DOMAIN), DOMAIN
    ).float()
    return torch.einsum("bi,ij,bj->b", left, weight, right)


def reference(kind: str) -> torch.Tensor:
    index = torch.arange(DOMAIN, dtype=torch.float32)
    if kind == "addition":
        return (index.repeat_interleave(DOMAIN) + index.repeat(DOMAIN)).reshape(-1)
    return (index.repeat_interleave(DOMAIN) * index.repeat(DOMAIN)).reshape(-1)


PLAN = [
    ("lossless", {}),
    ("codebook", {"layer_codebook_sizes": {"table.weight": 256}}),
    ("codebook", {"layer_codebook_sizes": {"table.weight": 16}}),
    ("ternary", {"threshold": 0.0}),
    ("sparse", {"prune_ratio": 0.5}),
]


def measure(name: str, weight: torch.Tensor, outputs, want: torch.Tensor, folder: Path) -> dict:
    state = {"table.weight": weight}
    fp32_bytes = 4 * int(weight.numel())
    rows = []
    for mode, options in PLAN:
        compressor = ModelCompressor(mode=mode, container="deflate", **options)
        artifact = compressor.compress(state)["artifact"]
        size = ModelCompressor.save(artifact, folder / "calc.thebat", container="deflate")
        rebuilt = compressor.decompress(ModelCompressor.load(folder / "calc.thebat"))["table.weight"]
        got = outputs(rebuilt)
        correct = int(torch.isclose(got, want, atol=1e-3).sum())
        rows.append({
            "mode": mode,
            "options": options,
            "bytes": size,
            "ratio": round(fp32_bytes / size, 2),
            "pairs_correct": correct,
            "pairs_total": int(want.numel()),
            "exact_weights": bool(torch.equal(rebuilt.detach(), weight.detach())),
        })
        print(f"  {name:<12} {mode:<9} {json.dumps(options):<45} {size:>8,} B "
              f"{fp32_bytes / size:>6.2f}x  pairs {correct:>6}/{want.numel()}  "
              f"exact {rows[-1]['exact_weights']}")
    return {
        "name": name,
        "shape": list(weight.shape),
        "weights": int(weight.numel()),
        "fp32_bytes": fp32_bytes,
        "distinct_values": int(len(torch.unique(weight))),
        "encoders": rows,
    }


def main() -> int:
    tables = (("addition", addition(), addition_outputs, "a + b"),
              ("multiplication", multiplication(), multiplication_outputs, "a x b"))
    results = []
    with tempfile.TemporaryDirectory() as scratch:
        for name, weight, outputs, label in tables:
            want = reference(name)
            # The unarchived tensor has to be the function before anything is encoded.
            assert torch.allclose(outputs(weight), want, atol=1e-3), name
            row = measure(name, weight, outputs, want, Path(scratch))
            row["operation"] = label
            results.append(row)

    torch.save({"add.weight": addition(), "mul.weight": multiplication()},
               ROOT / "tmp" / "calculator_weights.pt")
    payload = {
        "task": "arithmetic stored as weights: addition as a linear map, multiplication as a table",
        "domain": {"operands": DOMAIN, "pairs_per_table": DOMAIN * DOMAIN},
        "note": (
            "addition is a 1 x 2N layer over concatenated one-hot operands; multiplication "
            "is an N x N bilinear table whose entry (i, j) is i * j. pairs_correct counts "
            "operand pairs whose decoded result still equals the reference, so an encoder "
            "that is exact on the weights is exact on the arithmetic"
        ),
        "tables": results,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "calculator_weights.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "calculator_weights.js").write_text(
        "window.BAT_CALCULATOR = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'calculator_weights.json'} and tmp/calculator_weights.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
