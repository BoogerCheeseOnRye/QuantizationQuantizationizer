#!/usr/bin/env python3
"""The same six grids on four checkpoints: is the ordering a property of one model?

§5.83 measured six grids of one checkpoint and reported the ordering as "a fact about this
corpus rather than about floats", which is a limitation, not a result. This probe runs the same
six transforms over the four models the lossless section already uses — the committed deep MLP,
the 96-wide and 1024-wide MNIST MLPs, and the MNIST CNN — so the ordering is either reproduced
four times or contradicted once, and either answer is worth printing.

Nothing about the codec changes: every row is still archived with ``--mode lossless``, decoded
and compared tensor for tensor. Only the tensors differ.

Reads the cached checkpoints from tmp/ (training them if a cache is missing), and writes
docs/data/lossless_grids_models.json (with a .js twin).

Usage:
    python scripts/lossless_grids_models.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from lossless_grids import fp16_grid, int8_grid, measure, pruned, ternary  # noqa: E402
from lossless_probe import load_cnn, load_deep, load_mlp  # noqa: E402

DATA = ROOT / "docs" / "data"
TMP = ROOT / "tmp"


def cached(path: Path, fallback):
    """Use the cache when it is there, so a measurement run needs no training or downloads."""
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=True)
    return fallback()


def models() -> list:
    deep = load_deep()
    mlp96 = cached(TMP / "lossless_mlp_96.pt", None)
    mlp1024 = cached(TMP / "lossless_mlp_1024.pt", None)
    cnn = cached(TMP / "lossless_cnn.pt", None)
    missing = [name for name, value in (("mlp 96", mlp96), ("mlp 1024", mlp1024), ("cnn", cnn))
               if value is None]
    if missing:
        from real_task import dataset  # noqa: E402  (only needed when a cache is missing)

        digits = dataset()
        if mlp96 is None:
            mlp96 = load_mlp(96, digits, False)
        if mlp1024 is None:
            mlp1024 = load_mlp(1024, digits, False)
        if cnn is None:
            cnn = load_cnn(digits, False)
    return [("deep MLP", deep), ("MNIST MLP, 96 wide", mlp96),
            ("MNIST MLP, 1024 wide", mlp1024), ("MNIST CNN", cnn)]


GRIDS = ("fp32 as trained", "fp16 grid", "int8 grid", "ternary grid", "90% zeros", "97% zeros")


def main() -> int:
    rows: list = []
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, state in models():
            parameters = int(sum(value.numel() for value in state.values()))
            fp32 = int(sum(value.numel() * value.element_size() for value in state.values()))
            print(f"{name}: {parameters:,} parameters, {fp32:,} B")
            entry = {"model": name, "parameters": parameters, "fp32_bytes": fp32, "grids": {}}
            for label, variant in (
                (GRIDS[0], state),
                (GRIDS[1], fp16_grid(state)),
                (GRIDS[2], int8_grid(state)),
                (GRIDS[3], ternary(state)),
                (GRIDS[4], pruned(state, 0.10)),
                (GRIDS[5], pruned(state, 0.03)),
            ):
                row = measure(label, variant, state, folder)
                entry["grids"][label] = row
                print(f"  {label:<16}{row['bytes']:>11,} B{row['ratio']:>8.2f}x"
                      f"{row['bits_per_weight']:>9.3f} b/w  "
                      f"{'exact' if row['exact'] else 'LOSSY'}")
            rows.append(entry)

    payload = {
        "task": "six lossless grids of four checkpoints: does the ordering hold?",
        "grids": list(GRIDS),
        "models": rows,
        "note": "every cell is the shipped --mode lossless archive, decoded and compared with "
                "torch.equal; the codec never rounds, so the only variable is the tensor",
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "lossless_grids_models.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                     encoding="utf-8")
    (DATA / "lossless_grids_models.js").write_text(
        "window.BAT_LOSSLESS_GRIDS_MODELS = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'lossless_grids_models.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
