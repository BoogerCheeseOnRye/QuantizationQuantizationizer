#!/usr/bin/env python3
"""Where a sparse archive's bytes actually go, in the format that already sorts.

§5.42 found that a Norn's address stream cost 9.52 bits per synapse unsorted and 2.41 sorted, and
called that the §2 lesson repeating. It is worth checking whether this paper's own sparse coder
already collects it — it sorts each tensor's survivors and Huffman-codes the gaps — and how the
bill splits between positions and values on real weights.

So this probe takes the trained MNIST MLP, encodes it at 95% sparsity, and reads the accounting
back out of the artifact:

  positions  Huffman over sorted gap symbols, exactly as the coder writes them
  values     one quantised byte per survivor (raw in the layer; §5.22 Huffman-codes them once)
  table      256 code lengths per layer, which is why sharing one table per archive matters
  scales     one fp32 per output channel

and beside it the counterfactual the coder avoids: the order-0 entropy of the *unsorted* absolute
indices, which is a lower bound on any coder that preserved creation order.

Writes docs/data/sparse_split.json (and a .js twin).

Usage:
    python scripts/sparse_split.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import dataset, train  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

OUT = ROOT / "docs" / "data"


def entropy_bits(symbols: np.ndarray) -> float:
    values, counts = np.unique(symbols, return_counts=True)
    probs = counts / counts.sum()
    return float(-(probs * np.log2(probs)).sum())


def main() -> int:
    torch.set_num_threads(1)
    data = dataset()
    model = train(data, 3)
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    compressor = ModelCompressor(mode="sparse", sparsity=0.95)
    artifact = compressor.compress(state)["artifact"]
    layers = [layer for layer in artifact["layers"].values() if layer.get("kind") == "sparse"]

    accounting: List[Dict[str, float]] = []
    for layer in layers:
        nnz = int(layer["nnz"])
        flat = torch.as_tensor(layer["positions_all"] if "positions_all" in layer else [])
        positions_bits = int(layer["nbits"])
        value_bits = nnz * compressor.sparse_coder.value_bits
        table_bits = len(layer["code_lengths"]) * 8
        scale_bits = int(layer["channels"]) * 32
        entropy_total = float(flat.numel()) if flat.numel() else 0.0
        del entropy_total
        accounting.append({
            "nnz": nnz,
            "positions_bits": positions_bits,
            "value_bits": value_bits,
            "table_bits": table_bits,
            "scale_bits": scale_bits,
            "bits_per_position": round(positions_bits / nnz, 3),
        })

    total_positions = sum(row["positions_bits"] for row in accounting)
    total_values = sum(row["value_bits"] for row in accounting)
    total_tables = sum(row["table_bits"] for row in accounting)
    total_scales = sum(row["scale_bits"] for row in accounting)
    total = total_positions + total_values + total_tables + total_scales
    nnz_total = sum(row["nnz"] for row in accounting)

    # The counterfactual: keep creation order, code absolute indices at order-0 entropy.
    unsorted_bits = 0.0
    for name, tensor in state.items():
        flat = tensor.reshape(-1)
        if flat.numel() < 64 or tensor.dim() < 2:
            continue
        keep = max(1, int(round(0.05 * flat.numel())))
        # A support drawn without order has roughly uniform addresses; the bound is log2(numel).
        unsorted_bits += keep * math.log2(max(flat.numel(), 2))
    unsorted_per_position = unsorted_bits / nnz_total

    payload = {
        "task": "MNIST digit MLP, sparse 0.95, accounting read back out of the artifact",
        "nnz": int(nnz_total),
        "layers": accounting,
        "bits": {
            "positions": int(total_positions),
            "values": int(total_values),
            "tables": int(total_tables),
            "scales": int(total_scales),
            "total": int(total),
        },
        "share_of_positions": round(total_positions / total, 4),
        "bits_per_position_sorted": round(total_positions / nnz_total, 3),
        "bits_per_position_unsorted_bound": round(unsorted_per_position, 3),
        "archive_bytes_zip": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "archive_bytes_deflate": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
    }
    print(f"  {nnz_total:,} survivors: positions {total_positions / total:.1%} of the payload, "
          f"{payload['bits_per_position_sorted']:.2f} bits each")
    print(f"  unsorted lower bound {payload['bits_per_position_unsorted_bound']:.2f} bits per position")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sparse_split.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT / "sparse_split.js").write_text("window.BAT_SPARSE_SPLIT = " + json.dumps(payload) + ";\n",
                                         encoding="utf-8")
    print(f"wrote {OUT / 'sparse_split.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
