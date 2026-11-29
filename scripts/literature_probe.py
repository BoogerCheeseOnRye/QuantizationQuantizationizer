#!/usr/bin/env python3
"""Measure two claims from 2025-2026 compression work on this pipeline.

1. Compression order. Kim et al. (ICLR 2026) hypothesise that the weaker
   perturbation should be applied first ("Progressive Intensity Hypothesis").
   This script compares prune-then-quantise against quantise-then-prune at
   matched pruning and threshold, using the same per-channel scale rule and the
   same Huffman coder, so the only difference is the order.

2. Weight editing. Weight-space editing methods modify individual weights. Here
   a weight is stored as a symbol plus a per-channel scale, so an edit is stored
   only if it survives re-quantisation. The script edits k weights, re-encodes
   the layer, and reports how much of the edit survives, plus the rewrite cost.

Writes docs/data/literature.json (and a .js twin for the static pages).

Usage:
    python scripts/literature_probe.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "scripts"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from analysis import cosine_similarity, rmse  # noqa: E402
from make_report import build_models  # noqa: E402
from quantization import (  # noqa: E402
    OneBitQuantizer,
    StructuredPruner,
    flatten_out_channels,
)
from weight_sharing import (  # noqa: E402
    HuffmanCoder,
    ModelCompressor,
    StructuredWeightSharing,
)

ORDERS = ("prune_first", "quantize_first")
PRUNE_RATIOS = (0.5, 0.75)
THRESHOLDS = (0.1, 0.3)
EDIT_DELTAS = (1e-4, 1e-3, 1e-2, 5e-2, 1e-1)


def encoded_layers(state) -> List[str]:
    compressor = ModelCompressor()
    return [name for name, t in state.items() if compressor._should_encode(t)]


def _payload_bits(codes: np.ndarray) -> int:
    coder = HuffmanCoder.from_symbols(codes, 3)
    _, nbits = coder.encode(codes)
    return int(nbits)


def order_variant(
    weight: torch.Tensor,
    prune_ratio: float,
    threshold: float,
    order: str,
    pruner: StructuredPruner,
    quantizer: OneBitQuantizer,
) -> Dict[str, object]:
    """Apply pruning and ternary quantisation in the requested order."""
    if order == "prune_first":
        pruned = pruner.prune_by_saliency(weight, prune_ratio)
        ternary, scale = quantizer.quantize_tensor(pruned)
    else:
        dense_codes, scale = quantizer.quantize_tensor(weight)
        mask = pruner.block_mask(weight, prune_ratio)
        flat = flatten_out_channels(dense_codes) * mask.unsqueeze(1).to(torch.float32)
        ternary = flat.reshape(weight.shape)

    codes = (flatten_out_channels(ternary) + 1).to(torch.int64).numpy()
    restored = quantizer.dequantize(ternary, scale)
    return {
        "cosine": cosine_similarity(restored, weight),
        "rmse": rmse(restored, weight),
        "zeros": int((ternary == 0).sum().item()),
        "payload_bits": _payload_bits(codes),
    }


def order_experiment(state) -> Dict[str, object]:
    pruner = StructuredPruner(8)
    names = encoded_layers(state)
    rows = []
    for prune_ratio in PRUNE_RATIOS:
        for threshold in THRESHOLDS:
            quantizer = OneBitQuantizer(threshold)
            totals: Dict[str, Dict[str, float]] = {}
            for order in ORDERS:
                numel = 0
                sq_err = 0.0
                cos_sum = 0.0
                bits = 0
                zeros = 0
                for name in names:
                    weight = state[name].detach().to(torch.float32)
                    out = order_variant(
                        weight, prune_ratio, threshold, order, pruner, quantizer
                    )
                    n = int(weight.numel())
                    numel += n
                    sq_err += (out["rmse"] ** 2) * n
                    cos_sum += out["cosine"] * n
                    bits += int(out["payload_bits"])
                    zeros += int(out["zeros"])
                totals[order] = {
                    "cosine": cos_sum / numel,
                    "rmse": (sq_err / numel) ** 0.5,
                    "bits_per_weight": bits / numel,
                    "sparsity": zeros / numel,
                }
            first, second = totals["prune_first"], totals["quantize_first"]
            rows.append(
                {
                    "prune_ratio": prune_ratio,
                    "threshold": threshold,
                    "orders": totals,
                    "sparsity": first["sparsity"],
                    "delta_cosine": second["cosine"] - first["cosine"],
                    "delta_rmse_percent": (second["rmse"] / first["rmse"] - 1.0) * 100.0,
                }
            )
    return {"layers": names, "rows": rows}


def edit_experiment(state, mode: str = "ternary", codebook_size: int = 16) -> Dict:
    """Edit k weights, re-encode the layer, report survival and rewrite cost."""
    compressor = ModelCompressor(mode=mode, threshold=0.1, codebook_size=codebook_size)
    result = compressor.compress(state)
    artifact = result["artifact"]
    name = max(
        (n for n in artifact["tensor_order"] if artifact["layers"][n]["kind"] != "raw"),
        key=lambda n: int(artifact["layers"][n]["numel"]),
    )
    layer = artifact["layers"][name]
    original = compressor._decode_layer(layer)
    origin_flat = flatten_out_channels(original).reshape(-1).clone()

    if layer["kind"] == "ternary":
        scale = torch.as_tensor(layer["scale"], dtype=torch.float32)
        resolution = float(scale.median().item())
    else:
        book = torch.as_tensor(layer["codebook"], dtype=torch.float32).reshape(-1)
        gaps = book.sort().values.diff().abs()
        resolution = float(gaps[gaps > 0].median().item()) if (gaps > 0).any() else 0.0

    rng = np.random.default_rng(0)
    k = min(100, origin_flat.numel())
    indices = torch.from_numpy(rng.choice(origin_flat.numel(), size=k, replace=False))
    base_bytes = int(np.asarray(layer["data"]).nbytes)

    rows = []
    for delta in EDIT_DELTAS:
        edited = original.clone()
        intended = origin_flat[indices] + delta
        flatten_out_channels(edited).reshape(-1)[indices] = intended

        start = time.perf_counter()
        if layer["kind"] == "ternary":
            quantizer = OneBitQuantizer(threshold=compressor.threshold)
            ternary, _ = quantizer.quantize_tensor(edited)
            codes = (flatten_out_channels(ternary) + 1).to(torch.int64).numpy()
            coder = HuffmanCoder.from_symbols(codes, 3)
            data, nbits = coder.encode(codes)
            rewritten = compressor._decode_layer(
                {**layer, "data": data, "nbits": nbits}
            )
        else:
            sharer = StructuredWeightSharing(codebook_size)
            comp = sharer.compress_layer(edited)
            data, nbits = comp["data"], int(comp["nbits"])
            rewritten = compressor._decode_layer(
                {
                    **layer,
                    "codebook": torch.as_tensor(comp["codebook"]),
                    "code_lengths": comp["code_lengths"],
                    "data": data,
                    "nbits": nbits,
                }
            )

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        stored = flatten_out_channels(rewritten).reshape(-1)[indices].to(torch.float32)
        codes_changed = int((stored != origin_flat[indices]).sum().item())
        applied = stored
        residual = float((applied - intended).abs().mean().item())
        rows.append(
            {
                "delta": delta,
                "edits": k,
                "codes_changed": codes_changed,
                "codes_changed_fraction": codes_changed / k,
                "residual_error": residual,
                "relative_residual": residual / delta,
                "layer_rewrite_bytes": int(np.asarray(data).nbytes),
                "layer_bytes_before": base_bytes,
                "encode_ms": round(elapsed_ms, 2),
            }
        )
    return {
        "mode": mode,
        "layer": name,
        "layer_numel": int(layer["numel"]),
        "layer_share_of_archive": base_bytes / result["report"]["compressed_bytes"],
        "resolution": resolution,
        "rows": rows,
    }


def edit_survival(state, prune_ratio: float = 0.75) -> Dict[str, object]:
    """Does an edit inside a pruned block survive re-encoding?"""
    compressor = ModelCompressor(prune_ratio=prune_ratio)
    result = compressor.compress(state)
    artifact = result["artifact"]
    name = max(
        (n for n in artifact["tensor_order"] if artifact["layers"][n]["kind"] != "raw"),
        key=lambda n: int(artifact["layers"][n]["numel"]),
    )
    layer = artifact["layers"][name]
    decoded = compressor._decode_layer(layer)
    flat = flatten_out_channels(decoded).reshape(-1)
    idx = int(torch.nonzero(flat == 0).reshape(-1)[0].item())

    edited = decoded.clone()
    flatten_out_channels(edited).reshape(-1)[idx] = 0.05
    quantizer = OneBitQuantizer(threshold=compressor.threshold)
    new_code = int(flatten_out_channels(quantizer.quantize_tensor(edited)[0]).reshape(-1)[idx])
    old_code = int(flatten_out_channels(quantizer.quantize_tensor(decoded)[0]).reshape(-1)[idx])
    return {
        "prune_ratio": prune_ratio,
        "archive_bytes": result["report"]["compressed_bytes"],
        "index": idx,
        "code_before": old_code,
        "code_after": new_code,
        "represented": new_code != old_code,
        "sparsity_before": result["report"]["sparsity"],
    }


def main() -> int:
    payload: Dict[str, object] = {"generated_by": "scripts/literature_probe.py", "models": []}
    for entry in build_models():
        state = entry["model"].state_dict()
        payload["models"].append(
            {
                "id": entry["id"],
                "label": entry["label"],
                "params": entry["params"],
                "order": order_experiment(state),
                "edit": edit_experiment(state, "ternary"),
                "edit_codebook": edit_experiment(state, "codebook", 16),
                "edit_survival": edit_survival(state, 0.75),
            }
        )

    out_dir = ROOT / "docs" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "literature.json").write_text(json.dumps(payload, indent=2) + "\n")
    (out_dir / "literature.js").write_text(
        "window.BAT_LITERATURE = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    )

    for model in payload["models"]:
        print(f"\n== {model['id']} ({model['params']:,} params) ==")
        print("prune  tau   prune-first (cos, rmse, bpw)   quant-first (cos, rmse, bpw)")
        for row in model["order"]["rows"]:
            a, b = row["orders"]["prune_first"], row["orders"]["quantize_first"]
            print(
                f"{row['prune_ratio']:.2f}   {row['threshold']:.2f}   "
                f"{a['cosine']:.4f} {a['rmse']:.5f} {a['bits_per_weight']:.2f}      "
                f"{b['cosine']:.4f} {b['rmse']:.5f} {b['bits_per_weight']:.2f}"
            )
        for key in ("edit", "edit_codebook"):
            edit = model[key]
            print(f"{key}: layer={edit['layer']} resolution={edit['resolution']:.5f}")
            for row in edit["rows"]:
                frac = row["codes_changed_fraction"]
                frac_s = "n/a" if frac is None else f"{frac * 100:5.1f}%"
                print(
                    f"  delta={row['delta']:<7} changed={frac_s} "
                    f"residual/delta={row['relative_residual']:.2f} "
                    f"rewrite={row['layer_rewrite_bytes']}B in {row['encode_ms']}ms"
                )
        print(f"survival: {model['edit_survival']}")
    print("\nwrote docs/data/literature.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
