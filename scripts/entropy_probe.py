#!/usr/bin/env python3
"""What the prefix code costs, and whether context would buy anything back.

Every `.thebat` payload is a Huffman stream, so every weight costs a whole number of bits
no matter how skewed the symbol distribution is: at τ = 0.1 the payload is 1.55
bits/weight while the empirical entropy of the same symbols is 1.39. This probe reads the
symbol stream back out of the archives the codec already wrote and answers three
questions with bytes rather than estimates:

1. how far above the order-0 entropy the Huffman stage sits (the integer-length tax);
2. whether neighbouring weights carry information a context model could use (order-1 and
   order-2 empirical entropy of the same stream);
3. what an actual static rANS coder achieves on those streams — encoded, decoded back,
   compared symbol for symbol, and packed into a real `.thebat` container so the archive
   size is measured rather than projected.

Usage:
    python scripts/entropy_probe.py [--tag NAME]
Writes docs/data/entropy.json (and a .js twin).

On a second machine pass --tag: the default name is what the published section quotes.
    python scripts/entropy_probe.py --tag e200ha     # writes entropy_e200ha.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import provenance  # noqa: E402
from weight_sharing import HuffmanCoder, ModelCompressor, RansCoder  # noqa: E402

DATA = ROOT / "docs" / "data"
MODEL = ROOT / "test_model.pt"

SETTINGS = [
    ("ternary τ = 0", dict(mode="ternary", threshold=0.0), 3),
    ("ternary τ = 0.1", dict(mode="ternary", threshold=0.1), 3),
    ("ternary τ = 0.2", dict(mode="ternary", threshold=0.2), 3),
    ("ternary τ = 0.3", dict(mode="ternary", threshold=0.3), 3),
    ("ternary τ = 0.5", dict(mode="ternary", threshold=0.5), 3),
    ("ternary τ = 0.7", dict(mode="ternary", threshold=0.7), 3),
    ("ternary τ = 0.8", dict(mode="ternary", threshold=0.8), 3),
    ("ternary τ = 0.9", dict(mode="ternary", threshold=0.9), 3),
    ("ternary τ = 0.95", dict(mode="ternary", threshold=0.95), 3),
    ("codebook K = 16", dict(mode="codebook", codebook_size=16), 16),
]


def symbols_of(layer) -> np.ndarray:
    coder = HuffmanCoder(np.asarray(layer["code_lengths"]))
    return coder.decode(np.asarray(layer["data"]), int(layer["nbits"]), int(layer["numel"]))


def entropy_bits(symbols: np.ndarray, alphabet: int) -> float:
    counts = np.bincount(symbols, minlength=alphabet).astype(np.float64)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum()) * symbols.size


def conditional_bits(symbols: np.ndarray, alphabet: int, order: int) -> float:
    """Ideal static-model bits given the previous ``order`` symbols as context."""
    n = symbols.size
    if order == 1:
        contexts = np.empty(n, dtype=np.int64)
        contexts[0] = alphabet
        contexts[1:] = symbols[:-1]
        table = np.zeros((alphabet + 1, alphabet), dtype=np.float64)
    else:
        contexts = np.empty(n, dtype=np.int64)
        contexts[0] = alphabet * alphabet + alphabet
        contexts[1] = alphabet * alphabet + symbols[0]
        contexts[2:] = symbols[:-2] * alphabet + symbols[1:-1]
        table = np.zeros((alphabet * alphabet + alphabet + 1, alphabet), dtype=np.float64)
    np.add.at(table, (contexts, symbols), 1.0)
    total = 0.0
    for row in table:
        mass = row.sum()
        if mass:
            positive = row[row > 0]
            total += float(-(positive * np.log2(positive / mass)).sum())
    return total


def rans_archive(artifact, alphabet_of):
    """Copy of the archive with Huffman payloads replaced by rANS ones."""
    layers = {}
    table_bytes = 0
    payload_bytes = 0
    for name, layer in artifact["layers"].items():
        if layer["kind"] not in ("ternary", "codebook"):
            layers[name] = layer
            continue
        alphabet = alphabet_of[layer["kind"]]
        symbols = symbols_of(layer)
        freqs = RansCoder.frequencies(symbols, alphabet)
        stream = RansCoder.encode(symbols, freqs)
        if not np.array_equal(RansCoder.decode(stream, symbols.size, freqs), symbols):
            raise ValueError(f"rANS round trip failed on {name}")
        entry = {key: value for key, value in layer.items() if key != "code_lengths"}
        entry["kind"] = f"{layer['kind']}+rans"
        entry["data"] = torch.from_numpy(np.frombuffer(stream, dtype=np.uint8).copy())
        entry["nbits"] = len(stream) * 8
        entry["freqs"] = torch.from_numpy(freqs.astype(np.int16))
        layers[name] = entry
        table_bytes += freqs.size * 2
        payload_bytes += len(stream)
    changed = dict(artifact)
    changed["layers"] = layers
    return changed, payload_bytes, table_bytes


def decode_ms(artifact, kind: str, repeats=3) -> float:
    """Time decoding the whole archive's payload, coder construction included."""
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        for layer in artifact["layers"].values():
            if layer["kind"] == "raw" and kind != "raw":
                continue
            if layer["kind"] in ("ternary", "codebook") and kind == "huffman":
                HuffmanCoder(np.asarray(layer["code_lengths"])).decode(
                    np.asarray(layer["data"]), int(layer["nbits"]), int(layer["numel"]))
            elif layer["kind"].endswith("+rans") and kind == "rans":
                RansCoder.decode(np.asarray(layer["data"], dtype=np.uint8),
                                 int(layer["numel"]), np.asarray(layer["freqs"], dtype=np.int64))
        best = min(best, (time.perf_counter() - started) * 1000.0)
    return round(best, 1)


def output_name(tag: str | None) -> str:
    """Reference filename without a tag; ``<name>_<tag>`` on another machine."""
    return f"entropy_{tag}" if tag else "entropy"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="suffix the output with this name (no leading underscore); "
                             "leaves the reference entropy.json untouched")
    args = parser.parse_args()
    name = output_name(args.tag)
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    parameters = int(sum(value.numel() for value in state.values()))
    fp32_bytes = parameters * 4
    rows = []
    for label, kwargs, alphabet in SETTINGS:
        artifact = ModelCompressor(container="packed", **kwargs).compress(state)["artifact"]
        bits = dict(huffman=0.0, order0=0.0, order1=0.0, order2=0.0)
        huffman_payload = 0
        weights = 0
        layers = 0
        for _name, layer in artifact["layers"].items():
            if layer["kind"] == "raw":
                continue
            symbols = symbols_of(layer)
            bits["huffman"] += int(layer["nbits"])
            bits["order0"] += entropy_bits(symbols, alphabet)
            bits["order1"] += conditional_bits(symbols, alphabet, 1)
            bits["order2"] += conditional_bits(symbols, alphabet, 2)
            huffman_payload += int(np.asarray(layer["data"]).size)
            weights += int(symbols.size)
            layers += 1

        changed, rans_payload, table_bytes = rans_archive(artifact, {"ternary": 3, "codebook": 16})
        before = ModelCompressor.artifact_bytes(artifact, "packed")
        after = ModelCompressor.artifact_bytes(changed, "packed")
        compressor = ModelCompressor(container="packed", **kwargs)
        restored = compressor.decompress(artifact)
        cosine = float(torch.nn.functional.cosine_similarity(
            torch.cat([restored[name].float().reshape(-1) for name in state]),
            torch.cat([state[name].float().reshape(-1) for name in state]), dim=0))
        row = {
            "setting": label,
            "encoded_weights": int(weights),
            "layers": int(layers),
            "huffman_bits_per_weight": round(bits["huffman"] / weights, 4),
            "order0_bits_per_weight": round(bits["order0"] / weights, 4),
            "order1_bits_per_weight": round(bits["order1"] / weights, 4),
            "order2_bits_per_weight": round(bits["order2"] / weights, 4),
            "order1_gain_bits": round((bits["order0"] - bits["order1"]) / weights, 5),
            "prefix_tax_percent": round((1 - bits["order0"] / bits["huffman"]) * 100, 2),
            "rans_bits_per_weight": round((rans_payload + table_bytes) * 8 / weights, 4),
            "huffman_payload_bytes": int(huffman_payload),
            "rans_payload_bytes": int(rans_payload + table_bytes),
            "archive_packed_bytes": int(before),
            "archive_packed_bytes_rans": int(after),
            "archive_saving_percent": round((1 - after / before) * 100, 2),
            "ratio": round(fp32_bytes / before, 2),
            "ratio_rans": round(fp32_bytes / after, 2),
            "cosine": round(cosine, 5),
            "decode_ms_huffman": decode_ms(artifact, "huffman"),
            "decode_ms_rans": decode_ms(changed, "rans"),
            "round_trip": True,
        }
        rows.append(row)
        print(f"  {label:<16} huff {row['huffman_bits_per_weight']:.4f}  "
              f"H0 {row['order0_bits_per_weight']:.4f}  H1 {row['order1_bits_per_weight']:.4f}  "
              f"rANS {row['rans_bits_per_weight']:.4f} bits/w  "
              f"packed {before:,} → {after:,} B ({row['archive_saving_percent']:.1f}%)  "
              f"{row['ratio']:.2f}× → {row['ratio_rans']:.2f}×  "
              f"decode {row['decode_ms_huffman']:.0f} → {row['decode_ms_rans']:.0f} ms")

    # The coder is an option in the format (version 3); confirm that encoding through it
    # reproduces the substitution above, and that both decode to the same weights.
    shallow = dict(SETTINGS[1][1])
    huffman_artifact = ModelCompressor(container="packed", **shallow).compress(state)["artifact"]
    rans_artifact = ModelCompressor(container="packed", entropy="rans",
                                    **shallow).compress(state)["artifact"]
    substituted, _payload, _table = rans_archive(huffman_artifact, {"ternary": 3, "codebook": 16})
    restored_h = ModelCompressor(mode="ternary").decompress(huffman_artifact)
    restored_r = ModelCompressor(mode="ternary").decompress(rans_artifact)
    check = {
        "setting": SETTINGS[1][0],
        "huffman_packed_bytes": int(ModelCompressor.artifact_bytes(huffman_artifact, "packed")),
        "substituted_packed_bytes": int(ModelCompressor.artifact_bytes(substituted, "packed")),
        "format_packed_bytes": int(ModelCompressor.artifact_bytes(rans_artifact, "packed")),
        "archive_version": int(rans_artifact["version"]),
        "coder_recorded": rans_artifact["config"].get("entropy"),
        "codes_identical": all(
            torch.equal(restored_h[name], restored_r[name]) for name in restored_h
        ),
    }
    check["header_delta_bytes"] = check["format_packed_bytes"] - check["substituted_packed_bytes"]
    print(f"  format check: {check['huffman_packed_bytes']:,} -> "
          f"{check['format_packed_bytes']:,} B, version {check['archive_version']}, "
          f"header delta {check['header_delta_bytes']:+d} B, "
          f"codes identical {check['codes_identical']}")

    payload = {
        "task": "526k-parameter MLP; symbol streams read back out of the archives the codec wrote",
        "machine": provenance(),
        "format_check": check,
        "model_parameters": parameters,
        "fp32_bytes": fp32_bytes,
        "container": "packed",
        "rans": {"scale_bits": RansCoder.SCALE_BITS, "renormalisation": "byte", "model": "static order-0"},
        "rows": rows,
    }
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    global_name = "BAT_ENTROPY" + (f"_{args.tag.upper().replace('-', '_')}" if args.tag else "")
    (DATA / f"{name}.js").write_text(f"window.{global_name} = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
