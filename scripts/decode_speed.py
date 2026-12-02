#!/usr/bin/env python3
"""What would a fixed-width code buy, and what would it cost?

The decode walk is per-symbol and serial: 23k weights in 3.4 ms. The obvious escape is a
code where every symbol has the same width, which turns decoding into a reshape and one
table lookup. The first attempt at this assumed codebook alphabets already have that
shape; they do not. Huffman gives 3-5 bit codes over sixteen symbols, so there is nothing
to vectorise and the fast path measures 1.0x.

So this probe prices the trade instead of assuming it: encode each archive's real symbol
stream twice, once with its Huffman lengths and once flat (``ceil(log2(alphabet))`` bits
for every symbol), then time decoding both and count the bits. A speed number is never
allowed to come from a stream that changed its symbols — the two must decode identically.

Writes docs/data/decode_speed.json (and a .js twin).

Usage:
    python scripts/decode_speed.py [--tag NAME]

On a second machine pass --tag: the default name is what the published section quotes.
    python scripts/decode_speed.py --tag e200ha     # writes decode_speed_e200ha.json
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

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import HuffmanCoder, ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
REPEATS = 5
MODES = {
    "codebook 8": dict(mode="codebook", codebook_size=8),
    "codebook 16": dict(mode="codebook", codebook_size=16),
    "ternary 0.2": dict(mode="ternary", threshold=0.2),
    "sparse 0.95": dict(mode="sparse", sparsity=0.95),
}


def best_seconds(fn):
    fn()  # warm the caches
    times = []
    result = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def coded_streams(artifact):
    """The symbol streams an archive actually stores, with their coders."""
    for layer in artifact["layers"].values():
        if "code_lengths" not in layer or "data" not in layer:
            continue
        count = int(layer.get("position_symbols", layer.get("numel", 0)))
        coder = HuffmanCoder(np.asarray(layer["code_lengths"]))
        symbols = coder.decode(np.asarray(layer["data"]), int(layer["nbits"]), count)
        yield coder, symbols


def output_name(tag: str | None) -> str:
    """Reference filename without a tag; ``<name>_<tag>`` on another machine."""
    return f"decode_speed_{tag}" if tag else "decode_speed"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tag", default=None,
                        help="suffix the output with this name (no leading underscore); "
                             "leaves the reference decode_speed.json untouched")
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
        weights = sum(value.numel() for value in state.values())
        print(f"{label}: {weights:,} weights")
        entry = {"model": label, "parameters": int(weights), "modes": []}
        for mode, kwargs in MODES.items():
            compressor = ModelCompressor(**kwargs)
            artifact = compressor.compress(state)["artifact"]
            produced = list(coded_streams(artifact))
            huffman_bits = flat_bits = 0
            walk = flat = 0.0
            for coder, symbols in produced:
                width = max(1, int(np.ceil(np.log2(coder.num_symbols))))
                flat_coder = HuffmanCoder(np.full(coder.num_symbols, width))
                huffman_bits += coder.encoded_bits(symbols)
                flat_bits += flat_coder.encoded_bits(symbols)
                payload, nbits = coder.encode(symbols)
                walk_seconds, decoded = best_seconds(
                    lambda: coder.decode(payload, nbits, symbols.size))
                assert np.array_equal(decoded, symbols), "the walk must return its own symbols"
                flat_payload, flat_nbits = flat_coder.encode(symbols)
                flat_seconds, flat_decoded = best_seconds(
                    lambda: flat_coder.decode(flat_payload, flat_nbits, symbols.size))
                assert np.array_equal(flat_decoded, symbols), "flat and walk must agree"
                walk += walk_seconds
                flat += flat_seconds
            symbols = sum(int(s.size) for _, s in produced)

            # The shippable form: the same archive built with fixed-width codes.
            flat_compressor = ModelCompressor(flat=True, **kwargs)
            flat_artifact = flat_compressor.compress(state)["artifact"]
            plain_archive_seconds, plain_archive_state = best_seconds(
                lambda: compressor.decompress(artifact))
            flat_archive_seconds, flat_archive_state = best_seconds(
                lambda: flat_compressor.decompress(flat_artifact))
            assert all(torch.equal(plain_archive_state[name], flat_archive_state[name])
                       for name in plain_archive_state), f"{mode} flat archive changed the weights"
            plain_bytes = ModelCompressor.artifact_bytes(artifact)
            flat_bytes = ModelCompressor.artifact_bytes(flat_artifact)
            row = {
                "mode": mode,
                "streams": len(produced),
                "symbols": symbols,
                "huffman_bits_per_symbol": round(huffman_bits / symbols, 3),
                "flat_bits_per_symbol": round(flat_bits / symbols, 3),
                "extra_bits_percent": round(100 * (flat_bits / huffman_bits - 1), 1),
                "walk_ms": round(walk * 1e3, 2),
                "flat_ms": round(flat * 1e3, 2),
                "speedup": round(walk / flat, 2),
                "walk_weights_per_second": int(weights / walk),
                "flat_weights_per_second": int(weights / flat),
                "archive_bytes": int(plain_bytes),
                "archive_ratio": round(4 * weights / plain_bytes, 2),
                "flat_archive_bytes": int(flat_bytes),
                "flat_archive_ratio": round(4 * weights / flat_bytes, 2),
                "flat_archive_extra_percent": round(100 * (flat_bytes / plain_bytes - 1), 1),
                "decompress_ms": round(plain_archive_seconds * 1e3, 2),
                "flat_decompress_ms": round(flat_archive_seconds * 1e3, 2),
                "decompress_speedup": round(plain_archive_seconds / flat_archive_seconds, 2),
            }
            entry["modes"].append(row)
            print(f"   {mode:<12} {row['huffman_bits_per_symbol']:.3f} -> "
                  f"{row['flat_bits_per_symbol']:.3f} b/sym (+{row['extra_bits_percent']:.1f}%)"
                  f"  walk {row['walk_ms']:>6} ms  flat {row['flat_ms']:>6} ms"
                  f"  {row['speedup']:>5}x")
            print(f"   {'':<12} archive {row['archive_ratio']:.2f}x -> "
                  f"{row['flat_archive_ratio']:.2f}x ({row['flat_archive_extra_percent']:+.1f}% bytes)"
                  f"  decompress {row['decompress_ms']} -> {row['flat_decompress_ms']} ms"
                  f"  {row['decompress_speedup']:>5}x")
        models.append(entry)

    payload = {
        "task": "flat-code trade against the Huffman walk, seed 0, 3 epochs",
        "machine": provenance(),
        "note": "min of five repeats per stream in the archive; both coders are asserted to "
                "decode back to the archive's own symbols, and bits are counted with encoded_bits",
        "models": models,
    }
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    global_name = "BAT_DECODE_SPEED" + (f"_{args.tag.upper().replace('-', '_')}" if args.tag else "")
    (DATA / f"{name}.js").write_text(f"window.{global_name} = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")


if __name__ == "__main__":
    main()
