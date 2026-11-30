#!/usr/bin/env python3
"""What does the container cost when the archive is opened?

§5.49 moved the CLI default to `deflate` on size alone: at worst 26 bytes worse than packed
in codebook mode, up to a fifth better in ternary and sparse. The paper said plainly that
the inflate pass was unmeasured. This probe measures it, separately from the decoder, so the
size win can be read against a time cost instead of a guess.

Timing is min-of-five per phase, and every container must decode to the same tensors or the
run fails — a speed number never comes from an archive that changed the weights.

Writes docs/data/container_decode.json (and a .js twin).

Usage:
    python scripts/container_decode.py
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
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
REPEATS = 5
MODES = {"codebook 16": dict(mode="codebook", codebook_size=16),
         "ternary 0.2": dict(mode="ternary", threshold=0.2)}


def best_seconds(fn):
    fn()  # warm the caches
    times = []
    result = None
    for _ in range(REPEATS):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return min(times), result


def main() -> None:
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
        fp32_bytes = weights * 4
        print(f"{label}: {weights:,} weights")
        entry = {"model": label, "parameters": int(weights), "fp32_bytes": int(fp32_bytes),
                 "modes": []}
        for mode, kwargs in MODES.items():
            compressor = ModelCompressor(**kwargs)
            artifact = compressor.compress(state)["artifact"]
            decoded = {}
            rows = []
            for container in ("zip", "packed", "deflate"):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "a.thebat"
                    size = ModelCompressor.save(artifact, path, container=container)

                    def load():
                        return ModelCompressor.load(path)

                    load_seconds, loaded = best_seconds(load)
                    decode_seconds, restored = best_seconds(
                        lambda: compressor.decompress(loaded))
                decoded[container] = restored
                rows.append({
                    "container": container,
                    "bytes": int(size),
                    "ratio": round(fp32_bytes / size, 2),
                    "load_ms": round(load_seconds * 1e3, 2),
                    "decode_ms": round(decode_seconds * 1e3, 2),
                    "load_share_percent": round(100 * load_seconds / (load_seconds + decode_seconds), 1),
                    "total_ms": round((load_seconds + decode_seconds) * 1e3, 2),
                    "weights_per_second": int(weights / decode_seconds),
                })
                print(f"   {mode:<12} {container:<8} {size:>7,} B  load {rows[-1]['load_ms']:>6} ms"
                      f"  decode {rows[-1]['decode_ms']:>7} ms")
            base = decoded["packed"]
            for container, restored in decoded.items():
                assert all(torch.equal(base[name], restored[name]) for name in base), container
            entry["modes"].append({"mode": mode, "rows": rows})
        models.append(entry)

    payload = {
        "task": "load and decode cost per container, seed 0, 3 epochs",
        "machine": provenance(),
        "note": "min of five repeats per phase; load is read plus unpack or inflate, decode is "
                "the coder only, and every container is asserted to decode to the same tensors",
        "models": models,
    }
    (DATA / "container_decode.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "container_decode.js").write_text(
        "window.BAT_CONTAINER_DECODE = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'container_decode.json'}")


if __name__ == "__main__":
    main()
