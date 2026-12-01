#!/usr/bin/env python3
"""The sparse code §6 priced, stored in every file the codec can write.

§6's Table 121 prices an ideal sparse index — a mask at its entropy h(p0) plus one sign per
survivor — and prints the ratio 32 / (h(p0) + 1 - p0) beside it. Nothing had stored that code.
The archive already contains one: ternary mode is a mask plus a sign, and the rANS payload of
§5.47 charges exactly -log2 p for the symbols it is given. So the table's first two columns can
be turned into a measurement by sweeping the threshold and reading sparsity, payload and archive
size back out of the files.

The archive is a choice of three containers (zip/torch.save, packed, or packed then zlib -9),
two precisions for the uncoded side channels (fp32, or fp16 scales and fp16 verbatim tensors),
and five codings for the symbol streams: static rANS; Huffman; Huffman with every symbol at the
same width (``flat``); Huffman with random-access checkpoints every 4,096 symbols; and both.
That is thirty files, and "the ratio cannot pass X" is a statement about a file. The payload
differs between codings, but the bytes around it do not, so the same fourteen thresholds are
written thirty ways here. ``code_values`` is not a sixth coding: it codes a sparse layer's 8-bit
value stream, and a ternary layer has none, so it leaves this artifact byte for byte unchanged.

This probe records per stop and per variant:

  sparsity      measured, from the zero counts recorded in the artifact
  ideal         h(p0) + (1 - p0), the rate §6's table assumes, in bits/weight
  payload       measured, the coding's bytes plus its frequency or code-length tables
  archive       measured, one of the thirty files
  ratio         fp32 bytes / archive bytes
  non-payload   packed only: archive - payload - checkpoints - scales - verbatim tensors
  payload-free  the same artifact serialised with its streams emptied and its checkpoints
                dropped, which is what the file would be if the payload cost nothing (not a
                loadable archive, only its size)

Every stream is decoded back and compared to its recorded zero count, and every archive is
written to disk, loaded and decompressed, so the cosine is measured through the container.

Writes docs/data/sparse_ideal.json (and a .js twin).

Usage:
    python scripts/sparse_ideal.py
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import HuffmanCoder, ModelCompressor, RansCoder  # noqa: E402

DATA = ROOT / "docs" / "data"
MODEL = ROOT / "test_model.pt"

THRESHOLDS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.85, 0.86, 0.88, 0.9, 0.91, 0.92, 0.95]
ZERO_SYMBOL = 1
CONTAINERS = ("packed", "deflate", "zip")
SIDES = ("fp32", "fp16")
# (entropy coder, flat, checkpoint interval): the writer's five codings of the same symbols.
# ``flat`` and checkpoints are Huffman-only; the writer refuses both with rANS.
CODINGS = (("rans", False, 0), ("huffman", False, 0), ("huffman", True, 0),
           ("huffman", False, 4096), ("huffman", True, 4096))


def coding_key(coder: str, flat: bool, every: int) -> str:
    """Short key for one coding, used in the data file and the table."""
    if coder == "rans":
        return "rans"
    key = "huffman"
    if flat:
        key += "_flat"
    if every:
        key += "_seek"
    return key


VARIANTS = [(container, side, coder, flat, every, coding_key(coder, flat, every))
            for container in CONTAINERS for side in SIDES for coder, flat, every in CODINGS]


def mask_entropy(p0: float) -> float:
    """Bits per weight for a binary mask whose zero fraction is ``p0``."""
    if p0 <= 0.0 or p0 >= 1.0:
        return 0.0
    return -p0 * math.log2(p0) - (1.0 - p0) * math.log2(1.0 - p0)


def emptied(artifact: dict) -> dict:
    """Copy of ``artifact`` with every stream and checkpoint dropped.

    Serialising this copy measures the bytes a file keeps when its payload costs nothing.
    The copy cannot be decompressed — ``nbits`` no longer covers ``numel`` — so only its
    serialised size is read, and the probe says so wherever it uses one.
    """
    bare = copy.deepcopy(artifact)
    for layer in bare["layers"].values():
        if "data" in layer and "nbits" in layer:
            layer["data"] = torch.zeros(0, dtype=torch.uint8)
            layer["nbits"] = 0
        layer.pop("checkpoints", None)
    return bare


def decode_layer(layer: dict) -> np.ndarray:
    """Decode one layer's symbol stream with the coding it was written in."""
    if layer["kind"] == "raw":
        return np.zeros(0, dtype=np.int64)
    data = np.asarray(layer["data"], dtype=np.uint8)
    numel = int(layer["numel"])
    if "freqs" in layer:
        return RansCoder.decode(data, numel, np.asarray(layer["freqs"], dtype=np.int64))
    coder = HuffmanCoder(np.asarray(layer["code_lengths"]))
    return coder.decode(data, int(layer["nbits"]), numel).astype(np.int64)


def build_artifacts(state: dict, threshold: float) -> dict:
    """One artifact and one compressor per (side precision, coding) at this threshold."""
    built = {}
    for side in SIDES:
        for coder, flat, every in CODINGS:
            key = coding_key(coder, flat, every)
            compressor = ModelCompressor(
                mode="ternary", threshold=threshold, entropy=coder, flat=flat,
                checkpoint_every=every, container="packed", side_dtype=side)
            built[(side, key)] = (compressor, compressor.compress(state)["artifact"])
    return built


def stream_totals(built: dict) -> tuple:
    """Decode every stream, check its zero count, and total payload bits and checkpoint bytes."""
    payload_bits, checkpoint_bytes = {}, {}
    encoded = zeros = 0
    for (side, key), (_compressor, artifact) in built.items():
        bits = checkpoints = 0
        for name, layer in artifact["layers"].items():
            if layer["kind"] == "raw":
                continue
            symbols = decode_layer(layer)
            # Codes are {-1, 0, +1} stored as {0, 1, 2}, so the zero symbol is index 1.
            if int((symbols == ZERO_SYMBOL).sum()) != int(layer["zeros"]):
                raise ValueError(f"decoded zero count disagrees with the archive on {name}")
            bits += int(layer["nbits"])
            if "checkpoints" in layer:
                checkpoints += int(layer["checkpoints"].numel()) * 4
        payload_bits[(side, key)] = bits
        checkpoint_bytes[(side, key)] = checkpoints
        if side == "fp32" and key == "rans":
            encoded = sum(int(layer["numel"]) for layer in artifact["layers"].values()
                          if layer["kind"] != "raw")
            zeros = sum(int(layer["zeros"]) for layer in artifact["layers"].values()
                        if layer["kind"] != "raw")
    return payload_bits, checkpoint_bytes, encoded, zeros


def measure_variant(scratch, container, side, ckey, artifact, compressor, payload_bits,
                    checkpoint_bytes, names, reference, fp32_bytes) -> tuple:
    """Write one of the thirty files, read it back, and measure it."""
    key = f"{container}_{side}_{ckey}"
    # Sizes are the files themselves: torch.save records the output name inside the zip, so a
    # bare copy is written under the same name in a sibling folder.
    (scratch / key / "file").mkdir(parents=True, exist_ok=True)
    (scratch / key / "bare").mkdir(parents=True, exist_ok=True)
    path = scratch / key / "file" / "archive.thebat"
    size = ModelCompressor.save(artifact, path, container=container)
    restored = compressor.decompress(ModelCompressor.load(path))
    free = ModelCompressor.save(emptied(artifact), scratch / key / "bare" / "archive.thebat",
                                container=container)
    cosine = float(torch.nn.functional.cosine_similarity(
        torch.cat([restored[name].float().reshape(-1) for name in names]), reference, dim=0))
    scales = verbatim = 0
    for layer in artifact["layers"].values():
        if layer["kind"] == "raw":
            verbatim += int(layer["tensor"].numel()) * int(layer["tensor"].element_size())
        elif "scale" in layer:
            scales += int(layer["scale"].numel()) * int(layer["scale"].element_size())
    payload = payload_bits[(side, ckey)]
    checkpoints = checkpoint_bytes[(side, ckey)]
    other = size - payload / 8.0 - checkpoints - scales - verbatim
    return key, {
        "bytes": int(size),
        "ratio": round(fp32_bytes / size, 2),
        "cosine": round(cosine, 6),
        "payload_bytes": round(payload / 8.0, 1),
        "checkpoint_bytes": int(checkpoints),
        "scales_bytes": int(scales),
        "verbatim_bytes": int(verbatim),
        # Packed and zip are additive: payload sits in the file uncompressed, so the floor is the
        # file minus payload, checkpoints and side channels. Deflate is not — one zlib stream
        # mixes the two — so its floor is the payload-free file measured above.
        "non_payload_bytes": int(round(other + scales + verbatim))
        if container != "deflate" else None,
        "payload_free_bytes": int(free),
        "round_trip": True,
    }, cosine


def main() -> int:
    torch.set_num_threads(1)
    state = torch.load(MODEL, map_location="cpu", weights_only=True)
    parameters = int(sum(value.numel() for value in state.values()))
    fp32_bytes = parameters * 4
    names = list(state)
    reference = torch.cat([state[name].float().reshape(-1) for name in names], dim=0)

    rows = []
    folder = tempfile.TemporaryDirectory()
    scratch = Path(folder.name)
    for threshold in THRESHOLDS:
        built = build_artifacts(state, threshold)
        artifacts = {key: unit[1] for key, unit in built.items()}
        payload_bits, checkpoint_bytes, encoded, zeros = stream_totals(built)

        p0 = zeros / encoded
        ideal = mask_entropy(p0) + (1.0 - p0)
        rans_payload = payload_bits[("fp32", "rans")] / 8.0
        archive = {}
        for container, side, coder, flat, every, ckey in VARIANTS:
            key, entry, _cosine = measure_variant(
                scratch, container, side, ckey, artifacts[(side, ckey)],
                built[(side, ckey)][0], payload_bits, checkpoint_bytes, names, reference,
                fp32_bytes)
            archive[key] = entry

        row = {
            "threshold": threshold,
            "sparsity": round(p0, 5),
            "survivors": int(encoded - zeros),
            "ideal_bits_per_weight": round(ideal, 4),
            "payload_bits_per_weight": round(payload_bits[("fp32", "rans")] / encoded, 4),
            "ideal_payload_bytes": round(ideal * encoded / 8, 1),
            "payload_bytes": round(rans_payload, 1),
            "payload_shortfall_percent": round(
                100 * (payload_bits[("fp32", "rans")] / encoded - ideal) / ideal, 2) if ideal else 0.0,
            "archive": archive,
        }
        rows.append(row)
        print(f"  tau {threshold:<5} sparsity {p0:6.2%}  ideal {ideal:.4f}  payload "
              f"{payload_bits[('fp32', 'rans')] / encoded:.4f} b/w  "
              f"rANS packed fp32 {archive['packed_fp32_rans']['bytes']:,} B")

    def crossing(ratios: list, level: int, variant: str) -> dict:
        for index, value in enumerate(ratios):
            if value >= level:
                below = rows[index - 1] if index else None
                this = rows[index]
                return {"level": level, "threshold": this["threshold"],
                        "sparsity": this["sparsity"], "ratio": value,
                        "cosine": this["archive"][variant]["cosine"],
                        "archive_bytes": this["archive"][variant]["bytes"],
                        "between": None if below is None else
                        {"threshold_below": below["threshold"],
                         "sparsity_below": below["sparsity"],
                         "ratio_below": below["archive"][variant]["ratio"]}}
        return {"level": level, "threshold": None}

    variants = []
    for container, side, coder, flat, every, ckey in VARIANTS:
        key = f"{container}_{side}_{ckey}"
        packed_additive = [row["archive"][key]["non_payload_bytes"] for row in rows]
        freed = [row["archive"][key]["payload_free_bytes"] for row in rows]
        # Packed and zip files subtract exactly, so their floor is the additive non-payload;
        # a deflated file has one stream, so its floor is the smallest payload-free file.
        floor = min(packed_additive) if container != "deflate" else min(freed)
        ratios = [row["archive"][key]["ratio"] for row in rows]
        best = max(range(len(rows)), key=lambda index: ratios[index])
        crossings = [crossing(ratios, level, key) for level in (25, 50, 100)]
        entry = {
            "key": key,
            "container": container,
            "side_dtype": side,
            "coding": ckey,
            "flat": bool(flat),
            "checkpoint_every": int(every),
            "floor_kind": "non_payload" if container != "deflate" else "payload_free_file",
            "floor_bytes": int(floor),
            "non_payload_bytes": int(min(
                row["archive"][f"packed_{side}_{ckey}"]["non_payload_bytes"] for row in rows)),
            "payload_free_floor_bytes": int(min(freed)),
            "ratio_ceiling": round(fp32_bytes / floor, 1),
            "best": {"threshold": rows[best]["threshold"], "sparsity": rows[best]["sparsity"],
                     "archive_bytes": rows[best]["archive"][key]["bytes"],
                     "ratio": ratios[best], "cosine": rows[best]["archive"][key]["cosine"],
                     "payload_free_bytes": rows[best]["archive"][key]["payload_free_bytes"]},
            "crossings": crossings,
        }
        variants.append(entry)
        saved = [100 * (row["archive"][f"packed_{side}_{ckey}"]["bytes"]
                        - row["archive"][key]["bytes"])
                 / row["archive"][f"packed_{side}_{ckey}"]["bytes"]
                 for row in rows] if container == "deflate" else []
        print(f"  {key:<28} floor {entry['floor_bytes']:,} B ({entry['floor_kind']}) -> "
              f"ceiling {entry['ratio_ceiling']:.1f}x; best {entry['best']['archive_bytes']:,} B "
              f"({entry['best']['ratio']:.2f}x) at {entry['best']['sparsity']:.2%}"
              + (f"; deflate saves {min(saved):.1f}-{max(saved):.1f}%" if saved else ""))

    payload = {
        "task": "526k-parameter MLP; the ideal sparse code of §6 stored with the archive's rANS "
                "coder, at fourteen thresholds in every container, side precision and stream "
                "coding the writer offers, sparsity read from the artifacts",
        "model_parameters": parameters,
        "fp32_bytes": fp32_bytes,
        "coder": {"name": "rans", "model": "static order-0",
                  "scale_bits": RansCoder.SCALE_BITS},
        "ideal": "h(p0) + (1 - p0) bits per weight, as §6's Table 121 prices it",
        "containers": list(CONTAINERS),
        "side_dtypes": list(SIDES),
        "codings": [coding_key(*coding) for coding in CODINGS],
        "checkpoint_every": 4096,
        "code_values": "a sparse-mode option; a ternary archive has no 8-bit value stream, so "
                       "it changes none of these files",
        "floor_kind": "packed and zip files subtract (file - payload - checkpoints - scales - "
                      "verbatim); deflated files cannot, so their floor is the smallest "
                      "payload-free file",
        "variants": variants,
        "rows": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sparse_ideal.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "sparse_ideal.js").write_text("window.BAT_SPARSE_IDEAL = " + json.dumps(payload) + ";\n",
                                          encoding="utf-8")
    print(f"wrote {DATA / 'sparse_ideal.json'}")
    folder.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
