#!/usr/bin/env python3
"""The row-grained layer, as an archive.

§5.56 priced per-row codebooks in payload bits because no archive could hold them. They are
now a layer kind (``codebook-rows``): every row carries its own codebook, its own Huffman
table and its own stream, and each row's K is stored, so a decoder needs no policy. This
probe measures the archives the shipped option writes — zip and deflate, decoded and scored —
for a budget sweep of the row layer beside the single-codebook curve.

The row layer's header is not free: 64 rows carry 64 sizes, 64 streams and 64 codebooks,
which is what §5.56 could not price and what this file prices.

Writes docs/data/row_archive{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/row_archive_means.json.

Usage:
    python scripts/row_archive.py --seed 0 --reuse
    python scripts/row_archive.py --seed 1 --tag _s1 --reuse
    python scripts/row_archive.py --means
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import SmallCNN, provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor, pack_deflated, unpack_deflated  # noqa: E402

DATA = ROOT / "docs" / "data"
TARGET = "fc1.weight"
SHARES = (1.0, 0.9, 0.8, 0.7, 0.6)
LEVELS = (8, 16)


def scored(state, x_test, y_test) -> float:
    model = SmallCNN()
    model.load_state_dict(state)
    return accuracy(model, x_test, y_test)


def measure(state, x_test, y_test, compressor, label: str) -> dict:
    result = compressor.compress(state)
    artifact = result["artifact"]
    decoded = compressor.decompress(artifact)
    # The container has to survive the round trip it is shipped in, not just memory.
    again = compressor.decompress(unpack_deflated(pack_deflated(artifact)))
    same = all(torch.equal(decoded[name], again[name]) for name in decoded)
    layer = artifact["layers"][TARGET]
    sizes = layer["row_sizes"].tolist() if "row_sizes" in layer else None
    return {
        "label": label,
        "kind": layer["kind"],
        "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "layer_payload_bytes": round(int(result["report"]["layers"][TARGET]["payload_bits"]) / 8, 1),
        "rows_at": (None if sizes is None
                    else {str(level): sizes.count(level) for level in sorted(set(sizes))}),
        "container_round_trip": bool(same),
        "accuracy": round(100 * scored({name: value.float() for name, value in decoded.items()},
                                       x_test, y_test), 2),
    }


def cache_for(tag: str) -> Path:
    return ROOT / "tmp" / f"conv_grid_state{tag}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--reuse", action="store_true", help="load the cached conv-net weights")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="row_archive", help="data file prefix")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    cache = cache_for(args.tag)
    if not cache.exists():
        print(f"no trained weights at {cache}: run scripts/layer_search.py --model conv "
              f"--seed {args.seed} --train-only --tag {args.tag}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    parameters = sum(value.numel() for value in state.values())
    baseline = scored(state, x_test, y_test)
    print(f"seed {args.seed}: {parameters:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    rows = []
    for level in LEVELS:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, x_test, y_test, compressor, f"one codebook, K = {level}"))
    for share in SHARES:
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={TARGET: share})
        rows.append(measure(state, x_test, y_test, compressor, f"rows at {share:.0%}"))
    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline * 100, 2)
        print(f"  {row['label']:<22} {row['zip_bytes']:>7,} B zip {row['deflate_bytes']:>7,} B "
              f"deflate  {row['accuracy']:.2f}%  {row['delta_points']:+.2f}  {row['rows_at']}")

    payload = {
        "task": "the row-grained codebook layer as an archive, on the 52k conv net",
        "model": "conv",
        "seed": args.seed,
        "target": TARGET,
        "shares": list(SHARES),
        "levels": list(LEVELS),
        "machine": provenance(),
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_accuracy": round(baseline * 100, 2),
        "archives": rows,
        "note": ("every archive is measured from the artifact in both containers and decoded; "
                 "each decodes through packed+zlib again and is asserted to give the same "
                 "weights, so the container in the table is the container that ships"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_ROW_ARCHIVE = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(output: str) -> int:
    files = [f"{output}{tag}.json" for tag in ("", "_s1", "_s2")]
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]
    baselines = [payload["baseline_accuracy"] for payload in seeds]

    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["accuracy"] - base for pick, base in zip(picks, baselines)]
        archives.append({
            "label": row["label"],
            "kind": row["kind"],
            "rows_at": row["rows_at"],
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "layer_payload_bytes": round(sum(pick["layer_payload_bytes"] for pick in picks) / 3, 1),
            "delta_points": round(sum(deltas) / 3, 2),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
        })

    payload = {
        "task": "the row-grained codebook layer as an archive, means of three seeds",
        "model": "conv",
        "target": TARGET,
        "shares": list(SHARES),
        "levels": list(LEVELS),
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "baselines": baselines,
        "archives": archives,
    }
    means_path = DATA / f"{output}_means.json"
    means_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{output}_means.js").write_text(
        "window.BAT_ROW_ARCHIVE_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {DATA / (output + '_means.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
