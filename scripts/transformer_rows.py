#!/usr/bin/env python3
"""The row-grained layer on a transformer, where the rows are 96 and 384 wide.

§5.57–§5.61 measured the row layer on conv nets and an MLP, all of whose wide tensors are
784 weights a row. The transformer in §5.31 is the model family the codec was least tested
on, and its matrices come in two row widths: the feed-forward *up* projection is 384×96,
whose rows are 96 weights, and the *down* projection is 96×384, whose rows are 384. This
probe trains the same 2-layer, 96-wide character model and measures the row layer on both,
so the width that §5.58 priced at 432, 288 and 144 is measured at 384 and 96 inside one
model, with the held-out cost in bits per character.

Writes docs/data/<output>{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/<output>_means.json.

Usage:
    python scripts/transformer_rows.py --seed 0 --train
    python scripts/transformer_rows.py --seed 1 --tag _s1 --train
    python scripts/transformer_rows.py --means
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_task import provenance  # noqa: E402
from row_archive import row_scales  # noqa: E402
from transformer_task import CharTransformer, corpus, evaluate, train  # noqa: E402
from weight_sharing import ModelCompressor, pack_deflated, unpack_deflated  # noqa: E402

DATA = ROOT / "docs" / "data"
SHARES = (1.0, 0.9, 0.8, 0.7, 0.6)
LEVELS = (8, 16)
# The two feed-forward projections: 384 rows of 96 weights, and 96 rows of 384.
TARGETS = ("encoder.layers.1.linear1.weight", "encoder.layers.1.linear2.weight")


def data():
    text = corpus()
    vocabulary = sorted(set(text))
    index = {c: i for i, c in enumerate(vocabulary)}
    codes = torch.tensor([index[c] for c in text], dtype=torch.long)
    split = int(codes.numel() * 0.9)
    return len(vocabulary), codes[:split], codes[split:]


def scored(state, vocabulary: int, val, block: int) -> float:
    """Held-out bits per character of a state dict, through the model it came from."""
    model = CharTransformer(vocabulary)
    model.load_state_dict({name: value.float() for name, value in state.items()})
    return evaluate(model, val, block) / math.log(2)


def measure(state, vocabulary, val, block, compressor, label, target, baseline) -> dict:
    result = compressor.compress(state)
    artifact = result["artifact"]
    decoded = compressor.decompress(artifact)
    again = compressor.decompress(unpack_deflated(pack_deflated(artifact)))
    same = all(torch.equal(decoded[name], again[name]) for name in decoded)
    layer = artifact["layers"][target]
    sizes = layer["row_sizes"].tolist() if "row_sizes" in layer else None
    bpc = scored(decoded, vocabulary, val, block)
    return {
        "label": label,
        "target": target,
        "kind": layer["kind"],
        "row_policy": artifact["config"].get("row_codebook_shares"),
        "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "layer_payload_bytes": round(int(result["report"]["layers"][target]["payload_bits"]) / 8, 1),
        "rows_at": (None if sizes is None
                    else {str(level): sizes.count(level) for level in sorted(set(sizes))}),
        "container_round_trip": bool(same),
        "bits_per_char": round(bpc, 4),
        "delta_bits": round(bpc - baseline, 4),
    }


def cache_for(tag: str) -> Path:
    return ROOT / "tmp" / f"transformer_state{tag}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train", action="store_true", help="train the weights if not cached")
    parser.add_argument("--reuse", action="store_true", help="load the cached weights")
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="transformer_rows", help="data file prefix")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    vocabulary, train_data, val_data = data()
    cache = cache_for(args.tag)
    if args.train and not cache.exists():
        torch.manual_seed(args.seed)
        model = CharTransformer(vocabulary)
        train(model, train_data[: 16000 * model.block], args.steps, model.block)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if not cache.exists():
        print(f"no trained weights at {cache}: pass --train or run the job that trains them "
              f"(seed {args.seed})", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)

    block = CharTransformer(vocabulary).block
    parameters = sum(value.numel() for value in state.values())
    baseline = scored(state, vocabulary, val_data, block)
    print(f"transformer seed {args.seed}: {parameters:,} weights, "
          f"FP32 val {baseline:.4f} bits/char")

    rows = []
    for level in LEVELS:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, vocabulary, val_data, block, compressor,
                            f"one codebook, K = {level}", TARGETS[1], baseline))
    compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                 row_codebook_shares={"*": "auto"})
    rows.append(measure(state, vocabulary, val_data, block, compressor,
                        "rows auto, every tensor", TARGETS[1], baseline))
    compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                 row_codebook_shares={"*": "auto:0.10:1.00"})
    rows.append(measure(state, vocabulary, val_data, block, compressor,
                        "rows auto, save 10%, band 1", TARGETS[1], baseline))
    for target in TARGETS:
        for share in SHARES:
            compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                         row_codebook_shares={target: share})
            rows.append(measure(state, vocabulary, val_data, block, compressor,
                                f"rows {target.split('.')[-2]} at {share:.0%}",
                                target, baseline))
    for row in rows:
        print(f"  {row['label']:<38} {row['deflate_bytes']:>8,} B  "
              f"{row['bits_per_char']:.4f} bpc  {row['delta_bits']:+.4f}  {row['rows_at']}")

    payload = {
        "task": "the row-grained codebook layer on a TinyShakespeare char transformer",
        "seed": args.seed,
        "steps": args.steps,
        "parameters": int(parameters),
        "fp32_bytes": int(parameters * 4),
        "baseline_bits_per_char": round(baseline, 4),
        "targets": list(TARGETS),
        "rows": {name: row_scales(state)[name] for name in TARGETS},
        "shares": list(SHARES),
        "levels": list(LEVELS),
        "machine": provenance(),
        "archives": rows,
        "note": ("each archive is decoded, loaded into the model and scored on the held-out "
                 "10% of the corpus, so the bits per character in the table are measured on "
                 "the weights the archive actually carries"),
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_TRANSFORMER_ROWS = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(output: str) -> int:
    files = [f"{output}{tag}.json" for tag in ("", "_s1", "_s2")]
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]
    baselines = [payload["baseline_bits_per_char"] for payload in seeds]

    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["bits_per_char"] - base for pick, base in zip(picks, baselines)]
        archives.append({
            "label": row["label"],
            "target": row["target"],
            "kind": row["kind"],
            "row_policy": row.get("row_policy"),
            "rows_at": row["rows_at"],
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "layer_payload_bytes": round(sum(pick["layer_payload_bytes"]
                                             for pick in picks) / 3, 1),
            "delta_bits": round(sum(deltas) / 3, 4),
            "delta_span": round(max(deltas) - min(deltas), 4),
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
            "accepted": sum(1 for pick in picks if pick.get("row_policy")),
        })

    payload = {
        "task": "the row-grained codebook layer on a TinyShakespeare char transformer, "
                "means of three training runs",
        "seeds": [payload["seed"] for payload in seeds],
        "baselines": baselines,
        "targets": seeds[0]["targets"],
        "rows": seeds[0]["rows"],
        "shares": seeds[0]["shares"],
        "levels": seeds[0]["levels"],
        "machine": provenance(),
        "archives": archives,
    }
    path = DATA / f"{output}_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{output}_means.js").write_text(
        "window.BAT_TRANSFORMER_ROWS_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
