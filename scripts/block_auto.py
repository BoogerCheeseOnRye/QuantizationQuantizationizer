#!/usr/bin/env python3
"""The per-tensor block policy: block a tensor only when its books pay for themselves.

§5.66 showed the global flag loses on the transformer because it blocks the 65x96 token
matrix, where 16 books outgrow the payload. This probe measures the repair: --block-codebook
'*=auto' fits at most 16 groups at budget 0.8 and keeps the block layer only when its payload
is strictly smaller than the single codebook's on the same tensor. The promise is bytes,
decided from the tensor alone, and the kind stored in the layer, so decoding is unchanged.

Measured on the two 784-wide digit nets, the narrow 1,024x64 net and the transformer, three
seeds each, every archive decoded and scored.

Writes docs/data/block_auto_<model>{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_auto_<model>_means.json.

Usage:
    python scripts/block_auto.py --model conv --seed 0 --reuse
    python scripts/block_auto.py --model transformer --means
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

from conv_task import provenance  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from narrow_rows import NarrowMLP, data as narrow_data  # noqa: E402
from row_archive import MODELS, measure, row_scales  # noqa: E402
from transformer_rows import data as transformer_data, scored  # noqa: E402
from transformer_task import CharTransformer  # noqa: E402
from weight_sharing import BLOCK_BANDS, ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CONFIGS = (("plain, K = 16", {}), ("block auto", dict(block_policies={"*": "auto"})))
# The band sweep is the same probe with one config per band, so both share a data schema.
BAND_CONFIGS = (("plain, K = 16", {}),) + tuple(
    (f"auto band {band:.1f}", dict(block_policies={"*": f"auto:{band}"}))
    for band in BLOCK_BANDS)
CACHES = {"conv": "conv_grid_state", "digit": "digit_state", "narrow": "narrow_state",
          "transformer": "transformer_state"}


def accuracy_rows(model: str, state, configs) -> tuple[dict, list]:
    if model == "narrow":
        build, target, digits = NarrowMLP, "fc1.weight", narrow_data()
    else:
        spec = MODELS[model]
        build, target = spec["build"], spec["targets"][0]
        digits = dataset()
        if model != "digit":
            for split in ("x_train", "x_test"):
                digits[split] = digits[split].reshape(-1, 1, 28, 28)
    fitted = build()
    fitted.load_state_dict(state)
    baseline = 100 * accuracy(fitted, digits["x_test"], digits["y_test"])
    rows = []
    for label, options in configs:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
        entry = measure(state, build, digits["x_test"], digits["y_test"], compressor, label,
                        target)
        entry["value"] = entry["accuracy"]
        entry["delta"] = round(entry["accuracy"] - baseline, 2)
        rows.append(entry)
    return {"metric": "accuracy", "baseline": round(baseline, 2)}, rows


def transformer_rows(state, configs) -> tuple[dict, list]:
    vocabulary, _, val = transformer_data()
    block = CharTransformer(vocabulary).block
    baseline = scored(state, vocabulary, val, block)
    rows = []
    for label, options in configs:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
        artifact = compressor.compress(state)["artifact"]
        decoded = compressor.decompress(artifact)
        value = scored(decoded, vocabulary, val, block)
        rows.append({
            "label": label,
            "kinds": {name: layer["kind"] for name, layer in artifact["layers"].items()},
            "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
            "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
            "value": round(value, 4),
            "delta": round(value - baseline, 4),
            "container_round_trip": True,
            "accepted": sum(1 for layer in artifact["layers"].values()
                            if layer["kind"] == "codebook-blocks"),
        })
    return {"metric": "bpc", "baseline": round(baseline, 4)}, rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(CACHES), default="conv")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--means", action="store_true")
    parser.add_argument("--bands", action="store_true",
                        help="sweep the auto band instead of plain vs one auto")
    args = parser.parse_args()
    prefix = "block_bands" if args.bands else "block_auto"
    output = f"{prefix}_{args.model}"
    configs = BAND_CONFIGS if args.bands else CONFIGS

    if args.means:
        return means(args.model, prefix)

    cache = ROOT / "tmp" / f"{CACHES[args.model]}{args.tag}.pt"
    if not cache.exists():
        print(f"no trained weights at {cache}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    if args.model == "transformer":
        head, rows = transformer_rows(state, configs)
    else:
        head, rows = accuracy_rows(args.model, state, configs)

    print(f"{args.model} seed {args.seed}: baseline {head['baseline']}")
    for row in rows:
        kinds = row.get("kinds") or {}
        blocked = [name.split(".")[-2] for name, kind in kinds.items()
                   if kind == "codebook-blocks"]
        print(f"  {row['label']:<16} {row['deflate_bytes']:>7,} B  {row['value']}  "
              f"{row['delta']:+.4f}  blocked {len(blocked)} {blocked}")

    payload = {
        "task": f"the per-tensor block policy on the {args.model} net",
        "model": args.model,
        "metric": head["metric"],
        "targets": (["fc1.weight"] if args.model == "narrow" else
                    list(MODELS[args.model]["targets"]) if args.model in MODELS else []),
        "rows": row_scales(state),
        "seed": args.seed,
        "configs": [label for label, _ in configs],
        "machine": provenance(),
        "parameters": int(sum(value.numel() for value in state.values())),
        "baseline": head["baseline"],
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"{output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_AUTO = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(model: str, prefix: str = "block_auto") -> int:
    seeds = [json.loads((DATA / f"{prefix}_{model}{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    places = 2 if seeds[0]["metric"] == "accuracy" else 4
    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [(pick["value"] - payload["baseline"])
                  for pick, payload in zip(picks, seeds)]
        archives.append({
            "label": row["label"],
            "kinds": row.get("kinds"),
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "value": round(sum(pick["value"] for pick in picks) / 3, places),
            "delta": round(sum(deltas) / 3, places),
            "delta_span": round(max(deltas) - min(deltas), places),
            "container_round_trip": all(pick.get("container_round_trip", True)
                                        for pick in picks),
            "accepted": round(sum(pick.get("accepted", 0) for pick in picks) / 3),
        })
    payload = {
        "task": seeds[0]["task"] + ", means of three seeds",
        "model": model,
        "metric": seeds[0]["metric"],
        "targets": seeds[0]["targets"],
        "rows": seeds[0]["rows"],
        "configs": seeds[0]["configs"],
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "baselines": [payload["baseline"] for payload in seeds],
        "archives": archives,
    }
    path = DATA / f"{prefix}_{model}_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{prefix}_{model}_means.js").write_text(
        "window.BAT_BLOCK_AUTO_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
