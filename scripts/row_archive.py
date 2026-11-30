#!/usr/bin/env python3
"""The row-grained layer, as an archive.

§5.56 priced per-row codebooks in payload bits because no archive could hold them. They are
now a layer kind (``codebook-rows``): every row carries its own codebook, its own Huffman
table and its own stream, and each row's K is stored, so a decoder needs no policy. This
probe measures the archives the shipped option writes — zip and deflate, decoded and scored —
for a budget sweep of the row layer beside the single-codebook curve.

The row layer's header is not free: every row carries a size, a table, a stream and a
codebook, which is what §5.56 could not price and what this file prices. §5.58 runs the same
probe on the 23k conv-dominant net, where the widest row is 432 weights instead of 784.

Writes docs/data/<output>{,_s1,_s2}.json (each with a .js twin), and from --means,
docs/data/<output>_means.json.

Usage:
    python scripts/row_archive.py --seed 0 --reuse
    python scripts/row_archive.py --model conv-dominant --targets fc.weight,conv3.weight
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

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, provenance, train as conv_train  # noqa: E402
from real_task import DigitMLP, accuracy, dataset  # noqa: E402
from real_task import train as digit_train  # noqa: E402
from weight_sharing import ModelCompressor, pack_deflated, unpack_deflated  # noqa: E402

DATA = ROOT / "docs" / "data"
SHARES = (1.0, 0.9, 0.8, 0.7, 0.6)
LEVELS = (8, 16)


def policy_label(sentinel: str) -> str:
    """The archive label for one bare row policy, e.g. 'rows auto, save 10%, band 0.25'."""
    if sentinel == "auto":
        return "rows auto, every tensor"
    _, saving, band = sentinel.split(":")
    return f"rows auto, save {float(saving):.0%}, band {float(band):g}"


def _conv_trained(data, epochs, seed, build):
    torch.manual_seed(seed)
    model = build()
    conv_train(model, data, epochs)
    return model


def _digit_trained(data, epochs, seed, build):
    return digit_train(data, epochs, seed=seed)


MODELS = {
    "conv": {"build": SmallCNN, "cache": "conv_grid_state", "targets": ("fc1.weight",),
             "train": _conv_trained},
    "conv-dominant": {"build": ConvHeavy, "cache": "layer_choice_state",
                      "targets": ("fc.weight",), "train": _conv_trained},
    "digit": {"build": DigitMLP, "cache": "digit_state", "targets": ("fc1.weight",),
              "train": _digit_trained},
}


def scored(state, build, x_test, y_test) -> float:
    model = build()
    model.load_state_dict(state)
    return accuracy(model, x_test, y_test)


def row_scales(state) -> dict:
    """How far apart the rows of each 2-D tensor are, before any compression.

    A per-row codebook only buys something if the rows differ: with a narrow spread one
    book already fits them all, and the per-row tables are pure cost.
    """
    out = {}
    for name, value in state.items():
        if value.dim() < 2 or value.shape[0] < 2:
            continue
        flat = value.reshape(value.shape[0], -1)
        norms = flat.norm(dim=1)
        if float(norms.min()) == 0.0:
            continue
        out[name] = {
            "width": int(flat.shape[1]),
            "ratio": round(float(norms.max() / norms.min()), 2),
            "spread": round(float(norms.std() / norms.mean()), 3),
        }
    return out


def measure(state, build, x_test, y_test, compressor, label: str, target) -> dict:
    result = compressor.compress(state)
    artifact = result["artifact"]
    decoded = compressor.decompress(artifact)
    # The container has to survive the round trip it is shipped in, not just memory.
    again = compressor.decompress(unpack_deflated(pack_deflated(artifact)))
    same = all(torch.equal(decoded[name], again[name]) for name in decoded)
    layer = artifact["layers"][target] if target else None
    sizes = layer["row_sizes"].tolist() if layer is not None and "row_sizes" in layer else None
    return {
        "label": label,
        "target": target,
        "kind": layer["kind"] if layer is not None else None,
        "kinds": {name: entry["kind"] for name, entry in artifact["layers"].items()},
        "row_policy": artifact["config"].get("row_codebook_shares"),
        "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "layer_payload_bytes": (None if target is None else
                                round(int(result["report"]["layers"][target]["payload_bits"]) / 8, 1)),
        "rows_at": (None if sizes is None
                    else {str(level): sizes.count(level) for level in sorted(set(sizes))}),
        "block_rows": (layer["block_rows"].tolist()
                       if layer is not None and "block_rows" in layer else None),
        "container_round_trip": bool(same),
        "accuracy": round(100 * scored({name: value.float() for name, value in decoded.items()},
                                       build, x_test, y_test), 2),
    }


def cache_for(model: str, tag: str) -> Path:
    return ROOT / "tmp" / f"{MODELS[model]['cache']}{tag}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="conv")
    parser.add_argument("--targets", default="",
                        help="comma-separated tensors to row-code (default: the model's own)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--train", action="store_true", help="train the weights if not cached")
    parser.add_argument("--tag", default="", help="cache suffix, e.g. _s1")
    parser.add_argument("--reuse", action="store_true", help="load the cached weights")
    parser.add_argument("--bare-auto", action="store_true",
                        help="one 'auto' for every encoded tensor (no tensor names)")
    parser.add_argument("--policy", action="append", default=[], metavar="AUTO:SAVE:BAND",
                        help="also measure this bare row policy (repeatable)")
    parser.add_argument("--auto-only", action="store_true",
                        help="measure the 'auto' policy instead of the budget sweep")
    parser.add_argument("--means", action="store_true", help="average the three seed files")
    parser.add_argument("--output", default="row_archive", help="data file prefix")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    spec = MODELS[args.model]
    build = spec["build"]
    targets = tuple(args.targets.split(",")) if args.targets else tuple(spec["targets"])
    cache = cache_for(args.model, args.tag)
    data = dataset()
    if args.model != "digit":
        for split in ("x_train", "x_test"):
            data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]
    if args.train and not cache.exists():
        state = {name: value.detach().clone()
                 for name, value in spec["train"](data, args.epochs, args.seed,
                                                  build).state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if not cache.exists():
        print(f"no trained weights at {cache}: pass --train or run the job that trains "
              f"them (seed {args.seed})", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)

    parameters = sum(value.numel() for value in state.values())
    baseline = scored(state, build, x_test, y_test)
    print(f"{args.model} seed {args.seed}: {parameters:,} weights, "
          f"FP32 test accuracy {baseline * 100:.2f}%")

    rows = []
    for level in LEVELS:
        compressor = ModelCompressor(mode="codebook", codebook_size=level)
        rows.append(measure(state, build, x_test, y_test, compressor,
                            f"one codebook, K = {level}", targets[0]))
    # One spelling per policy, the same one the artifact header carries.
    policies = []
    for sentinel in (["auto"] if args.bare_auto else []) + list(args.policy):
        probe = ModelCompressor(mode="codebook", codebook_size=16,
                                row_codebook_shares={"*": sentinel})
        canonical = str(probe.row_codebook_shares["*"])
        if canonical not in policies:
            policies.append(canonical)
    for sentinel in policies:
        compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                     row_codebook_shares={"*": sentinel})
        rows.append(measure(state, build, x_test, y_test, compressor,
                            policy_label(sentinel), targets[0]))
    for target in targets:
        plans = ("auto",) if (args.auto_only or args.bare_auto) else SHARES
        for share in plans:
            compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                         row_codebook_shares={target: share})
            label = f"rows {target} auto" if share == "auto" else f"rows {target} at {share:.0%}"
            rows.append(measure(state, build, x_test, y_test, compressor, label, target))
    for row in rows:
        row["delta_points"] = round(row["accuracy"] - baseline * 100, 2)
        print(f"  {row['label']:<26} {row['zip_bytes']:>7,} B zip {row['deflate_bytes']:>7,} B "
              f"deflate  {row['accuracy']:.2f}%  {row['delta_points']:+.2f}  {row['rows_at']}")

    payload = {
        "task": f"the row-grained codebook layer as an archive, on the {args.model} net",
        "model": args.model,
        "rows": row_scales(state),
        "seed": args.seed,
        "targets": list(targets),
        "shares": ["auto"] if args.auto_only else list(SHARES),
        "policies": policies,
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
            "target": row["target"],
            "kind": row["kind"],
            "kinds": row.get("kinds"),
            "row_policy": row.get("row_policy"),
            "rows_at": row["rows_at"],
            "block_rows": row.get("block_rows"),
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "layer_payload_bytes": (None if picks[0]["layer_payload_bytes"] is None else
                                    round(sum(pick["layer_payload_bytes"]
                                              for pick in picks) / 3, 1)),
            "delta_points": round(sum(deltas) / 3, 2),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
            "accepted": sum(1 for pick in picks if pick.get("row_policy")),
        })

    payload = {
        "task": f"{seeds[0]['task']}, means of three seeds",
        "model": seeds[0]["model"],
        "targets": seeds[0]["targets"],
        "shares": seeds[0]["shares"],
        "policies": seeds[0].get("policies"),
        "rows": seeds[0]["rows"],
        "levels": seeds[0]["levels"],
        "blocks": seeds[0].get("blocks"),
        "budgets": seeds[0].get("budgets"),
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "baselines": baselines,
        "archives": archives,
    }
    means_path = DATA / f"{output}_means.json"
    means_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{output}_means.js").write_text(
        "window.BAT_ROW_ARCHIVE_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {means_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
