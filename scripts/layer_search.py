#!/usr/bin/env python3
"""Enumerate the per-tensor choice instead of walking to it.

§5.51 chose a mixture by downgrading, one tensor at a time, whichever downgrade cost the
least accuracy *from where the walk already was*. §5.52 wrote that mixture as a real
archive. But a greedy walk cannot see that a step it took early was a mistake, and the
walk's rule says nothing about the container: it ranked steps by payload bytes.

Now that the field exists, every assignment can be built. This enumerates every assignment
of the requested codebook sizes to the four weight tensors, measures each archive in zip and
deflate, decodes it and scores it — so the question is no longer "what does a greedy walk
find" but "what is the best assignment at this archive size". §5.53 ran it over K = 4 and
K = 16; §5.54 added the middle level, where a tensor that wants more than a 4-entry
codebook but not a 16-entry one can ask for K = 8.

A layer is named in the header only when it differs from the archive default of K = 16,
which is how the option is meant to be used.

Writes docs/data/<output>{,_s1,_s2}.json and, from --means,
docs/data/<output>_means.json (each with a .js twin).

Usage:
    python scripts/layer_search.py                       # K = 4 or 16, 16 assignments
    python scripts/layer_search.py --levels 4 8 16       # 81 assignments
    python scripts/layer_search.py --seed 1 --tag _s1
    python scripts/layer_search.py --reuse               # reuse weights trained by layer_choice.py
    python scripts/layer_search.py --means               # the three-seed means and the frontier
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import SmallCNN, cosine, provenance, train  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
GREEDY = (4, 4, 4, 16)
MODELS = {
    "conv-dominant": {
        "build": ConvHeavy,
        "weights": ("conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"),
        "cache": "layer_choice_state",
    },
    "conv": {
        "build": SmallCNN,
        "weights": ("conv1.weight", "conv2.weight", "fc1.weight", "fc2.weight"),
        "cache": "conv_grid_state",
    },
}


def scored(state, build, x_test, y_test) -> float:
    model = build()
    model.load_state_dict(state)
    return accuracy(model, x_test, y_test)


def label(combo) -> str:
    return "/".join(str(level) for level in combo)


def frontier(rows) -> list:
    """Assignments that are not beaten on both axes: sorted by bytes, rising accuracy."""
    ordered = sorted(rows, key=lambda row: (row["deflate_bytes"], -row["delta_points"]))
    best, kept = None, []
    for row in ordered:
        if best is None or row["delta_points"] > best + 0.005:
            kept.append(row["assignment"])
            best = row["delta_points"]
    return kept


def measure(state, x_test, y_test, baseline, fp32_bytes, combo, weights, build):
    """One assignment: its archive in both containers, and the model it decodes to."""
    sizes = {name: level for name, level in zip(weights, combo) if level != 16}
    compressor = ModelCompressor(mode="codebook", codebook_size=16, layer_codebook_sizes=sizes)
    result = compressor.compress(state)
    artifact = result["artifact"]
    decoded = compressor.decompress(artifact)
    score = scored({name: value.float() for name, value in decoded.items()}, build,
                   x_test, y_test)
    return {
        "assignment": label(combo),
        "levels": list(combo),
        "named_layers": sizes,
        "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "payload_bytes": round(sum(int(result["report"]["layers"][name]["payload_bits"])
                                   for name in weights) / 8, 1),
        "accuracy": round(score * 100, 2),
        "delta_points": round((score - baseline) * 100, 2),
        "cosine": round(cosine(state, decoded), 5),
    }


def plain_totals(seeds, size: str):
    """The archive without the field, averaged over the seeds that recorded it."""
    if not all(payload.get("plain") for payload in seeds):
        return None
    zipped = sum(payload["plain"][size]["zip_bytes"] for payload in seeds) / len(seeds)
    deflated = sum(payload["plain"][size]["deflate_bytes"] for payload in seeds) / len(seeds)
    return {"zip_bytes": int(round(zipped)), "deflate_bytes": int(round(deflated))}


def cache_for(stem: str, seed: int) -> Path:
    """The trained weights do not depend on which grid is being swept."""
    folder = ROOT / "tmp"
    if seed == 0:
        return folder / f"{stem}.pt"
    return folder / f"{stem}_s{seed}.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--levels", type=int, nargs="+", default=[4, 16],
                        help="codebook sizes each tensor may take (default: 4 16)")
    parser.add_argument("--output", default="layer_search", help="data file prefix")
    parser.add_argument("--model", choices=sorted(MODELS), default="conv-dominant",
                        help="which net to sweep (default: the §5.49 conv-dominant one)")
    parser.add_argument("--train-only", action="store_true",
                        help="train and cache the weights, then stop")
    parser.add_argument("--reuse", action="store_true",
                        help="load the trained weights from tmp/ instead of training")
    parser.add_argument("--tag", default="", help="suffix for the data files, e.g. _s1")
    parser.add_argument("--means", action="store_true",
                        help="write the three-seed means and the frontier from the per-seed files")
    args = parser.parse_args()

    if args.means:
        return means(args.output)

    levels = tuple(int(level) for level in args.levels)
    spec = MODELS[args.model]
    build = spec["build"]
    weights = tuple(spec["weights"])
    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    cache = cache_for(spec["cache"], args.seed)
    if args.reuse and cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        print(f"loaded trained weights from {cache}")
    else:
        torch.manual_seed(args.seed)
        model = build()
        train(model, data, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)
    if args.train_only:
        print(f"cached trained weights in {cache}")
        return 0

    parameters = sum(value.numel() for value in state.values())
    fp32_bytes = parameters * 4
    baseline = scored(state, build, x_test, y_test)
    print(f"{args.model} seed {args.seed}: {parameters:,} weights, "
          f"FP32 test accuracy {baseline * 100:.2f}%")

    rows = [measure(state, x_test, y_test, baseline, fp32_bytes, combo, weights, build)
            for combo in itertools.product(levels, repeat=len(weights))]
    uniform = next(row for row in rows if row["assignment"] == label((16,) * len(weights)))
    varied = [row for row in rows if row["assignment"] != uniform["assignment"]]
    uniform_k8 = measure(state, x_test, y_test, baseline, fp32_bytes, (8,) * len(weights),
                         weights, build)
    # The archive a reader gets without the field: one --codebook-size, no map.
    plain = {}
    for size in (8, 16):
        compressor = ModelCompressor(mode="codebook", codebook_size=size)
        artifact = compressor.compress(state)["artifact"]
        plain[size] = {
            "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
            "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        }
        print(f"  plain --codebook-size {size:<2} {plain[size]['zip_bytes']:>7,} B zip  "
              f"{plain[size]['deflate_bytes']:>7,} B deflate")

    kept = frontier(rows)
    for row in sorted(varied, key=lambda item: item["deflate_bytes"]):
        if row["assignment"] in kept:
            print(f"  {row['assignment']:<12} {row['zip_bytes']:>7,} B zip  "
                  f"{row['deflate_bytes']:>7,} B deflate  {row['accuracy']:6.2f}%  "
                  f"{row['delta_points']:+6.2f}")

    def best_at(budget: int):
        candidates = [row for row in varied if row["deflate_bytes"] <= budget]
        return max(candidates, key=lambda row: row["accuracy"])

    winners = {"uniform_k8": best_at(uniform_k8["deflate_bytes"]),
               "uniform_k16": best_at(uniform["deflate_bytes"])}
    equal = [row for row in varied if row["delta_points"] >= uniform_k8["delta_points"] - 0.01]
    cheapest = min(equal, key=lambda row: row["deflate_bytes"]) if equal else None
    greedy = next(row for row in rows if tuple(row["levels"]) == GREEDY)
    dominated = [row["assignment"] for row in varied
                 if row["deflate_bytes"] <= greedy["deflate_bytes"]
                 and row["accuracy"] > greedy["accuracy"]]
    print(f"  best under K = 8 bytes: {winners['uniform_k8']['assignment']} "
          f"{winners['uniform_k8']['deflate_bytes']:,} B {winners['uniform_k8']['delta_points']:+.2f}")
    if cheapest:
        print(f"  cheapest as good as K = 8 on the mean: {cheapest['assignment']} "
              f"{cheapest['deflate_bytes']:,} B {cheapest['delta_points']:+.2f}")

    payload = {
        "task": "conv-dominant per-tensor codebook assignment, every assignment at the given levels",
        "seed": args.seed,
        "epochs": args.epochs,
        "machine": provenance(),
        "model": args.model,
        "weights": list(weights),
        "baseline_accuracy": round(baseline * 100, 2),
        "parameters": int(parameters),
        "fp32_bytes": int(fp32_bytes),
        "levels": list(levels),
        "note": "every row is a real archive: compressed with that assignment, measured in both "
                "containers, decoded and scored; a tensor is named in the header only when it "
                "differs from the archive default of K = 16",
        "rows": rows,
        "frontier": kept,
        "plain": {str(size): value for size, value in plain.items()},
        "uniform_k8": uniform_k8,
        "greedy": greedy["assignment"],
        "greedy_dominated_by": dominated,
        "best_under_k8_bytes": winners["uniform_k8"]["assignment"],
        "best_under_k16_bytes": winners["uniform_k16"]["assignment"],
        "cheapest_as_good_as_k8": cheapest["assignment"] if cheapest else None,
    }
    name = f"{args.output}{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_LAYER_SEARCH = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means(output: str) -> int:
    """Average each assignment over the three seeds, keep its spread, and cut the frontier."""
    files = (f"{output}.json", f"{output}_s1.json", f"{output}_s2.json")
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]
    levels = seeds[0]["levels"]
    tensors = len(seeds[0]["rows"][0]["levels"])

    rows = []
    for combo in itertools.product(levels, repeat=tensors):
        key = label(combo)
        picked = [next(row for row in payload["rows"] if row["assignment"] == key)
                  for payload in seeds]
        deltas = [row["delta_points"] for row in picked]
        rows.append({
            "assignment": key,
            "levels": list(combo),
            "zip_bytes": int(round(sum(row["zip_bytes"] for row in picked) / len(picked))),
            "deflate_bytes": int(round(sum(row["deflate_bytes"] for row in picked) / len(picked))),
            "payload_bytes": round(sum(row["payload_bytes"] for row in picked) / len(picked), 1),
            "delta_points": round(sum(deltas) / len(deltas), 2),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "delta_by_seed": deltas,
        })

    def best_at(budget: int):
        candidates = [row for row in rows
                      if row["assignment"] != label((16,) * tensors)
                      and row["deflate_bytes"] <= budget]
        winner = max(candidates, key=lambda row: row["delta_points"])
        return {"assignment": winner["assignment"], "deflate_bytes": winner["deflate_bytes"],
                "zip_bytes": winner["zip_bytes"], "delta_points": winner["delta_points"],
                "delta_span": winner["delta_span"]}

    by_key = {row["assignment"]: row for row in rows}
    k8 = [payload["uniform_k8"] for payload in seeds]
    k8_row = {
        "assignment": label((8,) * tensors),
        "zip_bytes": int(round(sum(row["zip_bytes"] for row in k8) / 3)),
        "deflate_bytes": int(round(sum(row["deflate_bytes"] for row in k8) / 3)),
        "payload_bytes": round(sum(row["payload_bytes"] for row in k8) / 3, 1),
        "delta_points": round(sum(row["delta_points"] for row in k8) / 3, 2),
        "delta_span": round(max(row["delta_points"] for row in k8)
                            - min(row["delta_points"] for row in k8), 2),
        "delta_by_seed": [row["delta_points"] for row in k8],
    }
    uniform16 = by_key[label((16,) * tensors)]
    kept = frontier(rows)
    equal = [row for row in rows
             if row["assignment"] != label((16,) * tensors)
             and row["delta_points"] >= k8_row["delta_points"] - 0.01]
    cheapest = min(equal, key=lambda row: row["deflate_bytes"]) if equal else None
    greedy = by_key[label(GREEDY)]
    dominated = [row["assignment"] for row in rows
                 if row["deflate_bytes"] <= greedy["deflate_bytes"]
                 and row["delta_points"] >= greedy["delta_points"]
                 and row["assignment"] != greedy["assignment"]]

    payload = {
        "task": "per-tensor codebook assignment, means of three seeds",
        "model": seeds[0].get("model", "conv-dominant"),
        "weights": seeds[0].get("weights"),
        "seeds": [row["seed"] for row in seeds],
        "machine": provenance(),
        "levels": levels,
        "note": "means over the three seed files; every row is a real archive measured in both "
                "containers and scored, and the spread is of the three held-out changes; the "
                "frontier keeps the assignments no other row beats on both bytes and accuracy",
        "rows": rows,
        "frontier": kept,
        "frontier_rows": [by_key[key] for key in kept],
        "plain_k8": plain_totals(seeds, "8"),
        "plain_k16": plain_totals(seeds, "16"),
        "uniform_k16": uniform16,
        "uniform_k8": k8_row,
        "greedy": greedy,
        "greedy_dominated_by": dominated,
        "best_under_k8_bytes": best_at(k8_row["deflate_bytes"]),
        "best_under_k16_bytes": best_at(uniform16["deflate_bytes"]),
        "cheapest_as_good_as_k8": cheapest,
    }
    (DATA / f"{output}_means.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{output}_means.js").write_text(
        "window.BAT_LAYER_SEARCH_MEANS = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (output + '_means.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
