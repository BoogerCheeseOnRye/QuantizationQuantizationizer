#!/usr/bin/env python3
"""Enumerate the per-tensor choice instead of walking to it.

§5.51 chose a mixture by downgrading, one tensor at a time, whichever downgrade cost the
least accuracy *from where the walk already was*. §5.52 wrote that mixture as a real
archive. But a greedy walk cannot see that a step it took early was a mistake, and the
walk's rule says nothing about the container: it ranked steps by payload bytes.

Now that the field exists, every assignment can be built. This enumerates all 16 assignments
of K = 4 or K = 16 to the four weight tensors, measures each archive in zip and deflate,
decodes it and scores it — so the question is no longer "what does a greedy walk find" but
"what is the best assignment at this archive size", and the greedy answer can be checked
against it.

Two levels rather than five, because the question is which tensors can afford the small
codebook at all; §5.51's table already prices the intermediate K = 8 per tensor. A layer is
named in the header only when it differs from the archive's default, which is how the option
is meant to be used.

Writes docs/data/layer_search{,_s1,_s2}.json and, from --means,
docs/data/layer_search_means.json (each with a .js twin).

Usage:
    python scripts/layer_search.py                 # train 3 epochs, 16 assignments
    python scripts/layer_search.py --seed 1 --tag _s1
    python scripts/layer_search.py --reuse         # reuse weights trained by layer_choice.py
    python scripts/layer_search.py --means         # the three-seed means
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
from conv_task import cosine, provenance, train  # noqa: E402
from layer_choice import CACHE, WEIGHTS, scored  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
LEVELS = (4, 16)
GREEDY = (4, 4, 4, 16)


def label(combo) -> str:
    return "/".join(str(level) for level in combo)


def measure(state, x_test, y_test, baseline, fp32_bytes, combo):
    """One assignment: its archive in both containers, and the model it decodes to."""
    sizes = {name: level for name, level in zip(WEIGHTS, combo) if level != 16}
    compressor = ModelCompressor(mode="codebook", codebook_size=16, layer_codebook_sizes=sizes)
    result = compressor.compress(state)
    artifact = result["artifact"]
    decoded = compressor.decompress(artifact)
    score = scored({name: value.float() for name, value in decoded.items()}, x_test, y_test)
    return {
        "assignment": label(combo),
        "levels": list(combo),
        "named_layers": sizes,
        "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
        "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
        "payload_bytes": round(sum(int(result["report"]["layers"][name]["payload_bits"])
                                   for name in WEIGHTS) / 8, 1),
        "accuracy": round(score * 100, 2),
        "delta_points": round((score - baseline) * 100, 2),
        "cosine": round(cosine(state, decoded), 5),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--reuse", action="store_true",
                        help="load the trained weights from tmp/ instead of training")
    parser.add_argument("--tag", default="", help="suffix for the data files, e.g. _s1")
    parser.add_argument("--means", action="store_true",
                        help="write the three-seed means from the existing per-seed files")
    args = parser.parse_args()

    if args.means:
        return means()

    data = dataset()
    for split in ("x_train", "x_test"):
        data[split] = data[split].reshape(-1, 1, 28, 28)
    x_test, y_test = data["x_test"], data["y_test"]

    cache = CACHE.with_name(f"layer_choice_state{args.tag}.pt")
    if args.reuse and cache.exists():
        state = torch.load(cache, map_location="cpu", weights_only=True)
        print(f"loaded trained weights from {cache}")
    else:
        torch.manual_seed(args.seed)
        model = ConvHeavy()
        train(model, data, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)

    weights = sum(value.numel() for value in state.values())
    fp32_bytes = weights * 4
    baseline = scored(state, x_test, y_test)
    print(f"seed {args.seed}: {weights:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    rows = [measure(state, x_test, y_test, baseline, fp32_bytes, combo)
            for combo in itertools.product(LEVELS, repeat=len(WEIGHTS))]
    uniform = next(row for row in rows if row["assignment"] == label((16,) * len(WEIGHTS)))
    varied = [row for row in rows if row["assignment"] != uniform["assignment"]]
    uniform_k8 = measure(state, x_test, y_test, baseline, fp32_bytes, (8,) * len(WEIGHTS))

    for row in sorted(varied, key=lambda item: item["deflate_bytes"]):
        print(f"  {row['assignment']:<12} {row['zip_bytes']:>7,} B zip  "
              f"{row['deflate_bytes']:>7,} B deflate  {row['accuracy']:6.2f}%  "
              f"{row['delta_points']:+6.2f}")

    def best_at(budget: int, field: str = "deflate_bytes"):
        candidates = [row for row in varied if row[field] <= budget]
        return max(candidates, key=lambda row: row["accuracy"])

    greedy = next(row for row in rows if tuple(row["levels"]) == GREEDY)
    winners = {"uniform_k8": best_at(uniform_k8["deflate_bytes"]),
               "uniform_k16": best_at(uniform["deflate_bytes"])}
    dominated = [row["assignment"] for row in varied
                 if row["deflate_bytes"] <= greedy["deflate_bytes"]
                 and row["accuracy"] > greedy["accuracy"]]
    print(f"  best under K = 8 bytes: {winners['uniform_k8']['assignment']} "
          f"{winners['uniform_k8']['deflate_bytes']:,} B {winners['uniform_k8']['delta_points']:+.2f}")
    print(f"  greedy choice {label(GREEDY)} is beaten by {dominated or 'nothing'}")

    payload = {
        "task": "conv-dominant per-tensor codebook assignment, every assignment at two levels",
        "seed": args.seed,
        "epochs": args.epochs,
        "machine": provenance(),
        "baseline_accuracy": round(baseline * 100, 2),
        "parameters": int(weights),
        "fp32_bytes": int(fp32_bytes),
        "levels": list(LEVELS),
        "note": "every row is a real archive: compressed with that assignment, measured in both "
                "containers, decoded and scored; a tensor is named in the header only when it "
                "differs from the archive default of K = 16",
        "rows": rows,
        "uniform_k8": uniform_k8,
        "greedy": greedy["assignment"],
        "greedy_dominated_by": dominated,
        "best_under_k8_bytes": winners["uniform_k8"]["assignment"],
        "best_under_k16_bytes": winners["uniform_k16"]["assignment"],
    }
    name = f"layer_search{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_LAYER_SEARCH = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means() -> int:
    """Average each assignment over the three seeds, keeping its spread."""
    files = ("layer_search.json", "layer_search_s1.json", "layer_search_s2.json")
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]

    rows = []
    for combo in itertools.product(LEVELS, repeat=len(WEIGHTS)):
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
                      if row["assignment"] != label((16,) * len(WEIGHTS))
                      and row["deflate_bytes"] <= budget]
        winner = max(candidates, key=lambda row: row["delta_points"])
        return {"assignment": winner["assignment"], "deflate_bytes": winner["deflate_bytes"],
                "zip_bytes": winner["zip_bytes"], "delta_points": winner["delta_points"],
                "delta_span": winner["delta_span"]}

    by_key = {row["assignment"]: row for row in rows}
    uniform16 = by_key[label((16,) * len(WEIGHTS))]
    k8 = [payload["uniform_k8"] for payload in seeds]
    k8_row = {
        "assignment": label((8,) * len(WEIGHTS)),
        "zip_bytes": int(round(sum(row["zip_bytes"] for row in k8) / 3)),
        "deflate_bytes": int(round(sum(row["deflate_bytes"] for row in k8) / 3)),
        "payload_bytes": round(sum(row["payload_bytes"] for row in k8) / 3, 1),
        "delta_points": round(sum(row["delta_points"] for row in k8) / 3, 2),
        "delta_span": round(max(row["delta_points"] for row in k8)
                            - min(row["delta_points"] for row in k8), 2),
        "delta_by_seed": [row["delta_points"] for row in k8],
    }
    greedy = by_key[label(GREEDY)]
    dominated = [row for row in rows
                 if row["deflate_bytes"] <= greedy["deflate_bytes"]
                 and row["delta_points"] >= greedy["delta_points"]
                 and row["assignment"] != greedy["assignment"]]

    payload = {
        "task": "conv-dominant per-tensor codebook assignment, means of three seeds",
        "seeds": [row["seed"] for row in seeds],
        "machine": provenance(),
        "levels": list(LEVELS),
        "note": "means over the three seed files; every row is a real archive measured in both "
                "containers and scored, and the spread is of the three held-out changes",
        "rows": rows,
        "uniform_k16": uniform16,
        "uniform_k8": k8_row,
        "greedy": greedy,
        "greedy_dominated_by": [row["assignment"] for row in dominated],
        "best_under_k8_bytes": best_at(k8_row["deflate_bytes"]),
        "best_under_k16_bytes": best_at(uniform16["deflate_bytes"]),
    }
    (DATA / "layer_search_means.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "layer_search_means.js").write_text(
        "window.BAT_LAYER_SEARCH_MEANS = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'layer_search_means.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
