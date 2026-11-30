#!/usr/bin/env python3
"""Which tensor should get the bits?

§5.50 swept the codebook and found the payload knee, but it swept one K *for the whole
model*. The conv-dominant net's four weight tensors are not the same problem: conv1 holds
nine weights per output channel, where a per-channel scale is 3.56 bits/weight before an
index is stored, while conv3 and the classifier carry thousands of weights each and are
where the fixed cost disappears. So the interesting question is not "which K" but "which K
for which tensor", and whether spending the same payload unevenly beats spending it evenly.

This measures it rather than assuming additivity. Every codebook K is compressed and
decoded once; each layer's replacement tensor and its exact payload bits are kept. A
mixture is then a state dict with each weight taken from one K's decode and every other
tensor at K = 16, loaded into the real model and scored on the held-out set — so the
accuracy of a mixed assignment is the accuracy of the model it builds, not a sum of
per-layer drops.

Then it walks from all-K = 16 down to all-K = 4 by downgrading, one layer at a time, the
layer whose downgrade costs the least accuracy, re-measuring after every step. Where that
path crosses uniform K = 8's payload is the number this probe exists for: if mixing at
equal bytes is no better than the uniform choice, then a per-layer scheme field in the
archive would buy nothing and should not be built.

The archive format stores one mode per archive, so a mixed assignment cannot be written by
the shipped format yet; payload bytes are exact (they come from the codec's own bit
counts, and a tensor's payload does not depend on its neighbours), while the container and
table bytes of a mixed archive are not priced here. That is the v4 question §5.49 and the
layout round left open, and it is only worth opening if this shows something.

`--means` combines the three seed files into docs/data/layer_choice_means.json.

Writes docs/data/layer_choice{,_s1,_s2}.json and, from --means,
docs/data/layer_choice_means.json (each with a .js twin).

Usage:
    python scripts/layer_choice.py                 # train 3 epochs, measure everything
    python scripts/layer_choice.py --seed 1 --tag _s1
    python scripts/layer_choice.py --means         # the three-seed means
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from conv_dominant import ConvHeavy  # noqa: E402
from conv_task import provenance, train  # noqa: E402
from real_task import accuracy, dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CACHE = ROOT / "tmp" / "layer_choice_state.pt"
SIZES = (4, 8, 16, 32)
WEIGHTS = ("conv1.weight", "conv2.weight", "conv3.weight", "fc.weight")


def scored(state: Dict[str, torch.Tensor], x_test, y_test) -> float:
    model = ConvHeavy()
    model.load_state_dict(state)
    return accuracy(model, x_test, y_test)


def compress_every_size(state, x_test, y_test, baseline, fp32_bytes):
    """One compress/decompress per K: every tensor's decode, payload bits, and uniform score."""
    variants: Dict[int, Dict[str, torch.Tensor]] = {}
    payload: Dict[int, Dict[str, int]] = {}
    uniform: List[Dict[str, float]] = []
    for size in SIZES:
        compressor = ModelCompressor(mode="codebook", codebook_size=size)
        result = compressor.compress(state)
        artifact = result["artifact"]
        variants[size] = compressor.decompress(artifact)
        payload[size] = {name: int(result["report"]["layers"][name]["payload_bits"])
                         for name in WEIGHTS}
        score = scored(variants[size], x_test, y_test)
        zip_bytes = int(ModelCompressor.artifact_bytes(artifact, "zip"))
        deflate_bytes = int(ModelCompressor.artifact_bytes(artifact, "deflate"))
        uniform.append({
            "codebook_size": size,
            "payload_bytes": round(sum(payload[size].values()) / 8, 1),
            "zip_bytes": zip_bytes,
            "deflate_bytes": deflate_bytes,
            "ratio": round(fp32_bytes / zip_bytes, 2),
            "deflate_ratio": round(fp32_bytes / deflate_bytes, 2),
            "accuracy": round(score * 100, 2),
            "delta_points": round((score - baseline) * 100, 2),
        })
        print(f"  uniform K = {size:<3} payload {uniform[-1]['payload_bytes']:>8.1f} B  "
              f"{uniform[-1]['accuracy']:6.2f}%  {uniform[-1]['delta_points']:+6.2f}")
    return variants, payload, uniform


def single_tensor(state, variants, payload, x_test, y_test, baseline):
    """One tensor at a time: the other three stay in FP32."""
    rows = []
    for size in SIZES:
        for name in WEIGHTS:
            mix = dict(state)
            mix[name] = variants[size][name]
            score = scored(mix, x_test, y_test)
            rows.append({
                "layer": name,
                "codebook_size": size,
                "payload_bytes": round(payload[size][name] / 8, 1),
                "accuracy": round(score * 100, 2),
                "delta_points": round((score - baseline) * 100, 2),
            })
            print(f"  only {name:<13} at K = {size:<3} "
                  f"{rows[-1]['payload_bytes']:>8.1f} B  {rows[-1]['accuracy']:6.2f}%  "
                  f"{rows[-1]['delta_points']:+6.2f}")
    return rows


def greedy(state, variants, payload, x_test, y_test, baseline):
    """Downgrade the cheapest tensor first, re-measuring the whole model at every step."""
    current = {name: 16 for name in WEIGHTS}

    def mixture() -> Dict[str, torch.Tensor]:
        mix = dict(state)
        for name in WEIGHTS:
            mix[name] = variants[current[name]][name]
        return mix

    def payload_bytes() -> float:
        return round(sum(payload[current[name]][name] for name in WEIGHTS) / 8, 1)

    path = [{
        "step": 0,
        "layer": None,
        "codebook_size": None,
        "payload_bytes": payload_bytes(),
        "accuracy": round(scored(mixture(), x_test, y_test) * 100, 2),
        "delta_points": 0.0,
        "note": "every tensor at K = 16",
    }]
    path[0]["delta_points"] = round(path[0]["accuracy"] - baseline * 100, 2)
    for step in range(len(WEIGHTS)):
        best = None
        for name in WEIGHTS:
            if current[name] == 4:
                continue
            mix = dict(state)
            for other in WEIGHTS:
                mix[other] = variants[4 if other == name else current[other]][other]
            score = scored(mix, x_test, y_test)
            saved = payload[current[name]][name] - payload[4][name]
            candidate = (baseline - score, -saved, name, score)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        loss, negative_saved, name, score = best
        current[name] = 4
        path.append({
            "step": step + 1,
            "layer": name,
            "codebook_size": 4,
            "payload_bytes": payload_bytes(),
            "accuracy": round(score * 100, 2),
            "delta_points": round((score - baseline) * 100, 2),
            "saved_bits": int(-negative_saved),
        })
        print(f"  step {step + 1}: {name:<13} -> K = 4   {path[-1]['payload_bytes']:>8.1f} B  "
              f"{path[-1]['accuracy']:6.2f}%  {path[-1]['delta_points']:+6.2f}")
    return path


def crossing(path, uniform) -> Tuple[Dict[str, float], Dict[str, float]]:
    """The first greedy step whose payload is at or below uniform K = 8's."""
    eight = next(row for row in uniform if row["codebook_size"] == 8)
    point = next((row for row in path if row["payload_bytes"] <= eight["payload_bytes"]), None)
    print(f"  uniform K = 8 payload {eight['payload_bytes']:.1f} B, accuracy {eight['accuracy']:.2f}%")
    if point:
        print(f"  mixed path at or below it: step {point['step']}, "
              f"{point['payload_bytes']:.1f} B, {point['accuracy']:.2f}%")
    return eight, point


def means() -> int:
    """Combine the three seeds: per-tensor means, and the mixed point against the uniform chord.

    The chord is the uniform curve between K = 4 and K = 8 interpolated at the mixed
    assignment's payload. Beating it means per-layer choice moves the curve, not just the
    operating point on it; matching it would mean the mixture is nothing the uniform sweep
    could not already have.
    """
    files = ("layer_choice.json", "layer_choice_s1.json", "layer_choice_s2.json")
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in files]
    layers = list(seeds[0]["layers"])

    def values(rows: str, key: str, **match) -> list:
        picked = []
        for payload in seeds:
            row = next(r for r in payload[rows]
                       if all(r[field] == want for field, want in match.items()))
            picked.append(row[key])
        return picked

    def average(numbers: list) -> float:
        return round(sum(numbers) / len(numbers), 2)

    single = []
    for name in layers:
        for size in SIZES:
            deltas = values("single_layer", "delta_points", layer=name, codebook_size=size)
            byte_counts = values("single_layer", "payload_bytes", layer=name, codebook_size=size)
            single.append({
                "layer": name,
                "codebook_size": size,
                "payload_bytes": round(sum(byte_counts) / len(byte_counts), 1),
                "delta_points": average(deltas),
                "delta_span": round(max(deltas) - min(deltas), 2),
                "delta_by_seed": deltas,
            })

    uniform = []
    for size in SIZES:
        deltas = values("uniform", "delta_points", codebook_size=size)
        uniform.append({
            "codebook_size": size,
            "payload_bytes": round(sum(values("uniform", "payload_bytes", codebook_size=size)) / 3, 1),
            "zip_bytes": int(round(sum(values("uniform", "zip_bytes", codebook_size=size)) / 3)),
            "deflate_bytes": int(round(sum(values("uniform", "deflate_bytes", codebook_size=size)) / 3)),
            "delta_points": average(deltas),
            "delta_span": round(max(deltas) - min(deltas), 2),
            "delta_by_seed": deltas,
        })

    kernels = [next(r for r in payload["path"] if r["step"] == 3) for payload in seeds]
    chord, gains, mixed = [], [], []
    for payload, row in zip(seeds, kernels):
        four = next(r for r in payload["uniform"] if r["codebook_size"] == 4)
        eight = next(r for r in payload["uniform"] if r["codebook_size"] == 8)
        fraction = ((row["payload_bytes"] - four["payload_bytes"])
                    / (eight["payload_bytes"] - four["payload_bytes"]))
        predicted = four["delta_points"] + fraction * (eight["delta_points"] - four["delta_points"])
        chord.append(round(predicted, 2))
        gains.append(round(row["delta_points"] - predicted, 2))
        mixed.append(row["delta_points"])

    crossing, downgraded = [], []
    for payload in seeds:
        row = next(r for r in payload["path"]
                   if r["payload_bytes"] <= payload["uniform_k8_payload_bytes"])
        crossing.append(row)
        downgraded.append([step["layer"] for step in payload["path"]
                           if step["layer"] and step["step"] <= row["step"]])

    payload_out = {
        "task": "conv-dominant per-layer codebook choice, means of three seeds",
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "layers": seeds[0]["layers"],
        "note": "means over the three seed files; each mixed figure is a real model scored on the "
                "held-out set, and payload bytes are the codec's own per-tensor counts, which are "
                "exact because a tensor's payload does not depend on its neighbours; chord is the "
                "uniform curve between K = 4 and K = 8 interpolated at the mixed assignment's payload",
        "single_layer": single,
        "uniform": uniform,
        "kernels_at_k4_classifier_at_k16": {
            "configuration": "conv1, conv2 and conv3 at K = 4, fc.weight at K = 16",
            "payload_bytes": round(sum(r["payload_bytes"] for r in kernels) / 3, 1),
            "accuracy": round(sum(r["accuracy"] for r in kernels) / 3, 2),
            "delta_points": average(mixed),
            "delta_span": round(max(mixed) - min(mixed), 2),
            "delta_by_seed": mixed,
            "chord_points": average(chord),
            "chord_points_by_seed": chord,
            "gain_vs_chord": average(gains),
            "gain_vs_chord_by_seed": gains,
        },
        "at_k8_payload": {
            "payload_bytes": round(sum(r["payload_bytes"] for r in crossing) / 3, 1),
            "delta_points": average([r["delta_points"] for r in crossing]),
            "delta_span": round(max(r["delta_points"] for r in crossing)
                                - min(r["delta_points"] for r in crossing), 2),
            "delta_by_seed": [r["delta_points"] for r in crossing],
            "payload_by_seed": [r["payload_bytes"] for r in crossing],
            "downgraded_by_seed": downgraded,
        },
    }
    (DATA / "layer_choice_means.json").write_text(json.dumps(payload_out, indent=2) + "\n")
    (DATA / "layer_choice_means.js").write_text(
        "window.BAT_LAYER_CHOICE_MEANS = " + json.dumps(payload_out) + ";\n")
    print(f"wrote {DATA / 'layer_choice_means.json'}")
    return 0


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
        started = time.perf_counter()
        train(model, data, args.epochs)
        print(f"trained in {time.perf_counter() - started:.0f}s")
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)

    weights = sum(value.numel() for value in state.values())
    fp32_bytes = weights * 4
    baseline = scored(state, x_test, y_test)
    print(f"seed {args.seed}: {weights:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    variants, payload, uniform = compress_every_size(state, x_test, y_test, baseline, fp32_bytes)
    single = single_tensor(state, variants, payload, x_test, y_test, baseline)
    path = greedy(state, variants, payload, x_test, y_test, baseline)
    eight, point = crossing(path, uniform)

    payload_out = {
        "task": "conv-dominant per-layer codebook choice, accuracy and payload at a fixed seed",
        "seed": args.seed,
        "epochs": args.epochs,
        "machine": provenance(),
        "baseline_accuracy": round(baseline * 100, 2),
        "parameters": int(weights),
        "fp32_bytes": int(fp32_bytes),
        "layers": {name: int(state[name].numel()) for name in WEIGHTS},
        "note": "payload bits are the codec's own count per tensor, so a mixture's payload is exact; "
                "each mixed row is a real model loaded from the mixture and scored on the held-out "
                "set; the container and Huffman-table bytes of a mixed archive are not priced because "
                "the shipped format stores one mode per archive",
        "uniform": uniform,
        "single_layer": single,
        "path": path,
        "uniform_k8_payload_bytes": eight["payload_bytes"],
        "uniform_k8_accuracy": eight["accuracy"],
        "crossing_step": point["step"] if point else None,
    }
    name = f"layer_choice{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload_out, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_LAYER_CHOICE = " + json.dumps(payload_out) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
