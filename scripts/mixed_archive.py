#!/usr/bin/env python3
"""The per-tensor field, written: what a real mixed archive costs.

§5.51 measured mixtures by stitching decoded tensors together and priced them in payload
bytes, leaving one number unpriced: what the archive costs in container and Huffman-table
bytes when its four tensors use three different codebooks. This writes that archive —
conv1, conv2 and conv3 at K = 4, fc at K = 16 — in all three containers, reads it back
from the file it wrote, and scores the model that comes out.

It also checks the claim that made the field cheap: a mixture needs no new format version,
because every layer already stores the codebook it was encoded against, so a version-2
reader decodes the result. The header gains one map of four small integers, and the decoded
tensors are asserted to equal the stitched ones §5.51 scored, so the two probes cannot
drift apart.

Writes docs/data/mixed_archive{,_s1,_s2}.json and, from --means,
docs/data/mixed_archive_means.json (each with a .js twin).

Usage:
    python scripts/mixed_archive.py                 # train 3 epochs, measure everything
    python scripts/mixed_archive.py --seed 1 --tag _s1
    python scripts/mixed_archive.py --reuse         # reuse weights trained by layer_choice.py
    python scripts/mixed_archive.py --means         # the three-seed means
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
from conv_task import cosine, provenance, train  # noqa: E402
from layer_choice import CACHE, WEIGHTS, scored  # noqa: E402
from real_task import dataset  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CONFIG = {"conv1.weight": 4, "conv2.weight": 4, "conv3.weight": 4, "fc.weight": 16}
CONTAINERS = ("zip", "packed", "deflate")


def archive(state, x_test, y_test, baseline, fp32_bytes, label, **kwargs):
    """Compress, write every container, read the zip back, and score what it decodes to."""
    compressor = ModelCompressor(mode="codebook", **kwargs)
    result = compressor.compress(state)
    artifact = result["artifact"]
    sizes = {container: int(ModelCompressor.artifact_bytes(artifact, container))
             for container in CONTAINERS}
    folder = ROOT / "tmp"
    folder.mkdir(parents=True, exist_ok=True)
    for container in CONTAINERS:
        ModelCompressor.save(artifact, folder / f"{label}-{container}.thebat", container=container)
    reloaded = ModelCompressor.load(str(folder / f"{label}-zip.thebat"))
    decoded = compressor.decompress(reloaded)
    score = scored({name: value.float() for name, value in decoded.items()}, x_test, y_test)
    stripped = {key: value for key, value in artifact.items() if key != "config"}
    stripped["config"] = {name: value for name, value in artifact["config"].items()
                          if name != "codebook_sizes"}
    header = {container: sizes[container]
              - int(ModelCompressor.artifact_bytes(stripped, container))
              for container in CONTAINERS}
    return {
        "bytes": sizes,
        "ratio_zip": round(fp32_bytes / sizes["zip"], 2),
        "ratio_deflate": round(fp32_bytes / sizes["deflate"], 2),
        "payload_bytes": round(sum(int(result["report"]["layers"][name]["payload_bits"])
                                   for name in WEIGHTS) / 8, 1),
        "accuracy": round(score * 100, 2),
        "delta_points": round((score - baseline) * 100, 2),
        "cosine": round(cosine(state, decoded), 5),
        "header_bytes": header,
        "decoded": decoded,
        "artifact": artifact,
    }


def means() -> int:
    """Average the three seed files and keep their spread."""
    names = ("mixed_archive.json", "mixed_archive_s1.json", "mixed_archive_s2.json")
    seeds = [json.loads((DATA / name).read_text(encoding="utf-8")) for name in names]

    def average(rows, *keys) -> float:
        values = []
        for row in rows:
            value = row
            for key in keys:
                value = value[key]
            values.append(value)
        return round(sum(values) / len(values), 2)

    def spread(rows, *keys) -> float:
        values = []
        for row in rows:
            value = row
            for key in keys:
                value = value[key]
            values.append(value)
        return round(max(values) - min(values), 2)

    payload = {
        "task": "the per-tensor codebook field, written: means of three seeds",
        "seeds": [row["seed"] for row in seeds],
        "configuration": seeds[0]["configuration"],
        "machine": provenance(),
        "note": "archive bytes are ModelCompressor.artifact_bytes, the same measurement every "
                "other table uses; the mixed archive is also written to disk and read back, and "
                "its decode is asserted equal to the stitched tensors §5.51 scored",
        "mixed": {
            "zip_bytes": round(average(seeds, "mixed", "bytes", "zip")),
            "packed_bytes": round(average(seeds, "mixed", "bytes", "packed")),
            "deflate_bytes": round(average(seeds, "mixed", "bytes", "deflate")),
            "ratio_zip": average(seeds, "mixed", "ratio_zip"),
            "ratio_deflate": average(seeds, "mixed", "ratio_deflate"),
            "payload_bytes": average(seeds, "mixed", "payload_bytes"),
            "accuracy": average(seeds, "mixed", "accuracy"),
            "delta_points": average(seeds, "mixed", "delta_points"),
            "delta_span": spread(seeds, "mixed", "delta_points"),
        },
        "uniform_k8": {
            "zip_bytes": round(average(seeds, "uniform_k8", "bytes", "zip")),
            "packed_bytes": round(average(seeds, "uniform_k8", "bytes", "packed")),
            "deflate_bytes": round(average(seeds, "uniform_k8", "bytes", "deflate")),
            "ratio_zip": average(seeds, "uniform_k8", "ratio_zip"),
            "ratio_deflate": average(seeds, "uniform_k8", "ratio_deflate"),
            "payload_bytes": average(seeds, "uniform_k8", "payload_bytes"),
            "accuracy": average(seeds, "uniform_k8", "accuracy"),
            "delta_points": average(seeds, "uniform_k8", "delta_points"),
            "delta_span": spread(seeds, "uniform_k8", "delta_points"),
        },
        "deflate_saved_bytes": round(average(seeds, "uniform_k8", "bytes", "deflate")
                                     - average(seeds, "mixed", "bytes", "deflate")),
        "zip_saved_bytes": round(average(seeds, "uniform_k8", "bytes", "zip")
                                 - average(seeds, "mixed", "bytes", "zip")),
        "header_bytes": {container: round(average(seeds, "mixed", "header_bytes", container))
                         for container in CONTAINERS},
        "estimate_zip_bytes": round(average(seeds, "estimate_zip_bytes")),
        "estimate_error_bytes": round(average(seeds, "estimate_error_bytes")),
        "format_version": seeds[0]["format_version"],
        "decodes_to_stitched_tensors": all(row["decodes_to_stitched_tensors"] for row in seeds),
    }
    (DATA / "mixed_archive_means.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "mixed_archive_means.js").write_text(
        "window.BAT_MIXED_ARCHIVE_MEANS = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / 'mixed_archive_means.json'}")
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
        train(model, data, args.epochs)
        state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(state, cache)

    weights = sum(value.numel() for value in state.values())
    fp32_bytes = weights * 4
    baseline = scored(state, x_test, y_test)
    print(f"seed {args.seed}: {weights:,} weights, FP32 test accuracy {baseline * 100:.2f}%")

    label = f"mixed{args.tag}"
    mixed = archive(state, x_test, y_test, baseline, fp32_bytes, label,
                    codebook_size=16, layer_codebook_sizes=CONFIG)
    uniform = archive(state, x_test, y_test, baseline, fp32_bytes, f"uniform{args.tag}",
                      codebook_size=8)

    # The mixture has to be exactly the tensors §5.51 stitched together, or the two
    # probes are measuring different things.
    stitched = {}
    for size in sorted(set(CONFIG.values())):
        reference = ModelCompressor(mode="codebook", codebook_size=size)
        stitched[size] = reference.decompress(reference.compress(state)["artifact"])
    matches = all(torch.equal(mixed["decoded"][name], stitched[CONFIG.get(name, 16)][name])
                  for name in state)
    assert matches, "the mixed archive must decode to the tensors §5.51 scored"

    # §5.51's estimate: the uniform K = 8 archive with the payload difference subtracted.
    estimate = uniform["bytes"]["zip"] - (uniform["payload_bytes"] - mixed["payload_bytes"])
    print(f"  mixed   {mixed['bytes']['zip']:>7,} B zip  {mixed['bytes']['deflate']:>7,} B deflate  "
          f"{mixed['ratio_deflate']:>5.2f}x  {mixed['accuracy']:6.2f}%  {mixed['delta_points']:+6.2f}  "
          f"payload {mixed['payload_bytes']:.0f} B")
    print(f"  uniform {uniform['bytes']['zip']:>7,} B zip  {uniform['bytes']['deflate']:>7,} B deflate  "
          f"{uniform['ratio_deflate']:>5.2f}x  {uniform['accuracy']:6.2f}%  {uniform['delta_points']:+6.2f}  "
          f"payload {uniform['payload_bytes']:.0f} B")
    print(f"  estimate {estimate:,.0f} B zip, actual {mixed['bytes']['zip']:,} B "
          f"({mixed['bytes']['zip'] - estimate:+,.0f} B); header map costs "
          f"{mixed['header_bytes']['deflate']} B deflated")

    row = {
        "seed": args.seed,
        "baseline_accuracy": round(baseline * 100, 2),
        "configuration": dict(CONFIG),
        "mixed": {key: value for key, value in mixed.items() if key not in ("decoded", "artifact")},
        "uniform_k8": {key: value for key, value in uniform.items()
                       if key not in ("decoded", "artifact")},
        "estimate_zip_bytes": int(round(estimate)),
        "estimate_error_bytes": int(round(mixed["bytes"]["zip"] - estimate)),
        "decodes_to_stitched_tensors": matches,
        "format_version": int(mixed["artifact"]["version"]),
    }
    name = f"mixed_archive{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(row, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_MIXED_ARCHIVE = " + json.dumps(row) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
