#!/usr/bin/env python3
"""The budgeted block layer on the transformer's 384- and 96-wide projections.

§5.65 measured one a-priori configuration — 16 blocks, budget 0.8 — winning on a 784-wide
tensor. The open question is whether that is one architecture's luck or a width effect. The
transformer from §5.31 supplies the two missing widths inside one model: the feed-forward up
projection is 384 rows of 96 weights and the down projection is 96 rows of 384. This probe
runs the same configuration, and 0.9 beside it, on both, with the held-out cost in bits per
character and the whole archive counted.

Writes docs/data/block_widths{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_widths_means.json.

Usage:
    python scripts/block_widths.py --seed 0 --reuse
    python scripts/block_widths.py --means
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
from row_archive import row_scales  # noqa: E402
from transformer_rows import TARGETS, data, scored  # noqa: E402
from transformer_task import CharTransformer  # noqa: E402
from weight_sharing import ModelCompressor, pack_deflated, unpack_deflated  # noqa: E402

DATA = ROOT / "docs" / "data"
CACHE = ROOT / "tmp" / "transformer_state"
# One configuration chosen before the measurement, not after: 16 blocks at 0.8, the setting
# that won on the 784-wide tensor in §5.65, plus its neighbouring budget.
CONFIGS = (("plain, K = 16", {}),
           ("blocks 16, budget 0.9", dict(codebook_blocks=16, block_share=0.9)),
           ("blocks 16, budget 0.8", dict(codebook_blocks=16, block_share=0.8)),
           ("blocks 32, budget 0.8", dict(codebook_blocks=32, block_share=0.8)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--means", action="store_true")
    args = parser.parse_args()

    if args.means:
        return means()

    cache = Path(str(CACHE) + f"{args.tag}.pt")
    if not cache.exists():
        print(f"no trained weights at {cache}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    vocabulary, _, val = data()
    block = CharTransformer(vocabulary).block
    baseline = scored(state, vocabulary, val, block)
    print(f"seed {args.seed}: {baseline:.4f} bpc at FP32")

    archives = []
    for label, options in CONFIGS:
        compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
        artifact = compressor.compress(state)["artifact"]
        decoded = compressor.decompress(artifact)
        again = compressor.decompress(unpack_deflated(pack_deflated(artifact)))
        same = all(torch.equal(decoded[name], again[name]) for name in decoded)
        bpc = scored(decoded, vocabulary, val, block)
        layer = artifact["layers"][TARGETS[1]]
        archives.append({
            "label": label,
            "kinds": {name: entry["kind"] for name, entry in artifact["layers"].items()},
            "block_rows": (layer["block_rows"].tolist() if "block_rows" in layer else None),
            "zip_bytes": int(ModelCompressor.artifact_bytes(artifact, "zip")),
            "deflate_bytes": int(ModelCompressor.artifact_bytes(artifact, "deflate")),
            "bpc": round(bpc, 4),
            "delta_bpc": round(bpc - baseline, 4),
            "container_round_trip": bool(same),
        })
        print(f"  {label:<24} {archives[-1]['deflate_bytes']:>7,} B  {bpc:.4f} bpc  "
              f"{bpc - baseline:+.4f}  {archives[-1]['block_rows']}")

    payload = {
        "task": "the budgeted block layer at 384 and 96 weights a row",
        "targets": list(TARGETS),
        "rows": row_scales(state),
        "seed": args.seed,
        "configs": [label for label, _ in CONFIGS],
        "machine": provenance(),
        "baseline_bpc": round(baseline, 4),
        "archives": archives,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"block_widths{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_WIDTHS = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means() -> int:
    seeds = [json.loads((DATA / f"block_widths{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["bpc"] - payload["baseline_bpc"]
                  for pick, payload in zip(picks, seeds)]
        archives.append({
            "label": row["label"],
            "kinds": row["kinds"],
            "block_rows": row["block_rows"],
            "zip_bytes": int(round(sum(pick["zip_bytes"] for pick in picks) / 3)),
            "deflate_bytes": int(round(sum(pick["deflate_bytes"] for pick in picks) / 3)),
            "bpc": round(sum(pick["bpc"] for pick in picks) / 3, 4),
            "delta_bpc": round(sum(deltas) / 3, 4),
            "delta_span": round(max(deltas) - min(deltas), 4),
            "container_round_trip": all(pick["container_round_trip"] for pick in picks),
        })
    payload = {
        "task": seeds[0]["task"] + ", means of three seeds",
        "targets": seeds[0]["targets"],
        "rows": seeds[0]["rows"],
        "configs": seeds[0]["configs"],
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "baselines_bpc": [payload["baseline_bpc"] for payload in seeds],
        "archives": archives,
    }
    path = DATA / "block_widths_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "block_widths_means.js").write_text(
        "window.BAT_BLOCK_WIDTHS_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
