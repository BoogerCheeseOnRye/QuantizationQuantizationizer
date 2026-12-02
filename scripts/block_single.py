#!/usr/bin/env python3
"""The budgeted block layer on one tensor at a time: 384 and 96 weights a row.

The block option is global, so the whole-archive transformer measurement mixes the effect on
the 384-wide projection with the effect on every 96-wide matrix in the model, where the narrow
net already says the layer loses. This probe isolates one tensor: encode it alone, substitute
the reconstruction into the full state, and score the held-out bits per character against the
same tensor coded by the plain codebook. Payload bytes are that tensor's encoded bits, so the
book saving and the bpc cost are both visible without the rest of the model moving.

Writes docs/data/block_single{,_s1,_s2}.json (each with a .js twin), and from --means
docs/data/block_single_means.json.

Usage:
    python scripts/block_single.py --seed 0 --reuse
    python scripts/block_single.py --means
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
from transformer_rows import TARGETS as PROJECTIONS, data, scored  # noqa: E402
from transformer_task import CharTransformer  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
# The projections §5.62 targeted, plus the small 96-wide matrices the global option also codes.
TARGETS = PROJECTIONS + ("token.weight", "encoder.layers.1.self_attn.out_proj.weight")
CONFIGS = (("plain, K = 16", {}),
           ("blocks 16, budget 0.9", dict(codebook_blocks=16, block_share=0.9)),
           ("blocks 16, budget 0.8", dict(codebook_blocks=16, block_share=0.8)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="")
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--means", action="store_true")
    args = parser.parse_args()

    if args.means:
        return means()

    cache = ROOT / "tmp" / f"transformer_state{args.tag}.pt"
    if not cache.exists():
        print(f"no trained weights at {cache}", file=sys.stderr)
        return 1
    state = torch.load(cache, map_location="cpu", weights_only=True)
    vocabulary, _, val = data()
    block = CharTransformer(vocabulary).block

    rows = []
    for target in TARGETS:
        plain_bpc = None
        for label, options in CONFIGS:
            compressor = ModelCompressor(mode="codebook", codebook_size=16, **options)
            artifact = compressor.compress({target: state[target]})["artifact"]
            decoded = compressor.decompress(artifact)[target]
            mixed = {name: value for name, value in state.items()}
            mixed[target] = decoded
            bpc = scored(mixed, vocabulary, val, block)
            if plain_bpc is None:
                plain_bpc = bpc
            layer = artifact["layers"][target]
            rows.append({
                "target": target,
                "width": int(state[target].shape[1]),
                "label": label,
                "kind": layer["kind"],
                "payload_bytes": round(int(layer["payload_bits"]) / 8, 1),
                "bpc": round(bpc, 4),
                "delta_bpc": round(bpc - plain_bpc, 4),
                "block_rows": (layer["block_rows"].tolist() if "block_rows" in layer else None),
            })
            print(f"  {target.split('.')[-2]:<8} {rows[-1]['width']:>4}w {label:<22} "
                  f"{rows[-1]['payload_bytes']:>9,} B  {bpc:.4f}  {rows[-1]['delta_bpc']:+.4f}")

    payload = {
        "task": "the budgeted block layer on one projection at a time",
        "model": "transformer",
        "targets": list(TARGETS),
        "seed": args.seed,
        "configs": [label for label, _ in CONFIGS],
        "machine": provenance(),
        "archives": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    name = f"block_single{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / f"{name}.js").write_text("window.BAT_BLOCK_SINGLE = " + json.dumps(payload) + ";\n",
                                     encoding="utf-8")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


def means() -> int:
    seeds = [json.loads((DATA / f"block_single{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    archives = []
    for position, row in enumerate(seeds[0]["archives"]):
        picks = [payload["archives"][position] for payload in seeds]
        deltas = [pick["delta_bpc"] for pick in picks]
        archives.append({
            "target": row["target"],
            "width": row["width"],
            "label": row["label"],
            "kind": row["kind"],
            "payload_bytes": round(sum(pick["payload_bytes"] for pick in picks) / 3, 1),
            "bpc": round(sum(pick["bpc"] for pick in picks) / 3, 4),
            "delta_bpc": round(sum(deltas) / 3, 4),
            "delta_span": round(max(deltas) - min(deltas), 4),
            "block_rows": row["block_rows"],
        })
    payload = {
        "task": seeds[0]["task"] + ", means of three seeds",
        "model": seeds[0]["model"],
        "targets": seeds[0]["targets"],
        "configs": seeds[0]["configs"],
        "seeds": [payload["seed"] for payload in seeds],
        "machine": provenance(),
        "archives": archives,
    }
    path = DATA / "block_single_means.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "block_single_means.js").write_text(
        "window.BAT_BLOCK_SINGLE_MEANS = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
