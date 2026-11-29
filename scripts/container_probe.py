"""The same archives in both containers.

A ``.thebat`` file can be written two ways. ``zip`` is ``torch.save``: portable and
inspectable, but every tensor object carries roughly 290 bytes of framing. ``packed``
writes one zlib-compressed JSON header followed by the raw tensor bytes, so the
framing is paid once.

Both containers hold the identical payload, so this is a pure container comparison:
whatever the packed stream saves is overhead, not coding. It prints the archive size
each way and checks that both decode to the same weights.

    python scripts/container_probe.py
    python scripts/container_probe.py --mandala ../mandala-gnn

Without ``--mandala`` it measures the two MLPs this repository builds; with it, the
MandalaNet checkpoints are added, which is where the framing dominates.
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

from weight_sharing import ModelCompressor, pack_artifact, unpack_artifact  # noqa: E402

SETTINGS = (
    ("ternary", {"threshold": 0.2}),
    ("codebook", {"codebook_size": 16}),
    ("sparse", {"sparsity": 0.95}),
)


def mlp_models():
    from make_report import build_models

    return [(entry["id"], entry["model"]) for entry in build_models()]


def gnn_models(mandala: Path):
    if not (mandala / "runs").is_dir():
        return []
    models = []
    for run in ("main-chart", "synth-gnn"):
        payload = torch.load(mandala / "runs" / run / "model.pt",
                             map_location="cpu", weights_only=False)
        state = {k: v.float() for k, v in payload["state_dict"].items()}
        models.append((f"mandalanet-{run}", state))
    return models


def state_of(model):
    if isinstance(model, dict):
        return {k: v for k, v in model.items()}
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def measure(model_id, model, mandala_weighted: bool):
    state = state_of(model)
    params = sum(t.numel() for t in state.values())
    fp32 = 4 * params
    rows = []
    for mode, kwargs in SETTINGS if not mandala_weighted else SETTINGS[:1]:
        compressor = ModelCompressor(mode=mode, **kwargs)
        artifact = compressor.compress(state)["artifact"]
        zip_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
        packed_bytes = ModelCompressor.artifact_bytes(artifact, "packed")

        reference = compressor.decompress(artifact)
        repacked = compressor.decompress(unpack_artifact(pack_artifact(artifact)))
        identical = all(torch.equal(reference[name], repacked[name]) for name in reference)

        rows.append({
            "setting": mode if mode != "ternary" else f"ternary tau={kwargs['threshold']:g}",
            "zip_bytes": zip_bytes,
            "packed_bytes": packed_bytes,
            "saving_pct": round(100 * (zip_bytes - packed_bytes) / zip_bytes, 1),
            "ratio_zip": round(fp32 / zip_bytes, 2),
            "ratio_packed": round(fp32 / packed_bytes, 2),
            "identical_decode": bool(identical),
        })
    return {
        "id": model_id,
        "tensors": len(state),
        "params": params,
        "fp32_bytes": fp32,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mandala", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "container.json")
    args = parser.parse_args()

    models = [(model_id, model, False) for model_id, model in mlp_models()]
    if args.mandala:
        models += [(model_id, model, True) for model_id, model in gnn_models(args.mandala)]

    entries = [measure(model_id, model, weighted) for model_id, model, weighted in models]
    for entry in entries:
        for row in entry["rows"]:
            print(f"{entry['id']:<22} {row['setting']:<16} "
                  f"zip {row['zip_bytes']:>8,} B  packed {row['packed_bytes']:>8,} B  "
                  f"-{row['saving_pct']:>4.1f}%  {row['ratio_zip']:>5.2f}x -> "
                  f"{row['ratio_packed']:>5.2f}x")

    data = {
        "note": "same artifact, two serialisations; payload is identical by construction",
        "containers": {
            "zip": "torch.save: per-tensor framing (~290 bytes per tensor object)",
            "packed": "zlib-compressed JSON header plus contiguous raw tensor bytes",
        },
        "models": entries,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    args.out.with_suffix(".js").write_text(
        "window.BAT_CONTAINER = " + json.dumps(data) + ";\n"
    )
    print(f"wrote {args.out.relative_to(ROOT)} and {args.out.with_suffix('.js').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
