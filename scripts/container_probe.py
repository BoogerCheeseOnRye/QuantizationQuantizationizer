"""Archive size in all three containers, with the round trip checked.

    python scripts/container_probe.py --mandala ../mandala-gnn

Writes docs/data/containers.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from weight_sharing import ModelCompressor  # noqa: E402
from make_report import build_models  # noqa: E402

CONTAINERS = ("zip", "packed", "deflate")
SETTINGS = [
    {"mode": "ternary", "threshold": 0.2},
    {"mode": "codebook", "codebook_size": 16},
    {"mode": "sparse", "sparsity": 0.95},
]


def measure(label: str, state, settings) -> list:
    fp32_bytes = 4 * sum(int(t.numel()) for t in state.values())
    rows = []
    for setting in settings:
        compressor = ModelCompressor(**setting)
        artifact = compressor.compress(state)["artifact"]
        reference = compressor.decompress(artifact)
        sizes = {}
        for container in CONTAINERS:
            tmp = ROOT / "artifacts" / "_container.tmp"
            written = compressor.save(artifact, tmp, container=container)
            loaded = ModelCompressor.load(tmp)
            rebuilt = compressor.decompress(loaded)
            assert all(torch.equal(rebuilt[k], reference[k]) for k in reference), (
                label, setting, container
            )
            if container != "zip":  # a zip records the file name, so its size is path-dependent
                assert written == ModelCompressor.artifact_bytes(artifact, container)
            # record the canonical size, so these match the numbers published elsewhere
            sizes[container] = ModelCompressor.artifact_bytes(artifact, container)
            tmp.unlink()
        rows.append(
            {
                "model": label,
                "setting": f"{setting['mode']} "
                + str(setting.get("threshold") or setting.get("codebook_size") or setting.get("sparsity")),
                "fp32_bytes": fp32_bytes,
                **sizes,
                "ratio_zip": round(fp32_bytes / sizes["zip"], 2),
                "ratio_deflate": round(fp32_bytes / sizes["deflate"], 2),
                "deflate_pct": round(100 * (sizes["deflate"] - sizes["packed"]) / sizes["packed"], 2),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mandala", type=Path, default=ROOT.parent / "mandala-gnn")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "containers.json")
    args = parser.parse_args()

    entry = build_models()[0]
    state = {k: v.detach().clone().float() for k, v in entry["model"].state_dict().items()}
    rows = measure("mlp-526k", state, SETTINGS)

    source = {}
    run_dirs = sorted(p for p in (args.mandala / "runs").iterdir() if (p / "model.pt").exists()) \
        if (args.mandala / "runs").is_dir() else []
    if run_dirs:
        run = run_dirs[0]
        payload = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        gnn_state = {k: t.detach().float() for k, t in payload["state_dict"].items()}
        rows += measure(f"gnn-{run.name}", gnn_state, [SETTINGS[0]])
        source = {
            "repo": "BoogerCheeseOnRye/mandala-gnn",
            "commit": subprocess.run(
                ["git", "-C", str(args.mandala), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip(),
        }

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"source": source, "torch": torch.__version__, "rows": rows}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_CONTAINERS = " + json.dumps(payload) + ";\n")

    print(f"{'model':14s} {'setting':14s} {'zip':>9s} {'packed':>9s} {'deflate':>9s}  {'vs packed':>9s}")
    for row in rows:
        print(
            f"{row['model']:14s} {row['setting']:14s} {row['zip']:>9,} {row['packed']:>9,} "
            f"{row['deflate']:>9,}  {row['deflate_pct']:>+8.2f}%"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
