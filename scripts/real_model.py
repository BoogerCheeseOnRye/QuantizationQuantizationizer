"""Real trained weights under the codec.

Everything else in this repository compresses models that were initialised by
hand or distilled from a fixed target, so their weight statistics are not those
of a network that trained against a task. This script points the codec at a real
one: the MandalaNet reconstruction GNN (405k parameters, 225 tensors) from
github.com/BoogerCheeseOnRye/mandala-gnn, and measures three things per setting:

    size      archive bytes against the float32 state dict,
    weights   RMSE and cosine over every stored tensor,
    function  how far the model's node predictions move, relative to the
              variance of the uncompressed predictions.

The function number is a drift, not an accuracy: the input graphs use the
model's own mesh and synthetic features on a fixed seed, not the drawing set it
was trained on. The checkpoint's own recorded metrics are reported next to it
for context, but this script does not reproduce them.

    python scripts/real_model.py --mandala ../mandala-gnn
    python scripts/real_model.py --mandala ../mandala-gnn --runs main-chart

The mandala-gnn checkout is read, never written. Its commit and each
checkpoint's SHA-256 go into the output so the numbers can be traced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor  # noqa: E402

DEFAULT_RUNS = ("main-chart", "synth-gnn")
DEFAULT_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.5)
DEFAULT_SPARSITY = (0.90, 0.95)
SEEDS = (0, 1, 2)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_commit(repo: Path) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def import_mandala(repo: Path):
    if not (repo / "mandalanet").is_dir():
        raise SystemExit(f"no mandalanet/ under {repo}; pass --mandala PATH")
    sys.path.insert(0, str(repo))
    from mandalanet.graph import Graph
    from mandalanet.lattices import build_mesh
    from mandalanet.model import MandalaNet

    return MandalaNet, Graph, build_mesh


def build_graphs(build_mesh, Graph, mesh_kind: str):
    """The model's mesh, with smooth features in [0, 1] and nothing masked."""
    mesh = build_mesh(mesh_kind)
    pos = mesh.pos.float()
    radius = pos.mean(1, keepdim=True)
    basis = torch.linspace(0.0, math.pi, 16)
    graphs = []
    for seed in SEEDS:
        x16 = 0.5 + 0.5 * torch.sin(radius * basis * (seed + 1))
        unmasked = torch.zeros_like(radius)
        feats = torch.cat([x16, unmasked], dim=-1)
        graphs.append(Graph(feats, pos, mesh.edge_index, mesh.edge_type))
    return graphs


def build_model(MandalaNet, config, state):
    model = MandalaNet(
        in_dim=int(state["inp.0.weight"].shape[1]),
        dim=int(config.get("dim", 64)),
        depth=int(config.get("depth", 3)),
        blocks=int(config.get("blocks", 2)),
        heads=int(config.get("heads", 4)),
        harmonics=int(config.get("harmonics", 4)),
        rbf_bins=int(config.get("rbf_bins", 8)),
        dropout=float(config.get("dropout", 0.0)),
        cell=float(config.get("cell", 0.125)),
        use_edge_gate=bool(config.get("edge_gate", True)),
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def predict(model, graphs):
    return [model(graph)["node_pred"].clone() for graph in graphs]


def drift(reference, candidate) -> float:
    """Mean squared output change, normalised by the reference's variance."""
    num = sum(float((a - b).pow(2).mean()) for a, b in zip(reference, candidate))
    den = sum(float(a.var()) for a in reference)
    return num / max(den, 1e-12)


def weight_stats(state, rebuilt):
    original = torch.cat([state[name].reshape(-1).float() for name in state])
    decoded = torch.cat([rebuilt[name].reshape(-1).float() for name in state])
    return {
        "rmse": float((original - decoded).pow(2).mean().sqrt()),
        "cosine": float(F.cosine_similarity(original, decoded, dim=0)),
        "max_abs": float((original - decoded).abs().max()),
    }


def noise_control(state, rmse, reference, graphs, MandalaNet, config) -> float:
    """Drift when the same weight error is random instead of quantisation."""
    generator = torch.Generator().manual_seed(1234)
    noisy = {
        name: tensor + torch.randn(tensor.shape, generator=generator) * rmse
        for name, tensor in state.items()
    }
    model = build_model(MandalaNet, config, noisy)
    return drift(reference, predict(model, graphs))


def measure(compressor, state, reference, graphs, MandalaNet, config):
    result = compressor.compress(state)
    artifact = result["artifact"]
    report = result["report"]
    rebuilt = compressor.decompress(artifact)
    model = build_model(MandalaNet, config, rebuilt)
    stats = weight_stats(state, rebuilt)
    total = ModelCompressor.artifact_bytes(artifact)
    payload = sum(layer.get("payload_bits", 0) for layer in report["layers"].values()) / 8
    return {
        "archive_bytes": total,
        "payload_bytes": int(round(payload)),
        "overhead_bytes": int(round(total - payload)),
        "encoded_layers": report["encoded_layers"],
        "raw_layers": report["raw_layers"],
        "sparsity": report["sparsity"],
        "weight_rmse": stats["rmse"],
        "weight_cosine": stats["cosine"],
        "max_abs": stats["max_abs"],
        "output_drift": drift(reference, predict(model, graphs)),
        "noise_drift": noise_control(state, stats["rmse"], reference, graphs,
                                     MandalaNet, config),
    }


def compress_model(run_dir: Path, MandalaNet, Graph, build_mesh, thresholds, sparsity):
    payload = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=False)
    config = payload["config"]
    state = {name: tensor.float() for name, tensor in payload["state_dict"].items()}
    fp32_bytes = 4 * sum(tensor.numel() for tensor in state.values())

    model = build_model(MandalaNet, config, state)
    graphs = build_graphs(build_mesh, Graph, config.get("mesh", "hex"))
    reference = predict(model, graphs)

    rows = []
    for threshold in thresholds:
        compressor = ModelCompressor(threshold=threshold)
        row = measure(compressor, state, reference, graphs, MandalaNet, config)
        row["setting"] = f"tau={threshold:g}"
        row["threshold"] = threshold
        rows.append(row)

    sparse_rows = []
    for level in sparsity:
        compressor = ModelCompressor(mode="sparse", sparsity=level)
        row = measure(compressor, state, reference, graphs, MandalaNet, config)
        row["setting"] = f"sparse={level:g}"
        row["sparsity"] = level
        sparse_rows.append(row)

    entry = {
        "id": run_dir.name,
        "checkpoint": f"runs/{run_dir.name}/model.pt",
        "sha256": sha256(run_dir / "model.pt"),
        "config": {k: config[k] for k in ("mesh", "dim", "depth", "blocks", "heads")
                   if k in config},
        "params": int(sum(tensor.numel() for tensor in state.values())),
        "tensors": len(state),
        "fp32_bytes": fp32_bytes,
        "checkpoint_bytes": (run_dir / "model.pt").stat().st_size,
        "recorded": payload.get("metrics", {}),
        "rows": rows,
        "sparse_rows": sparse_rows,
    }
    for row in rows + sparse_rows:
        row["ratio_vs_fp32"] = round(fp32_bytes / row["archive_bytes"], 3)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mandala", type=Path, default=ROOT.parent / "mandala-gnn")
    parser.add_argument("--runs", default=",".join(DEFAULT_RUNS))
    parser.add_argument("--thresholds", default=",".join(str(t) for t in DEFAULT_THRESHOLDS))
    parser.add_argument("--sparsity", default=",".join(str(s) for s in DEFAULT_SPARSITY))
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "realmodel.json")
    args = parser.parse_args()

    MandalaNet, Graph, build_mesh = import_mandala(args.mandala)
    thresholds = tuple(float(t) for t in args.thresholds.split(","))
    sparsity = tuple(float(s) for s in args.sparsity.split(","))

    models = []
    for run in [r.strip() for r in args.runs.split(",") if r.strip()]:
        entry = compress_model(args.mandala / "runs" / run, MandalaNet, Graph,
                               build_mesh, thresholds, sparsity)
        models.append(entry)
        best = entry["rows"][-1]
        print(f"{entry['id']:<12} {entry['params']:,} params  "
              f"tau={best['threshold']:g}: {best['archive_bytes']:,} B  "
              f"{best['ratio_vs_fp32']}x  drift {best['output_drift']:.3f}")

    data = {
        "source": {
            "repo": "BoogerCheeseOnRye/mandala-gnn",
            "url": "https://github.com/BoogerCheeseOnRye/mandala-gnn",
            "commit": git_commit(args.mandala),
            "license": "no LICENSE file in the source repository",
            "note": "weights read from a local checkout; no files are copied",
        },
        "torch": torch.__version__,
        "drift_definition": "MSE(node_pred compressed, node_pred original) / var(node_pred original)",
        "seeds": list(SEEDS),
        "models": models,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    js = args.out.with_suffix(".js")
    js.write_text("window.BAT_REALMODEL = " + json.dumps(data) + ";\n")
    print(f"wrote {args.out.relative_to(ROOT)} and {js.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
