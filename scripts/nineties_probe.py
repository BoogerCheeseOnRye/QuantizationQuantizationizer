#!/usr/bin/env python3
"""Two formats that were normal in 1996, measured against this paper's formats.

The prompt for this probe was a piece of game history. Creatures (Millennium, late 1996) put
a Norn's whole brain in about 5,000 synapses out of a million possible connections, stored as
(sender, receiver, strength) triples, because a million-connection matrix did not fit in the
memory a Pentium had. That is a sparse index, chosen for exactly the reason §5.31's mask is
chosen: the index costs less than the zeros.

So the first half of this probe is that layout — coordinate triples — against the blocked mask
this paper uses on the same tensors, at the same 5% density.

The second half is the other 1996 trick: load time. Quake's maps loaded fast because the file
was small and the loader touched only what it needed; a DLL loads fast because the loader maps
pages and fixes up symbols instead of parsing a format. Our 3-bit file (§5.38) is a loading
trick in the same spirit — 2.67x smaller at rest, paid for with an unpack — so the honest
question is what the archive size is worth end to end: from process start to first prediction,
with no warm interpreter.

Writes docs/data/nineties.json (and a .js twin).

Usage:
    python scripts/nineties_probe.py --epochs 5
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import accuracy, dataset, train  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

OUT = ROOT / "docs" / "data"

CREATURE_SYNAPSES = 5000            # Creatures' first-generation Norn brain, per Grand
CREATURE_BYTES_PER_SYNAPSE = 6      # two 16-bit endpoints plus a 16-bit strength: the 1996 triple


def coo_bytes(state: Dict[str, torch.Tensor], density: float) -> Dict[str, float]:
    """Size the 1996 layout: (flat index, fp16 strength) for the largest |w|, 6 bytes each."""
    total_index = 0
    total_values = 0
    kept = 0
    for name, tensor in state.items():
        if tensor.dim() < 2 or tensor.numel() < 64:
            continue
        flat = tensor.reshape(-1)
        keep = max(1, int(round(flat.numel() * density)))
        idx = flat.abs().topk(keep).indices
        total_index += int(idx.numel() * 4)          # uint32 flat index
        total_values += int(idx.numel() * 2)         # fp16 strength
        kept += int(idx.numel())
    return {"connections": kept, "bytes": total_index + total_values,
            "bytes_per_connection": round((total_index + total_values) / kept, 3)}


def creatures_scale(state: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """What a Norn's brain costs in this model's tensors: one triple per synapse."""
    weights = sum(t.numel() for t in state.values() if t.dim() >= 2)
    return {"synapses": CREATURE_SYNAPSES,
            "bytes": CREATURE_SYNAPSES * CREATURE_BYTES_PER_SYNAPSE,
            "share_of_this_model": round(CREATURE_SYNAPSES / weights, 5)}


CHILD = r"""
import json, sys, time
t_start = time.perf_counter()
import torch
sys.path.insert(0, {root!r})
sys.path.insert(0, {root!r} + "/scripts")
from real_task import DigitMLP
t_import = time.perf_counter()
mode = {mode!r}
x = torch.load({x_path!r})
if mode == "fp32":
    model = DigitMLP()
    model.load_state_dict(torch.load({ckpt_path!r}))
else:
    from weight_sharing import ModelCompressor
    from pathlib import Path
    comp = ModelCompressor(mode="sparse", sparsity=0.95)
    artifact = ModelCompressor.load(Path({ckpt_path!r}))
    model = DigitMLP()
    model.load_state_dict({{k: v.float() for k, v in comp.decompress(artifact).items()}})
t_load = time.perf_counter()
model.eval()
with torch.no_grad():
    model(x)
t_first = time.perf_counter()
print(json.dumps({{
    "import_ms": round((t_import - t_start) * 1000, 1),
    "load_ms": round((t_load - t_import) * 1000, 1),
    "first_forward_ms": round((t_first - t_load) * 1000, 1),
    "total_ms": round((t_first - t_start) * 1000, 1),
}}))
"""


def timed_child(mode: str, ckpt: Path, x_path: Path, runs: int = 3) -> Dict[str, float]:
    best: Dict[str, float] = {}
    code = CHILD.format(root=str(ROOT), mode=mode, ckpt_path=str(ckpt), x_path=str(x_path))
    for _ in range(runs):
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             check=True, env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
        row = json.loads(out.stdout.strip().splitlines()[-1])
        if not best or row["total_ms"] < best["total_ms"]:
            best = row
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    torch.set_num_threads(1)
    data = dataset()
    started = time.perf_counter()
    model = train(data, args.epochs)
    print(f"trained in {time.perf_counter() - started:.0f}s "
          f"(accuracy {accuracy(model, data['x_test'], data['y_test']):.4f})")
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # --- the 1996 layout against this paper's -----------------------------
    coo = coo_bytes(state, density=0.05)
    comp = ModelCompressor(mode="sparse", sparsity=0.95)
    artifact = comp.compress(state)["artifact"]
    sparse_zip = int(ModelCompressor.artifact_bytes(artifact, "zip"))
    sparse_deflate = int(ModelCompressor.artifact_bytes(artifact, "deflate"))
    tern = ModelCompressor(mode="ternary", threshold=0.2).compress(state)["artifact"]
    ternary_zip = int(ModelCompressor.artifact_bytes(tern, "zip"))
    fp32 = sum(t.numel() * 4 for t in state.values())

    layouts = [
        {"format": "coordinate triples, 5% density", "bytes": coo["bytes"],
         "ratio": round(fp32 / coo["bytes"], 2), "bits_per_weight": round(
             8 * coo["bytes"] / sum(t.numel() for t in state.values()), 2)},
        {"format": "blocked mask, 95% sparse (this paper)", "bytes": sparse_zip,
         "ratio": round(fp32 / sparse_zip, 2), "bits_per_weight": round(
             8 * sparse_zip / sum(t.numel() for t in state.values()), 2)},
        {"format": "same, deflate on top", "bytes": sparse_deflate,
         "ratio": round(fp32 / sparse_deflate, 2), "bits_per_weight": round(
             8 * sparse_deflate / sum(t.numel() for t in state.values()), 2)},
        {"format": "one byte per weight (1996 int8)", "bytes": ternary_zip,
         "ratio": round(fp32 / ternary_zip, 2), "bits_per_weight": round(
             8 * ternary_zip / sum(t.numel() for t in state.values()), 2)},
    ]
    for row in layouts:
        print(f"  {row['format']:<40} {row['bytes']:>9,} B  {row['ratio']:6.2f}x  "
              f"{row['bits_per_weight']:.2f} bits/weight")

    # --- what the archive size is worth end to end -------------------------
    with tempfile.TemporaryDirectory() as tmp:
        tmpdir = Path(tmp)
        ckpt = tmpdir / "dense.pt"
        torch.save(model.state_dict(), ckpt)
        archive = tmpdir / "sparse.thebat"
        ModelCompressor.save(artifact, archive)
        x_path = tmpdir / "x.pt"
        torch.save(data["x_test"][:256], x_path)
        dense = timed_child("fp32", ckpt, x_path)
        packed = timed_child("sparse", archive, x_path)
    print(f"  first prediction, dense  {dense}")
    print(f"  first prediction, packed {packed}")

    payload = {
        "task": "MNIST digit MLP, 1.17M params; the 1996 layouts against this paper's",
        "parameters": int(sum(t.numel() for t in state.values())),
        "fp32_bytes": int(fp32),
        "dense_accuracy": round(accuracy(model, data["x_test"], data["y_test"]), 4),
        "creatures": creatures_scale(state),
        "layouts": layouts,
        "first_prediction": {"dense": dense, "packed": packed},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nineties.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (OUT / "nineties.js").write_text("window.BAT_NINETIES = "
                                     + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"wrote {OUT / 'nineties.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
