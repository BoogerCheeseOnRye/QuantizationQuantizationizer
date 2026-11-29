"""Does training after decompression buy back what quantisation costs?

The paper calls recovery the binding constraint: at the sparsity that buys 50x, the
archive has lost most of its signal. This measures the cheapest version of the fix on a
task with a real loss, not just weight error.

The task is the distillation pair this repository already uses to get trained-looking
weights: a random 16-64-16 teacher with tanh, 256 synthetic inputs, and a 16-256-256-16
student trained to imitate it. Recovery is scored on 256 held-out inputs the student
never trained on, so a variant that memorises the training set does not look good.

Three settings per threshold:
    none    the archive, decompressed
    scales  200 Adam steps on the per-channel scales, codes frozen (size unchanged)
    ste     200 Adam steps through the quantiser, then re-encoded (size re-measured)

    python scripts/recovery.py
    python scripts/recovery.py --thresholds 0.2,0.3,0.5 --out docs/data/recovery.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from recovery import scale_recovery, ste_recovery  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

SEED = 1
EVAL_SEED = 999
HOLDOUT = 256
SCALE_STEPS = 200
STE_STEPS = 300
# 1e-5 is the only rate that survived a sweep; anything faster diverges (§5.17).
STE_LR = 1e-5
STE_SWEEP = (1e-5, 3e-5, 1e-4)


def build_student() -> nn.Module:
    return nn.Sequential(
        nn.Linear(16, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 16),
    )


def task():
    """Teacher, its training inputs, and a held-out pair."""
    torch.manual_seed(SEED)
    teacher = nn.Sequential(nn.Linear(16, 64), nn.Tanh(), nn.Linear(64, 16))
    train_x = torch.randn(256, 16)
    with torch.no_grad():
        train_y = teacher(train_x)
    generator = torch.Generator().manual_seed(EVAL_SEED)
    val_x = torch.randn(HOLDOUT, 16, generator=generator)
    with torch.no_grad():
        val_y = teacher(val_x)
    return train_x, train_y, val_x, val_y


def forward_with(state, x):
    """The student's forward pass written against the state dict.

    ``load_state_dict`` copies values and would cut the autograd graph, so the loss has
    to be built from the tensors themselves for recovery to have gradients at all.
    """
    hidden = F.relu(F.linear(x, state["0.weight"], state["0.bias"]))
    hidden = F.relu(F.linear(hidden, state["2.weight"], state["2.bias"]))
    return F.linear(hidden, state["4.weight"], state["4.bias"])


def make_loss(train_x, train_y):
    def loss_fn(state):
        return F.mse_loss(forward_with(state, train_x), train_y)

    return loss_fn


@torch.no_grad()
def evaluate(state, val_x, val_y) -> float:
    return float(F.mse_loss(forward_with(state, val_x), val_y))


def weight_cosine(original, candidate) -> float:
    left = torch.cat([original[k].reshape(-1).float() for k in original])
    right = torch.cat([candidate[k].reshape(-1).float() for k in original])
    return float(F.cosine_similarity(left, right, dim=0))


def state_dict_of(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def run(threshold, student, loss_fn, val_x, val_y):
    original = state_dict_of(student)
    baseline = evaluate(original, val_x, val_y)

    compressor = ModelCompressor(threshold=threshold)
    artifact = compressor.compress(original)["artifact"]
    decompressed = compressor.decompress(artifact)
    compressed_mse = evaluate(decompressed, val_x, val_y)

    scaled, learned_scales = scale_recovery(
        decompressed, loss_fn, steps=SCALE_STEPS, threshold=threshold, return_scales=True
    )
    scaled_mse = evaluate(scaled, val_x, val_y)
    deployed = ModelCompressor.replace_scales(artifact, learned_scales)
    deployed_mse = evaluate(compressor.decompress(deployed), val_x, val_y)
    deployed_bytes = ModelCompressor.artifact_bytes(deployed, compressor.container)

    ste_weights = ste_recovery(decompressed, loss_fn, steps=STE_STEPS, lr=STE_LR,
                               threshold=threshold)
    ste_mse = evaluate(ste_weights, val_x, val_y)
    ste_artifact = compressor.compress(ste_weights)["artifact"]
    ste_bytes = ModelCompressor.artifact_bytes(ste_artifact, compressor.container)
    ste_deployed_mse = evaluate(compressor.decompress(ste_artifact), val_x, val_y)
    sweep = []
    for lr in STE_SWEEP:
        candidate = ste_recovery(decompressed, loss_fn, steps=STE_STEPS, lr=lr,
                                 threshold=threshold)
        sweep.append({"lr": lr, "mse": round(evaluate(candidate, val_x, val_y), 6)})

    def recovered(fraction_of):
        damage = compressed_mse - baseline
        if damage <= 0:
            return None
        return round((compressed_mse - fraction_of) / damage, 3)

    row = {
        "threshold": threshold,
        "baseline_mse": round(baseline, 6),
        "none": {
            "mse": round(compressed_mse, 6),
            "damage_pct": round(100 * (compressed_mse - baseline) / baseline, 1),
            "weight_cosine": round(weight_cosine(original, decompressed), 4),
            "archive_bytes": ModelCompressor.artifact_bytes(artifact, compressor.container),
        },
        "scales": {
            "mse": round(scaled_mse, 6),
            "deployed_mse": round(deployed_mse, 6),
            "archive_reproduces_recovery": abs(deployed_mse - scaled_mse) < 1e-9,
            "damage_pct": round(100 * (scaled_mse - baseline) / baseline, 1),
            "weight_cosine": round(weight_cosine(original, scaled), 4),
            "archive_bytes": deployed_bytes,
            "damage_recovered": recovered(scaled_mse),
        },
        "ste": {
            "mse": round(ste_mse, 6),
            "deployed_mse": round(ste_deployed_mse, 6),
            "damage_pct": round(100 * (ste_mse - baseline) / baseline, 1),
            "weight_cosine": round(weight_cosine(original, ste_weights), 4),
            "archive_bytes": ste_bytes,
            "damage_recovered": recovered(ste_mse),
        },
        "ste_lr_sweep": sweep,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--thresholds", default="0.2,0.3,0.5")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "data" / "recovery.json")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    from make_report import train_mlp

    student, train_loss = train_mlp()
    train_x, train_y, val_x, val_y = task()
    loss_fn = make_loss(train_x, train_y)

    rows = []
    for threshold in [float(t) for t in args.thresholds.split(",")]:
        row = run(threshold, student, loss_fn, val_x, val_y)
        rows.append(row)
        print(f"tau={threshold:<4} baseline {row['baseline_mse']:.5f}  "
              f"none {row['none']['mse']:.5f} ({row['none']['damage_pct']:+.0f}%)  "
              f"scales {row['scales']['mse']:.5f} ({row['scales']['damage_pct']:+.0f}%)  "
              f"ste {row['ste']['mse']:.5f} ({row['ste']['damage_pct']:+.0f}%, "
              f"{row['ste']['archive_bytes']:,} B)")

    data = {
        "task": "distil a random 16-64-16 teacher into a 16-256-256-16 student",
        "train_inputs": 256,
        "holdout_inputs": HOLDOUT,
        "student_train_mse": train_loss,
        "steps": {"scales": SCALE_STEPS, "ste": STE_STEPS},
        "ste_lr": STE_LR,
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    args.out.with_suffix(".js").write_text("window.BAT_RECOVERY = " + json.dumps(data) + ";\n")
    print(f"wrote {args.out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
