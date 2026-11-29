"""Can steering correct compression drift? Measured against refitting scales.

    python scripts/steering_probe.py

Writes docs/data/steering.json. Drift is the relative output error of section 5.21,
measured on held-out inputs the offsets were not fitted on.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_report import build_models  # noqa: E402
from recovery import scale_recovery  # noqa: E402
from steering import (  # noqa: E402
    drift,
    fit_steering,
    mean_shift,
    steerable_modules,
    steered_drift,
    steered_outputs,
)
from weight_sharing import ModelCompressor  # noqa: E402

TRAIN, HOLDOUT = 512, 256
TRAIN_SEED, EVAL_SEED = 7, 999
STEPS, LR = 200, 5e-2
THRESHOLDS = (0.2, 0.3, 0.5)


def main() -> None:
    entry = build_models()[0]
    model = entry["model"]
    model.eval()
    state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    in_dim = next(m.in_features for m in model.modules() if isinstance(m, torch.nn.Linear))

    train_x = torch.randn(TRAIN, in_dim, generator=torch.Generator().manual_seed(TRAIN_SEED))
    hold_x = torch.randn(HOLDOUT, in_dim, generator=torch.Generator().manual_seed(EVAL_SEED))
    train_y = steered_outputs(model, state, train_x)
    hold_y = steered_outputs(model, state, hold_x)
    variance = float(torch.var(hold_y))
    modules = steerable_modules(model)

    def forward_with(candidate, x):
        """Grad-enabled forward over a state dict, for the scale-recovery baseline.

        ``load_state_dict`` copies values and would cut the graph, so this walks the
        model's own layers with the tensors themselves.
        """
        layers = [m for m in model.layers if isinstance(m, torch.nn.Linear)]
        hidden = x
        for index, linear in enumerate(layers):
            name = f"layers.{index * 2}.weight"
            bias = f"layers.{index * 2}.bias"
            hidden = F.linear(hidden, candidate[name], candidate[bias])
            if index + 1 < len(layers):
                hidden = F.relu(hidden)
        return model.norm(hidden)

    def loss_fn(candidate):
        return F.mse_loss(forward_with(candidate, train_x), train_y)

    rows = []
    for threshold in THRESHOLDS:
        compressor = ModelCompressor(threshold=threshold)
        artifact = compressor.compress(state)["artifact"]
        small = compressor.decompress(artifact)
        archive_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
        base = drift(model, small, hold_x, hold_y, variance)

        scaled, learned = scale_recovery(
            small, loss_fn, steps=200, threshold=threshold, return_scales=True
        )
        scale_drift = drift(model, scaled, hold_x, hold_y, variance)
        scale_bytes = ModelCompressor.artifact_bytes(
            ModelCompressor.replace_scales(artifact, learned), "zip"
        )

        shift = mean_shift(model, state, small, train_x, modules)
        shift_drift = steered_drift(model, small, hold_x, hold_y, variance, shift, modules)

        started = time.perf_counter()
        fitted = fit_steering(model, small, train_x, train_y, modules=modules,
                              steps=STEPS, lr=LR)
        fit_seconds = time.perf_counter() - started
        fit_drift = steered_drift(model, small, hold_x, hold_y, variance, fitted, modules)

        warm = fit_steering(model, small, train_x, train_y, modules=modules,
                            steps=STEPS, lr=LR, init=shift)
        warm_drift = steered_drift(model, small, hold_x, hold_y, variance, warm, modules)

        steer_bytes = 4 * sum(int(v.numel()) for v in fitted.values())
        rows.append(
            {
                "threshold": threshold,
                "archive_bytes": archive_bytes,
                "baseline": round(base, 4),
                "scale_recovery": round(scale_drift, 4),
                "scale_bytes": scale_bytes,
                "mean_shift": round(shift_drift, 4),
                "steered": round(fit_drift, 4),
                "warm_start": round(warm_drift, 4),
                "steering_bytes": steer_bytes,
                "steering_pct": round(100 * steer_bytes / archive_bytes, 2),
                "fit_seconds": round(fit_seconds, 2),
                "modules": len(modules),
            }
        )
        print(
            f"tau={threshold}: base {base:.4f}  scales {scale_drift:.4f}  "
            f"mean-shift {shift_drift:.4f}  steered {fit_drift:.4f}  "
            f"warm {warm_drift:.4f}  (+{steer_bytes:,} B, {fit_seconds:.2f}s)"
        )

    out = ROOT / "docs" / "data" / "steering.json"
    payload = {
        "model": entry.get("name", "mlp-526k"),
        "train_inputs": TRAIN,
        "holdout_inputs": HOLDOUT,
        "steps": STEPS,
        "lr": LR,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_STEERING = " + json.dumps(payload) + ";\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
