"""Does drift cost accuracy, and does steering restore it?

    python scripts/accuracy_probe.py

Trains a small MLP on a synthetic 10-class problem (no downloads, fixed seeds), compresses
it at three thresholds, and measures test accuracy for the plain archive and for each
correction. Steering is fitted three ways to separate the drift objective from the
accuracy objective: mean-squared error on logits (the drift metric), KL to the teacher's
softmax, and cross-entropy against the labels.

Writes docs/data/accuracy.json.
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

from recovery import scale_recovery  # noqa: E402
from steering import fit_steering, shape_drift, steerable_modules, steered_outputs  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DIM, CLASSES, HIDDEN = 32, 10, 128
TRAIN_N, TEST_N = 4096, 1024
SPLIT_SEED, INIT_SEED = 22, 33
RADIUS, NOISE = 6.0, 0.25
THRESHOLDS = (0.2, 0.3, 0.5)
FIT_STEPS, FIT_LR = 300, 5e-2
SCALE_STEPS, TRAIN_STEPS = 300, 900


def MSE(predicted, targets):
    return torch.mean((predicted - targets) ** 2)


def KL(predicted, targets):
    return F.kl_div(F.log_softmax(predicted, dim=1), F.softmax(targets, dim=1),
                    reduction="batchmean")


def CE(predicted, targets):
    return F.cross_entropy(predicted, targets)


class SmallNet(torch.nn.Module):
    def __init__(self, dim=DIM, hidden=HIDDEN, classes=CLASSES):
        super().__init__()
        self.layers = torch.nn.ModuleList([
            torch.nn.Linear(dim, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, hidden),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden, classes),
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def linear_layers(self):
        return [m for m in self.layers if isinstance(m, torch.nn.Linear)]


def make_data():
    """Ten Gaussian blobs around a ring: not linearly separable, but well separated."""
    angles = torch.arange(CLASSES) * (2 * torch.pi / CLASSES)
    centres = torch.zeros(CLASSES, DIM)
    centres[:, 0] = RADIUS * torch.cos(angles)
    centres[:, 1] = RADIUS * torch.sin(angles)

    def sample(n, seed):
        g = torch.Generator().manual_seed(seed)
        labels = torch.randint(0, CLASSES, (n,), generator=g)
        return centres[labels] + NOISE * torch.randn(n, DIM, generator=g), labels

    return (*sample(TRAIN_N, SPLIT_SEED), *sample(TEST_N, SPLIT_SEED + 1))


def train_net(train_x, train_y):
    torch.manual_seed(INIT_SEED)
    net = SmallNet()
    optimiser = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(TRAIN_STEPS):
        optimiser.zero_grad()
        loss = F.cross_entropy(net(train_x), train_y)
        loss.backward()
        optimiser.step()
    net.eval()
    return net


def accuracy(logits, labels):
    return float((logits.argmax(1) == labels).float().mean())


def forward_with(net, state, x):
    """Grad-enabled forward from a state dict, for the recovery loss."""
    hidden = x
    linears = net.linear_layers()
    for index, layer in enumerate(linears):
        hidden = F.linear(hidden, state[f"layers.{index * 2}.weight"],
                          state[f"layers.{index * 2}.bias"])
        if index + 1 < len(linears):
            hidden = F.relu(hidden)
    return hidden


def main() -> None:
    train_x, train_y, test_x, test_y = make_data()
    net = train_net(train_x, train_y)
    state = {k: v.detach().clone().float() for k, v in net.state_dict().items()}
    modules = steerable_modules(net)

    teacher_train = steered_outputs(net, state, train_x)
    teacher_test = steered_outputs(net, state, test_x)
    variance = float(torch.var(teacher_test))
    baseline_acc = accuracy(teacher_test, test_y)

    def scale_loss(candidate):
        return F.mse_loss(forward_with(net, candidate, train_x), teacher_train)

    def evaluate(candidate, steering=None):
        logits = steered_outputs(net, candidate, test_x, steering=steering, modules=modules)
        drift = float(torch.mean((logits - teacher_test) ** 2) / variance)
        # best positive rescaling: how much of the drift is scale rather than shape
        alpha, residual = shape_drift(logits, teacher_test)
        shape = residual / variance
        return {
            "accuracy": round(accuracy(logits, test_y), 4),
            "drift": round(drift, 4),
            "shape_drift": round(shape, 4),
            "logit_scale": round(alpha, 3),
            "logit_std": round(float(logits.std()), 3),
        }

    rows = []
    for threshold in THRESHOLDS:
        compressor = ModelCompressor(threshold=threshold)
        artifact = compressor.compress(state)["artifact"]
        small = compressor.decompress(artifact)

        scaled, learned = scale_recovery(small, scale_loss, steps=SCALE_STEPS,
                                         threshold=threshold, return_scales=True)

        started = time.perf_counter()
        by_mse = fit_steering(net, small, train_x, teacher_train, modules=modules,
                              steps=FIT_STEPS, lr=FIT_LR, loss=MSE)
        by_kl = fit_steering(net, small, train_x, teacher_train, modules=modules,
                             steps=FIT_STEPS, lr=FIT_LR, loss=KL)
        by_ce = fit_steering(net, small, train_x, train_y, modules=modules,
                             steps=FIT_STEPS, lr=FIT_LR, loss=CE)
        fit_seconds = time.perf_counter() - started

        both = fit_steering(net, scaled, train_x, teacher_train, modules=modules,
                            steps=FIT_STEPS, lr=FIT_LR, loss=KL)

        row = {
            "threshold": threshold,
            "teacher_logit_std": round(float(teacher_test.std()), 3),
            "plain": evaluate(small),
            "scales": evaluate(scaled),
            "steer_mse": evaluate(small, by_mse),
            "steer_kl": evaluate(small, by_kl),
            "steer_ce": evaluate(small, by_ce),
            "scales_plus_kl": evaluate(scaled, both),
            "fit_seconds": round(fit_seconds, 2),
        }
        rows.append(row)
        print(f"tau={threshold}: base {baseline_acc:.3f} | "
              f"plain {row['plain']['accuracy']:.3f} | scales {row['scales']['accuracy']:.3f} | "
              f"mse {row['steer_mse']['accuracy']:.3f} | kl {row['steer_kl']['accuracy']:.3f} | "
              f"ce {row['steer_ce']['accuracy']:.3f} | scales+kl {row['scales_plus_kl']['accuracy']:.3f}")

    out = ROOT / "docs" / "data" / "accuracy.json"
    payload = {
        "task": f"{CLASSES}-class Gaussian ring, {DIM} dims, radius {RADIUS}, noise {NOISE}, "
                f"{TRAIN_N} train / {TEST_N} test",
        "baseline_accuracy": round(baseline_acc, 4),
        "thresholds": THRESHOLDS,
        "fit_steps": FIT_STEPS,
        "rows": rows,
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_ACCURACY = " + json.dumps(payload) + ";\n")

    keys = ("plain", "scales", "steer_mse", "steer_kl", "steer_ce", "scales_plus_kl")
    drifts = torch.tensor([row[k]["drift"] for row in rows for k in keys])
    losses = torch.tensor([baseline_acc - row[k]["accuracy"] for row in rows for k in keys])
    corr = float(torch.corrcoef(torch.stack([drifts, losses]))[0, 1])
    payload["drift_accuracy_correlation"] = round(corr, 3)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    out.with_suffix(".js").write_text("window.BAT_ACCURACY = " + json.dumps(payload) + ";\n")
    print(f"wrote {out}  (drift vs accuracy loss: r = {corr:.3f} over {len(drifts)} points)")


if __name__ == "__main__":
    main()
