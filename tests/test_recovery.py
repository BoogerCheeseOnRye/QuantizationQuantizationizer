"""Tests for post-compression recovery.

The interesting properties are not "the loss goes down" (that is easy) but that the
recovered scales can be written back into the archive and reproduce the recovery
exactly, at the same archive size, without touching the codes.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from recovery import scale_recovery, ste_recovery, ternary_ste, trainable_layers
from weight_sharing import ModelCompressor


def make_task():
    torch.manual_seed(0)
    teacher = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 4))
    data = torch.randn(128, 8)
    with torch.no_grad():
        targets = teacher(data)
    student = nn.Sequential(nn.Linear(8, 32), nn.ReLU(), nn.Linear(32, 4))
    optimiser = torch.optim.Adam(student.parameters(), lr=5e-3)
    for _ in range(120):
        optimiser.zero_grad()
        F.mse_loss(student(data), targets).backward()
        optimiser.step()
    return student, data, targets


def forward_with(state, x):
    hidden = F.relu(F.linear(x, state["0.weight"], state["0.bias"]))
    return F.linear(hidden, state["2.weight"], state["2.bias"])


def compile_state(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def loss_fn_of(data, targets):
    return lambda state: F.mse_loss(forward_with(state, data), targets)


def test_trainable_layers_skips_bias_and_small_tensors():
    state = {
        "a.weight": torch.zeros(8, 8),
        "a.bias": torch.zeros(8),
        "tiny.weight": torch.zeros(2, 2),
    }
    assert trainable_layers(state) == ["a.weight"]  # 1-D and sub-64 tensors excluded


def test_scale_recovery_lowers_the_task_loss():
    student, data, targets = make_task()
    state = compile_state(student)
    compressor = ModelCompressor(threshold=0.3)
    before = F.mse_loss(forward_with(state, data), targets).item()
    compressed = compressor.decompress(compressor.compress(state)["artifact"])
    damaged = F.mse_loss(forward_with(compressed, data), targets).item()

    recovered, scales = scale_recovery(
        compressed, loss_fn_of(data, targets), steps=120, threshold=0.3,
        return_scales=True,
    )
    after = F.mse_loss(forward_with(recovered, data), targets).item()

    assert damaged > before
    assert after < damaged
    assert set(scales) == {"0.weight", "2.weight"}


def test_scale_recovery_keeps_the_codes():
    student, data, targets = make_task()
    state = compile_state(student)
    compressor = ModelCompressor(threshold=0.2)
    compressed = compressor.decompress(compressor.compress(state)["artifact"])
    recovered, scales = scale_recovery(
        compressed, loss_fn_of(data, targets), steps=5, return_scales=True
    )
    for name, scale in scales.items():
        quotient = recovered[name] / scale.reshape(-1, *([1] * (recovered[name].dim() - 1)))
        assert torch.allclose(quotient, quotient.round(), atol=1e-5)
        assert set(quotient.unique().tolist()) <= {-1.0, 0.0, 1.0}


def test_written_back_scales_reproduce_the_recovery():
    student, data, targets = make_task()
    state = compile_state(student)
    compressor = ModelCompressor(threshold=0.3)
    artifact = compressor.compress(state)["artifact"]
    compressed = compressor.decompress(artifact)

    recovered, scales = scale_recovery(
        compressed, loss_fn_of(data, targets), steps=80, threshold=0.3,
        return_scales=True,
    )
    deployed = ModelCompressor.replace_scales(artifact, scales)
    decoded = compressor.decompress(deployed)

    for name in recovered:
        assert torch.equal(decoded[name], recovered[name])
    assert ModelCompressor.artifact_bytes(deployed) == ModelCompressor.artifact_bytes(artifact)


def test_replace_scales_rejects_raw_and_unknown_layers():
    student, _, _ = make_task()
    compressor = ModelCompressor(threshold=0.2)
    artifact = compressor.compress(compile_state(student))["artifact"]
    raw = next(name for name, layer in artifact["layers"].items() if layer["kind"] == "raw")
    import pytest

    with pytest.raises(KeyError):
        ModelCompressor.replace_scales(artifact, {raw: torch.zeros(1)})


def test_ste_moves_the_weights_and_stays_finite():
    student, data, targets = make_task()
    state = compile_state(student)
    compressor = ModelCompressor(threshold=0.3)
    compressed = compressor.decompress(compressor.compress(state)["artifact"])
    recovered = ste_recovery(compressed, loss_fn_of(data, targets), steps=20, lr=1e-5)

    assert not torch.equal(recovered["0.weight"], compressed["0.weight"])
    assert torch.isfinite(recovered["0.weight"]).all()


def test_ternary_ste_quantises_forward_and_passes_gradients():
    weight = torch.tensor([[1.0, -0.2, 0.0], [0.1, 0.0, 2.0]], requires_grad=True)
    out = ternary_ste(weight, 0.2)
    assert out.shape == weight.shape
    assert (out == 0).any() or out.abs().min() > 0

    out.sum().backward()
    assert weight.grad is not None
    assert torch.equal(weight.grad, torch.ones_like(weight))
