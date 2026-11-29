"""Tests for activation steering as drift correction."""
from __future__ import annotations

import torch

from steering import (
    activation_means,
    fit_steering,
    mean_shift,
    shape_drift,
    steerable_modules,
    steered_drift,
    steered_outputs,
)
from weight_sharing import ModelCompressor


def make_model(seed=0):
    torch.manual_seed(seed)
    return torch.nn.Sequential(
        torch.nn.Linear(32, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, 16),
    )


def test_hooks_do_not_leak_between_calls():
    model = make_model()
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(8, 32)
    reference = steered_outputs(model, state, x)
    modules = steerable_modules(model)
    steered = steered_outputs(model, state, x, steering={0: torch.ones(64)}, modules=modules)
    after = steered_outputs(model, state, x)
    assert not torch.allclose(steered, reference)
    assert torch.equal(after, reference)


def test_zero_offset_is_a_no_op():
    model = make_model(1)
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    x = torch.randn(4, 32)
    modules = steerable_modules(model)
    zeros = {i: torch.zeros_like(v)
             for i, v in enumerate(activation_means(model, state, x, modules))}
    assert torch.equal(
        steered_outputs(model, state, x, steering=zeros, modules=modules),
        steered_outputs(model, state, x),
    )


def test_mean_shift_is_the_mean_activation_difference():
    model = make_model(2)
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    other = {k: v * 0.5 for k, v in state.items()}
    x = torch.randn(16, 32)
    modules = steerable_modules(model)
    shift = mean_shift(model, state, other, x, modules)
    reference = activation_means(model, state, x, modules)
    compressed = activation_means(model, other, x, modules)
    for index in range(len(modules)):
        assert torch.allclose(shift[index], reference[index] - compressed[index])


def test_fitted_steering_reduces_held_out_drift():
    model = make_model(3)
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    train_x = torch.randn(256, 32, generator=torch.Generator().manual_seed(4))
    hold_x = torch.randn(128, 32, generator=torch.Generator().manual_seed(5))
    train_y = steered_outputs(model, state, train_x)
    hold_y = steered_outputs(model, state, hold_x)
    variance = float(torch.var(hold_y))

    compressor = ModelCompressor(threshold=0.3)
    small = compressor.decompress(compressor.compress(state)["artifact"])
    modules = steerable_modules(model)
    before = float(torch.mean((steered_outputs(model, small, hold_x) - hold_y) ** 2) / variance)

    steering = fit_steering(model, small, train_x, train_y, modules=modules, steps=120, lr=0.05)
    after = steered_drift(model, small, hold_x, hold_y, variance, steering, modules)
    assert after < 0.9 * before, (before, after)
    assert all(torch.is_tensor(v) for v in steering.values())


def test_a_custom_loss_changes_what_the_fit_optimises():
    model = make_model(8)
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    train_x = torch.randn(64, 32, generator=torch.Generator().manual_seed(9))
    train_y = steered_outputs(model, state, train_x)
    compressor = ModelCompressor(threshold=0.3)
    small = compressor.decompress(compressor.compress(state)["artifact"])
    modules = steerable_modules(model)

    mse = fit_steering(model, small, train_x, train_y, modules=modules, steps=40, lr=0.05)
    cosine = fit_steering(
        model, small, train_x, train_y, modules=modules, steps=40, lr=0.05,
        loss=lambda p, t: -torch.nn.functional.cosine_similarity(p, t, dim=1).mean(),
    )
    assert any(not torch.allclose(mse[i], cosine[i]) for i in mse)


def test_best_rescaling_never_increases_the_error():
    target = torch.randn(64, 8)
    predicted = 0.05 * target + 0.1 * torch.randn(64, 8)
    alpha, residual = shape_drift(predicted, target)
    raw = float(torch.mean((predicted - target) ** 2))
    assert residual <= raw
    assert alpha > 0
    # the fitted factor is the least-squares optimum, so nudging it cannot help
    for scale in (0.9, 1.1):
        assert float(torch.mean((alpha * scale * predicted - target) ** 2)) > residual


def test_weights_are_untouched_by_fitting():
    model = make_model(6)
    model.eval()
    state = {k: v.clone() for k, v in model.state_dict().items()}
    train_x = torch.randn(64, 32)
    train_y = steered_outputs(model, state, train_x)
    compressor = ModelCompressor(threshold=0.3)
    small = compressor.decompress(compressor.compress(state)["artifact"])
    before = {k: v.clone() for k, v in small.items()}
    fit_steering(model, small, train_x, train_y, steps=20)
    assert all(torch.equal(small[k], before[k]) for k in before)
    assert all(p.requires_grad for p in model.parameters())
