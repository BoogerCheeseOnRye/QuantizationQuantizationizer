"""Tests for the scale-invariant distortion axis added in section 5.27."""
from __future__ import annotations

import torch

from steering import shape_drift


def test_identical_outputs_have_no_shape_error():
    target = torch.randn(32, 8)
    alpha, residual = shape_drift(target.clone(), target)
    assert abs(alpha - 1.0) < 1e-5
    assert residual < 1e-10


def test_shape_drift_ignores_a_positive_rescaling():
    """The residual is invariant; the fitted factor is its reciprocal, by definition."""
    target = torch.randn(32, 8)
    for scale in (0.01, 0.5, 1.0, 3.0, 17.0):
        alpha, residual = shape_drift(scale * target, target)
        assert residual < 1e-8 * max(1.0, scale ** 2), (scale, residual)
        assert abs(alpha * scale - 1.0) < 1e-4


def test_shape_drift_is_never_worse_than_raw_error():
    target = torch.randn(64, 16)
    predicted = 0.2 * target + 0.4 * torch.randn(64, 16)
    _, residual = shape_drift(predicted, target)
    raw = float(torch.mean((predicted - target) ** 2))
    assert residual <= raw


def test_collapsed_output_falls_back_to_raw_error():
    """A codec that emits zeros cannot be rescaled into a direction."""
    target = torch.randn(16, 4)
    alpha, residual = shape_drift(torch.zeros(16, 4), target)
    raw = float(torch.mean(target ** 2))
    assert alpha == 0.0
    assert abs(residual - raw) < 1e-9
    assert not torch.isnan(torch.tensor(residual))


def test_shape_drift_recovers_the_scale_factor():
    target = torch.randn(128, 6)
    for scale in (0.05, 0.5, 2.0, 10.0):
        alpha, residual = shape_drift(scale * target, target)
        assert abs(alpha - 1.0 / scale) < 1e-4
        assert residual < 1e-8
