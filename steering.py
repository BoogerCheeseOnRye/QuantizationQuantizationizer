"""Correct post-compression drift with an activation offset instead of new weights.

Compression moves a layer's output distribution, and a network downstream of that layer
sees inputs it was never trained on. The recovery stage in ``recovery.py`` fixes this by
moving the weights; model steering fixes it by adding a learned offset to a hidden
activation::

    h' = h + delta

where ``delta`` is fitted on a small set of inputs so the *compressed* model reproduces
the *original* model's outputs. Nothing in the archive changes except the offset, so the
cost is one vector per corrected layer rather than a re-encode.

The offset is fitted with gradient descent through the frozen network (the weights are
untouched; only ``delta`` has gradients), which makes it a very small optimisation: a few
hundred parameters per layer against a million-weight model.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn as nn


def steerable_modules(model: nn.Module, kinds=(nn.ReLU, nn.GELU, nn.Tanh)) -> List[nn.Module]:
    """Modules whose outputs are activations worth correcting."""
    return [module for module in model.modules() if isinstance(module, kinds)]


def _hooks(modules: Sequence[nn.Module], deltas: Sequence[torch.Tensor]):
    handles = []
    for module, delta in zip(modules, deltas):
        handles.append(module.register_forward_hook(lambda m, i, out, d=delta: out + d))
    return handles


def steered_outputs(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    steering: Dict[int, torch.Tensor] | None = None,
    modules: Sequence[nn.Module] | None = None,
    grad: bool = False,
) -> torch.Tensor:
    """Forward pass with optional per-module offsets applied to activations.

    ``grad`` keeps the graph alive for callers that need one (a recovery loss, for
    instance); the default detaches, because this is used for measurement.
    """
    model.load_state_dict({k: v.detach().clone() for k, v in state.items()})
    chosen = list(modules or [])
    handles = []
    if steering:
        handles = [
            module.register_forward_hook(lambda m, i, out, d=steering[index]: out + d)
            for index, module in enumerate(chosen) if index in steering
        ]
    try:
        if grad:
            return model(inputs)
        with torch.no_grad():
            return model(inputs).clone()
    finally:
        for handle in handles:
            handle.remove()


def fit_steering(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    targets: torch.Tensor,
    modules: Sequence[nn.Module] | None = None,
    steps: int = 300,
    lr: float = 5e-2,
    init: Dict[int, torch.Tensor] | None = None,
    loss=None,
) -> Dict[int, torch.Tensor]:
    """Fit one offset per module so the compressed model matches ``targets``.

    ``targets`` are the *uncompressed* model's outputs on ``inputs``, so this is drift
    correction rather than distillation: the labels come from the original network, not
    from a dataset. ``loss`` overrides the default mean-squared error, which matters for
    classifiers: MSE on logits is the drift objective, and section 5.25 shows it disagrees
    with accuracy.
    """
    chosen = list(modules or steerable_modules(model))
    model.load_state_dict({k: v.detach().clone() for k, v in state.items()})
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    deltas = []
    probe = torch.zeros(1, 1)
    with torch.no_grad():
        handles = []
        captured: List[torch.Tensor] = []

        def capture(module, args, output):
            captured.append(output)

        for module in chosen:
            handles.append(module.register_forward_hook(capture))
        model(inputs[:1])
        for handle in handles:
            handle.remove()
    for index, output in enumerate(captured):
        start = init[index] if init and index in init else torch.zeros_like(output[0])
        deltas.append(start.detach().clone().requires_grad_(True))
    del probe

    optimiser = torch.optim.Adam(deltas, lr=lr)
    for _ in range(steps):
        optimiser.zero_grad()
        handles = _hooks(chosen, deltas)
        try:
            predicted = model(inputs)
            objective = loss(predicted, targets) if loss else torch.mean((predicted - targets) ** 2)
        finally:
            for handle in handles:
                handle.remove()
        objective.backward()
        optimiser.step()

    for parameter in model.parameters():
        parameter.requires_grad_(True)
    return {index: delta.detach() for index, delta in enumerate(deltas)}


def activation_means(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    modules: Sequence[nn.Module],
) -> List[torch.Tensor]:
    """Mean activation of each module over ``inputs``."""
    captured: List[torch.Tensor] = []
    handles = [module.register_forward_hook(
        lambda m, i, out: captured.append(out.detach().mean(0))) for module in modules]
    try:
        model.load_state_dict({k: v.detach().clone() for k, v in state.items()})
        with torch.no_grad():
            model(inputs)
    finally:
        for handle in handles:
            handle.remove()
    return captured


def mean_shift(
    model: nn.Module,
    reference_state: Dict[str, torch.Tensor],
    target_state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    modules: Sequence[nn.Module] | None = None,
) -> Dict[int, torch.Tensor]:
    """The classic steering vector: the mean activation difference, no fitting.

    This is the contrastive-activation-addition construction. It needs no gradient and
    costs one forward pass over ``inputs`` per model.
    """
    chosen = list(modules or steerable_modules(model))
    reference = activation_means(model, reference_state, inputs, chosen)
    compressed = activation_means(model, target_state, inputs, chosen)
    return {index: a - b for index, (a, b) in enumerate(zip(reference, compressed))}


def steering_bytes(steering: Dict[int, torch.Tensor]) -> int:
    """Archive cost of storing the offsets as float32."""
    return 4 * sum(int(v.numel()) for v in steering.values())


def shape_drift(predicted: torch.Tensor, target: torch.Tensor) -> tuple:
    """Drift left after the best positive rescaling, plus that factor.

    Raw output error conflates a model that is wrong with one whose outputs are merely
    scaled: section 5.25 measures a classifier that keeps 90.5% accuracy at a raw drift of
    0.95 because its logits are 16.5x too small. This separates the two.
    """
    denominator = float(torch.sum(predicted * predicted))
    if denominator <= 0.0:
        # The outputs collapsed to zero: no rescaling can recover a direction, so the
        # shape error is the raw error. Without this the factor is 0/0 and every
        # downstream envelope gets a NaN to interpolate.
        return 0.0, float(torch.mean(target ** 2))
    alpha = float(torch.sum(predicted * target) / denominator)
    residual = float(torch.mean((alpha * predicted - target) ** 2))
    return alpha, residual


def drift(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    reference: torch.Tensor,
    variance: float,
) -> float:
    """Relative output drift, the distortion measure used in section 5.21."""
    out = steered_outputs(model, state, inputs)
    return float(torch.mean((out - reference) ** 2).item() / variance)


def steered_drift(
    model: nn.Module,
    state: Dict[str, torch.Tensor],
    inputs: torch.Tensor,
    reference: torch.Tensor,
    variance: float,
    steering: Dict[int, torch.Tensor],
    modules: Sequence[nn.Module],
) -> float:
    out = steered_outputs(model, state, inputs, steering=steering, modules=modules)
    return float(torch.mean((out - reference) ** 2).item() / variance)
