"""Post-compression recovery.

Quantisation error is not benign noise: at matched weight error, the ternary code moves
a network's output 1.4-2.7x further than random noise does (paper section 5.14), because
it deletes the weakest connections and biases every survivor toward its channel scale.
Recovery means training after decompression to undo that specific damage.

Two modes are implemented, both operating on a state dict so they do not care which
module the weights came from:

    scales   keep the ternary codes fixed and learn only the per-channel scales. The
             archive size cannot grow, because the scale count is unchanged.
    ste      fine-tune the weights with a straight-through estimator, re-quantising on
             every forward pass. The codes may change, so the archive is re-encoded
             afterwards and its new size is reported with the result.

Both take a ``loss_fn(state) -> torch.Tensor`` callback, which is the whole interface:
the caller builds a model from the state dict and returns a differentiable loss.
"""
from __future__ import annotations

from typing import Callable, Dict

import torch

from quantization import flatten_out_channels

LossFn = Callable[[Dict[str, torch.Tensor]], torch.Tensor]


def _channel_scale(weight: torch.Tensor) -> torch.Tensor:
    return torch.clamp(flatten_out_channels(weight).abs().mean(dim=1), min=1e-8)


def _channel_max(weight: torch.Tensor) -> torch.Tensor:
    """Per-channel magnitude of a ternary code, i.e. the scale the codec stored.

    Dividing a decoded ternary tensor by its mean magnitude would be wrong wherever a
    channel has zeros: the mean is attenuated by the zero fraction, so rounding the
    quotient no longer recovers {\u22121, 0, +1}.
    """
    return torch.clamp(flatten_out_channels(weight).abs().max(dim=1).values, min=1e-8)


def _ternary(weight: torch.Tensor, threshold: float) -> torch.Tensor:
    """Per-channel ternary quantisation, matching the codec's rule."""
    scale = _channel_scale(weight)
    flat = flatten_out_channels(weight)
    normalised = flat / scale.unsqueeze(1)
    cut = threshold * normalised.abs().max(dim=1, keepdim=True).values
    codes = torch.sign(normalised) * (normalised.abs() >= cut).to(normalised.dtype)
    return (codes * scale.unsqueeze(1)).reshape(weight.shape)


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, threshold):
        return _ternary(weight, threshold)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output, None


def ternary_ste(weight: torch.Tensor, threshold: float) -> torch.Tensor:
    """Quantise on the forward pass, pass gradients straight through."""
    return _StraightThrough.apply(weight, threshold)


def trainable_layers(state: Dict[str, torch.Tensor], min_numel: int = 64):
    """The tensors the codec encodes: floating point, at least 2-D, large enough."""
    return [
        name for name, tensor in state.items()
        if tensor.is_floating_point() and tensor.dim() >= 2 and tensor.numel() >= min_numel
    ]


def scale_recovery(
    state: Dict[str, torch.Tensor],
    loss_fn: LossFn,
    steps: int = 200,
    lr: float = 5e-3,
    threshold: float = 0.2,
    return_scales: bool = False,
):
    """Learn per-channel scales with the ternary codes frozen.

    The codes are read off the decompressed weights by dividing by the per-channel
    maximum, which is the scale the codec stored, so what comes back is the same archive
    with better scales. Nothing else about it changes and the size is identical. Pass
    ``return_scales=True`` to get the learned scales back, so they can be written into
    the archive with :meth:`ModelCompressor.replace_scales`.
    """
    recovered = {name: tensor.clone() for name, tensor in state.items()}
    layers = trainable_layers(state)
    codes: Dict[str, torch.Tensor] = {}
    scales: Dict[str, torch.nn.Parameter] = {}

    for name in layers:
        weight = state[name].detach().float()
        scale = _channel_max(weight)
        codes[name] = torch.round(flatten_out_channels(weight) / scale.unsqueeze(1))
        scales[name] = torch.nn.Parameter(scale.clone())

    optimiser = torch.optim.Adam(scales.values(), lr=lr)
    for _ in range(steps):
        optimiser.zero_grad()
        candidate = dict(state)
        for name in layers:
            dequantised = codes[name] * scales[name].unsqueeze(1)
            candidate[name] = dequantised.reshape(state[name].shape)
        loss = loss_fn(candidate)
        loss.backward()
        optimiser.step()

    learned = {}
    for name in layers:
        dequantised = codes[name] * scales[name].detach().unsqueeze(1)
        recovered[name] = dequantised.reshape(state[name].shape)
        learned[name] = scales[name].detach().clone()
    if return_scales:
        return recovered, learned
    return recovered


def ste_recovery(
    state: Dict[str, torch.Tensor],
    loss_fn: LossFn,
    steps: int = 200,
    lr: float = 1e-3,
    threshold: float = 0.2,
) -> Dict[str, torch.Tensor]:
    """Fine-tune weights through the quantiser, then hand back the float weights.

    The returned weights are unquantised: they are what the codec re-encodes, so the
    caller must measure the resulting archive rather than assume it is the same size.
    """
    layers = trainable_layers(state)
    weights = {name: state[name].clone().float().requires_grad_(True) for name in layers}
    optimiser = torch.optim.Adam(weights.values(), lr=lr)

    for _ in range(steps):
        optimiser.zero_grad()
        candidate = dict(state)
        for name in layers:
            candidate[name] = ternary_ste(weights[name], threshold)
        loss = loss_fn(candidate)
        loss.backward()
        optimiser.step()

    recovered = {name: tensor.clone() for name, tensor in state.items()}
    for name in layers:
        recovered[name] = weights[name].detach()
    return recovered
