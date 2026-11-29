"""Competing post-training quantisers, so the lossy score has something to compare to.

The W_D table scores this codec against a reference *grid* — uniform quantisation
crossed with magnitude pruning, both produced by this repository. That is a fair
denominator but a self-referential one: it says how the codec compares to its own
building blocks, not to anything anyone else ships.

This module supplies the missing side of the comparison. GPTQ [9] is the most widely
used post-training quantiser for transformer weights: it quantises one layer at a time
and uses the inverse Hessian of that layer's calibration inputs to push the rounding
error of every column into the columns not yet quantised. RTN is the same bit width with
plain round-to-nearest, which is what GPTQ is measured against in its own paper.

Both are applied to the same state dict, on the same calibration inputs, and their bytes
are counted the way a real checkpoint is stored: packed codes, fp16 group scales, fp16
for everything not quantised (biases, LayerNorm), then gzip -9 — the same container the
reference grid gets. Neither is a strawman: 4 bits with 128-wide groups is the default in
every GPTQ release, and RTN at the same width is its published baseline.

Both encoders return a ``decode`` callable that rebuilds the fp32 state from the packed
payload, so the time term in W_D covers the same work on both sides.

Usage (imported by scripts/lossy_shape_probe.py):

    from competitors import gptq_quantise, rtn_quantise
"""
from __future__ import annotations

import time
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch

State = Dict[str, torch.Tensor]


def _layer_inputs(model: torch.nn.Module, state: State,
                  calibration: torch.Tensor) -> List[torch.Tensor]:
    """Input activation of every Linear layer, in forward order."""
    model.load_state_dict({k: v.float().clone() for k, v in state.items()})
    collected: List[torch.Tensor] = []
    x = calibration
    with torch.no_grad():
        for layer in model.layers:
            if isinstance(layer, torch.nn.Linear):
                collected.append(x.clone())
                x = layer(x)
            else:
                x = layer(x)
    return collected


def _pack_int(values: torch.Tensor) -> bytes:
    """Two signed 4-bit fields per byte, sign in bit 3."""
    flat = values.reshape(-1).to(torch.int64).numpy().astype(np.int64)
    if flat.size % 2:
        flat = np.append(flat, 0)
    low = (flat[0::2] & 0xF).astype(np.uint8)
    high = ((flat[1::2] & 0xF) << 4).astype(np.uint8)
    return (low | high).tobytes()


def _unpack_int(payload: bytes, count: int) -> np.ndarray:
    packed = np.frombuffer(payload, dtype=np.uint8)
    low = (packed & 0xF).astype(np.int8)
    high = ((packed >> 4) & 0xF).astype(np.int8)
    interleaved = np.empty(packed.size * 2, dtype=np.int8)
    interleaved[0::2] = low
    interleaved[1::2] = high
    signed = ((interleaved.astype(np.int16) ^ 0x8) - 0x8).astype(np.int8)
    return signed[:count]


def _qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def _group_scale(w: torch.Tensor, group: int, column: int, qmax: int) -> torch.Tensor:
    """Symmetric per-output-channel scale over the group holding ``column``."""
    start = (column // group) * group
    end = min(start + group, w.shape[1])
    scale = w[:, start:end].abs().max(dim=1).values / qmax
    return torch.where(scale == 0, torch.ones_like(scale), scale)


class _LinearLayout:
    """Per-tensor bookkeeping shared by encode and decode."""

    def __init__(self, name: str, shape: Tuple[int, ...], group: int, bits: int,
                 scales: torch.Tensor, codes: torch.Tensor, payload: bytes):
        self.name = name
        self.shape = shape
        self.group = group
        self.bits = bits
        self.scales = scales
        self.codes = codes
        self.payload = payload


def _decode(layers: List[_LinearLayout], passthrough: State) -> State:
    """Rebuild the fp32 state from packed codes, group scales and fp16 tensors."""
    state: State = {}
    for layer in layers:
        codes = _unpack_int(layer.payload, layer.codes.numel())
        out_features, in_features = layer.shape
        matrix = np.empty((out_features, in_features), dtype=np.float32)
        scales = layer.scales.numpy().astype(np.float32)
        rows = codes.reshape(out_features, in_features).astype(np.float32)
        for g in range(scales.shape[1]):
            lo, hi = g * layer.group, min((g + 1) * layer.group, in_features)
            matrix[:, lo:hi] = rows[:, lo:hi] * scales[:, g : g + 1]
        state[layer.name] = torch.from_numpy(matrix).reshape(layer.shape)
    for name, tensor in passthrough.items():
        state[name] = tensor.to(torch.float16).float()
    return state


def gptq_quantise(
    model: torch.nn.Module,
    state: State,
    calibration: torch.Tensor,
    bits: int = 4,
    group: int = 128,
    damp: float = 0.01,
) -> Tuple[State, bytes, float, Callable[[], State]]:
    """GPTQ: layer-wise, Hessian-compensated rounding.

    Returns (rebuilt state, payload, encode seconds, decode callable).
    """
    start = time.perf_counter()
    inputs = _layer_inputs(model, state, calibration)
    quantised_state: State = {}
    layers: List[_LinearLayout] = []
    payload_all = bytearray()
    qmax = _qmax(bits)
    linear_index = 0

    for name, weight in state.items():
        if weight.dim() != 2:
            continue
        x = inputs[linear_index]
        linear_index += 1
        w = weight.detach().clone().float()
        out_features, in_features = w.shape
        w_ref = w.detach().clone()  # scales come from the original weights, as in GPTQ

        hessian = (x.T @ x) / max(x.shape[0], 1)
        dead = torch.diag(hessian) == 0
        if bool(dead.any()):
            hessian[dead, dead] = 1.0
        hessian += damp * torch.mean(torch.diag(hessian)) * torch.eye(
            in_features, dtype=hessian.dtype
        )
        try:
            hinv = torch.cholesky_inverse(torch.linalg.cholesky(hessian))
        except Exception:
            hinv = torch.linalg.pinv(hessian)

        quantised = torch.zeros_like(w)
        codes = torch.zeros_like(w, dtype=torch.int64)
        scales = torch.zeros(out_features, (in_features + group - 1) // group)
        block = 128
        for start_col in range(0, in_features, block):
            end_col = min(start_col + block, in_features)
            block_w = w[:, start_col:end_col].clone()
            block_q = torch.zeros_like(block_w)
            block_codes = torch.zeros_like(block_w, dtype=torch.int64)
            block_err = torch.zeros_like(block_w)
            block_hinv = hinv[start_col:end_col, start_col:end_col]
            for offset in range(end_col - start_col):
                column = block_w[:, offset]
                d = block_hinv[offset, offset]
                if d <= 0:
                    d = torch.tensor(1e-8)
                absolute = start_col + offset
                scale = _group_scale(w_ref, group, absolute, qmax)
                code = torch.clamp(torch.round(column / scale), -qmax, qmax)
                block_codes[:, offset] = code.to(torch.int64)
                block_q[:, offset] = code * scale
                block_err[:, offset] = (column - block_q[:, offset]) / d
                block_w[:, offset:] -= block_err[:, offset].outer(
                    block_hinv[offset, offset:]
                )
            quantised[:, start_col:end_col] = block_q
            codes[:, start_col:end_col] = block_codes
            scales[:, start_col // group] = _group_scale(w_ref, group, start_col, qmax)
            w[:, end_col:] -= block_err @ hinv[start_col:end_col, end_col:]

        quantised_state[name] = quantised.reshape(weight.shape)
        packed = _pack_int(codes)
        payload_all += packed
        payload_all += scales.to(torch.float16).numpy().tobytes()
        layers.append(_LinearLayout(name, tuple(weight.shape), group, bits, scales, codes, packed))

    passthrough = {k: v for k, v in state.items() if v.dim() != 2}
    for tensor in passthrough.values():
        payload_all += tensor.detach().float().to(torch.float16).numpy().tobytes()
    rebuilt: State = {
        name: quantised_state.get(name, tensor.detach().clone().float().to(torch.float16).float())
        for name, tensor in state.items()
    }

    seconds = time.perf_counter() - start
    return rebuilt, bytes(payload_all), seconds, lambda: _decode(layers, passthrough)


def rtn_quantise(
    model: torch.nn.Module,
    state: State,
    calibration: torch.Tensor,
    bits: int = 4,
    group: int = 128,
) -> Tuple[State, bytes, float, Callable[[], State]]:
    """Round-to-nearest at the same bit width and group size: GPTQ's own baseline."""
    del model, calibration
    start = time.perf_counter()
    quantised_state: State = {}
    layers: List[_LinearLayout] = []
    payload_all = bytearray()
    qmax = _qmax(bits)

    for name, weight in state.items():
        if weight.dim() != 2:
            continue
        w = weight.detach().clone().float()
        out_features, in_features = w.shape
        scales = torch.zeros(out_features, (in_features + group - 1) // group)
        codes = torch.zeros_like(w, dtype=torch.int64)
        quantised = torch.zeros_like(w)
        for g in range(scales.shape[1]):
            lo, hi = g * group, min((g + 1) * group, in_features)
            scale = w[:, lo:hi].abs().max(dim=1).values / qmax
            scale = torch.where(scale == 0, torch.ones_like(scale), scale)
            code = torch.clamp(torch.round(w[:, lo:hi] / scale[:, None]), -qmax, qmax)
            codes[:, lo:hi] = code.to(torch.int64)
            quantised[:, lo:hi] = code * scale[:, None]
            scales[:, g] = scale
        quantised_state[name] = quantised.reshape(weight.shape)
        packed = _pack_int(codes)
        payload_all += packed
        payload_all += scales.to(torch.float16).numpy().tobytes()
        layers.append(_LinearLayout(name, tuple(weight.shape), group, bits, scales, codes, packed))

    passthrough = {k: v for k, v in state.items() if v.dim() != 2}
    for tensor in passthrough.values():
        payload_all += tensor.detach().float().to(torch.float16).numpy().tobytes()
    rebuilt: State = {
        name: quantised_state.get(name, tensor.detach().clone().float().to(torch.float16).float())
        for name, tensor in state.items()
    }

    seconds = time.perf_counter() - start
    return rebuilt, bytes(payload_all), seconds, lambda: _decode(layers, passthrough)
