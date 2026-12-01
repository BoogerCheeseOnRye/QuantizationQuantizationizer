#!/usr/bin/env python3
"""Held-out perplexity for a checkpoint and its archive — UNRUN.

No number produced by this file has been recorded anywhere: the 1B checkpoints are not on
the machine yet, so this is the harness described in docs/local-models.md, written before
the run and marked as such. It uses only torch and numpy.

Tokenisation is deliberately out of scope. Pass pre-tokenised ids from the model's own
tokenizer (``.npy`` of ints, or a JSON list), so the measurement does not depend on a
tokenizer implementation here and the same ids can be used for every configuration.

The architecture is the Llama family as Hugging Face names it: RMSNorm, RoPE, grouped-query
attention with optional q/k/v biases (Qwen2), SwiGLU MLP, tied or untied embedding. The
config is the model's own ``config.json``.

Usage:
    python scripts/perplexity.py --config config.json --state model.safetensors \
        --tokens heldout.npy [--context 1024] [--logit-block 128] [--device cuda]
    python scripts/perplexity.py ... --archive archive.thebat    # reports both

PPL is exp(mean negative log-likelihood) over non-overlapping windows of ``--context``
tokens; the first token of each window is context only, as in the usual sliding-window
evaluation with stride equal to the context.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from local_models import load  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

UNRUN = "UNRUN: no checkpoint has been evaluated with this file; no PPL is recorded."


def read_config(source):
    """The model's config.json as a dict, or a dict passed straight through."""
    if isinstance(source, dict):
        return source
    return json.loads(Path(source).read_text(encoding="utf-8"))


def read_tokens(path):
    """Token ids from a .npy array or a JSON list; no tokenizer is used here."""
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype("int64").reshape(-1)
    return np.asarray(json.loads(path.read_text(encoding="utf-8")), dtype="int64").reshape(-1)


def find_key(state, *candidates):
    for name in candidates:
        if name in state:
            return name
    return None


def architecture(state, config):
    """Everything the forward needs, checked against the tensors that are present."""
    embed = find_key(state, "model.embed_tokens.weight", "embed_tokens.weight")
    if embed is None:
        raise KeyError("no token embedding (model.embed_tokens.weight) in the checkpoint")
    vocab, hidden = state[embed].shape
    layers = {int(name.split(".layers.")[1].split(".")[0])
              for name in state if ".layers." in name}
    if not layers:
        raise KeyError("no model.layers.N tensors in the checkpoint")
    head = find_key(state, "lm_head.weight")
    tied = head is None
    heads = int(config.get("num_attention_heads", 0))
    if not heads:
        raise KeyError("config has no num_attention_heads; attention cannot be shaped")
    head_dim = int(config.get("head_dim") or hidden // heads)
    return {
        "embed": embed,
        "lm_head": head,
        "tied": tied,
        "vocab": int(vocab),
        "hidden": int(hidden),
        "layers": max(layers) + 1,
        "heads": heads,
        "kv_heads": int(config.get("num_key_value_heads") or heads),
        "head_dim": head_dim,
        "intermediate": int(config.get("intermediate_size") or 4 * hidden),
        "rope_theta": float(config.get("rope_theta", 10000.0)),
        "eps": float(config.get("rms_norm_eps", 1e-6)),
        "prefix": "model." if embed.startswith("model.") else "",
    }


def rms_norm(x, weight, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight


def rope_tables(length, head_dim, theta, device, dtype):
    """cos/sin [length, head_dim/2] for positions 0..length-1."""
    half = head_dim // 2
    inv = theta ** (-torch.arange(0, half, device=device, dtype=torch.float32) / half)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv[None, :]
    return torch.cos(angles).to(dtype), torch.sin(angles).to(dtype)


def apply_rope(x, cos, sin):
    """x is [length, heads, head_dim]; rotate the two halves, as HF's Llama does.

    The interleaved (GPT-NeoX) layout rotates consecutive pairs instead and scores
    plausible-looking nonsense on a Llama checkpoint, which is why the harness is checked
    against transformers before it is trusted.
    """
    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :], sin[:, None, :]
    return torch.cat((first * cos - second * sin, first * sin + second * cos), dim=-1)


def forward_hidden(state, config, tokens, device):
    """The transformer stack, up to the final norm; logits are projected in blocks later."""
    tokens = tokens.to(device)
    length = tokens.shape[0]
    dtype = state[config["embed"]].dtype
    cos, sin = rope_tables(length, config["head_dim"], config["rope_theta"], device, dtype)
    prefix = config["prefix"]
    x = state[config["embed"]][tokens]
    for layer in range(config["layers"]):
        path = f"{prefix}layers.{layer}."
        norm = rms_norm(x, state[path + "input_layernorm.weight"], config["eps"])
        q = F.linear(norm, state[path + "self_attn.q_proj.weight"],
                     state.get(path + "self_attn.q_proj.bias"))
        k = F.linear(norm, state[path + "self_attn.k_proj.weight"],
                     state.get(path + "self_attn.k_proj.bias"))
        v = F.linear(norm, state[path + "self_attn.v_proj.weight"],
                     state.get(path + "self_attn.v_proj.bias"))
        heads, kv_heads, head_dim = config["heads"], config["kv_heads"], config["head_dim"]
        q = apply_rope(q.view(length, heads, head_dim), cos, sin).transpose(0, 1)
        k = apply_rope(k.view(length, kv_heads, head_dim), cos, sin).transpose(0, 1)
        v = v.view(length, kv_heads, head_dim).transpose(0, 1)
        if kv_heads != heads:
            repeat = heads // kv_heads
            k = k.repeat_interleave(repeat, dim=0)
            v = v.repeat_interleave(repeat, dim=0)
        attn = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)[0]
        attn = attn.transpose(0, 1).reshape(length, heads * head_dim)
        x = x + F.linear(attn, state[path + "self_attn.o_proj.weight"],
                         state.get(path + "self_attn.o_proj.bias"))
        norm = rms_norm(x, state[path + "post_attention_layernorm.weight"], config["eps"])
        gate = F.linear(norm, state[path + "mlp.gate_proj.weight"],
                        state.get(path + "mlp.gate_proj.bias"))
        up = F.linear(norm, state[path + "mlp.up_proj.weight"],
                      state.get(path + "mlp.up_proj.bias"))
        down = F.linear(F.silu(gate) * up, state[path + "mlp.down_proj.weight"],
                        state.get(path + "mlp.down_proj.bias"))
        x = x + down
    final = find_key(state, prefix + "norm.weight")
    if final is not None:
        x = rms_norm(x, state[final], config["eps"])
    return x


def logits_for(hidden, weight):
    return F.linear(hidden, weight)


@torch.no_grad()
def perplexity(state, tokens, config=None, context=1024, logit_block=128, device="cpu"):
    """Return (ppl, predicted_tokens, seconds) over non-overlapping context windows."""
    if not isinstance(config, dict) or "vocab" not in config:
        config = architecture(state, config or {})
    state = {name: tensor.to(device) for name, tensor in state.items()}
    weight = state[config["lm_head"]] if not config["tied"] else state[config["embed"]]
    started = time.time()
    total_nll, count = 0.0, 0
    tokens = np.asarray(tokens, dtype="int64")
    for start in range(0, len(tokens) - 1, context):
        window = torch.from_numpy(tokens[start:start + context])
        if window.numel() < 2:
            continue
        hidden = forward_hidden(state, config, window, device)
        targets = window[1:]
        for offset in range(0, targets.numel(), logit_block):
            target = targets[offset:offset + logit_block]
            block = hidden[offset:offset + target.numel()]
            total_nll += float(F.cross_entropy(logits_for(block, weight), target,
                                               reduction="sum"))
            count += int(target.numel())
    if not count:
        raise ValueError("fewer than two tokens; nothing to predict")
    return math.exp(total_nll / count), count, time.time() - started


def decompressed(path, device="cpu"):
    """The weights an archive decodes to, for the fidelity pass."""
    artifact = ModelCompressor.load(path)
    return {name: tensor.float().to(device)
            for name, tensor in ModelCompressor(mode=artifact.get("mode", "ternary"),
                                                container=artifact.get("container", "deflate")
                                                ).decompress(artifact).items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="the model's config.json")
    parser.add_argument("--state", required=True, help="checkpoint (.safetensors or .pt)")
    parser.add_argument("--tokens", required=True, help="held-out ids (.npy or .json)")
    parser.add_argument("--archive", help="a .thebat archive to score as well")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--logit-block", type=int, default=128,
                        help="positions projected to logits at a time; bounds peak memory")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    print(UNRUN)
    tokens = read_tokens(args.tokens)
    state, _ = load(args.state)
    config = architecture(state, read_config(args.config))
    ppl, count, seconds = perplexity(state, tokens, config,
                                     context=args.context, logit_block=args.logit_block,
                                     device=args.device)
    print(f"state   PPL {ppl:.4f} over {count} predicted tokens in {seconds:.1f}s")
    if args.archive:
        restored = decompressed(args.archive, args.device)
        ppl_a, count_a, seconds_a = perplexity(restored, tokens, config,
                                               context=args.context,
                                               logit_block=args.logit_block,
                                               device=args.device)
        delta = 100.0 * (ppl_a - ppl) / ppl
        print(f"archive PPL {ppl_a:.4f} over {count_a} predicted tokens in {seconds_a:.1f}s "
              f"({delta:+.2f}% against the checkpoint)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
