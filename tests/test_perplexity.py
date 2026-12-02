"""The PPL harness, exercised on a tiny Llama-shaped state dict.

No checkpoint is scored here and no PPL is recorded: these tests hold the forward pass and
the arithmetic, which is all that can be checked before the 1B models are on disk.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from perplexity import architecture, perplexity, read_tokens  # noqa: E402

CONFIG = {
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "intermediate_size": 32,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
}


def tiny_state(vocab=12, hidden=16, heads=4, kv_heads=2, head_dim=4, layers=2,
               inter=32, seed=0, zeros=False):
    generator = torch.Generator().manual_seed(seed)

    def weight(*shape):
        if zeros:
            return torch.zeros(shape)
        return torch.randn(*shape, generator=generator) * 0.1

    state = {"model.embed_tokens.weight": weight(vocab, hidden)}
    for layer in range(layers):
        path = f"model.layers.{layer}."
        state[path + "input_layernorm.weight"] = torch.ones(hidden)
        state[path + "self_attn.q_proj.weight"] = weight(heads * head_dim, hidden)
        state[path + "self_attn.k_proj.weight"] = weight(kv_heads * head_dim, hidden)
        state[path + "self_attn.v_proj.weight"] = weight(kv_heads * head_dim, hidden)
        state[path + "self_attn.o_proj.weight"] = weight(hidden, heads * head_dim)
        state[path + "post_attention_layernorm.weight"] = torch.ones(hidden)
        state[path + "mlp.gate_proj.weight"] = weight(inter, hidden)
        state[path + "mlp.up_proj.weight"] = weight(inter, hidden)
        state[path + "mlp.down_proj.weight"] = weight(hidden, inter)
    state["model.norm.weight"] = torch.ones(hidden)
    state["lm_head.weight"] = weight(vocab, hidden)
    return state


def tokens(count=16, vocab=12):
    return np.arange(count, dtype="int64") % vocab


def test_a_uniform_model_scores_the_vocabulary():
    """Zero weights make every next-token distribution uniform, so PPL must equal the vocab."""
    state = tiny_state(zeros=True)
    config = architecture(state, CONFIG)

    ppl, predicted, _ = perplexity(state, tokens(24), config, context=8)

    assert predicted == 3 * 7  # three windows of eight, one context token each
    assert abs(ppl - 12) < 1e-5


def test_the_same_state_scores_the_same_ppl_twice():
    state = tiny_state(seed=3)
    config = architecture(state, CONFIG)

    first, count, _ = perplexity(state, tokens(32), config, context=8)
    second, count_again, _ = perplexity(state, tokens(32), config, context=8)

    assert count == count_again
    assert first == second
    other_state = tiny_state(seed=4)
    other, _, _ = perplexity(other_state, tokens(32), architecture(other_state, CONFIG),
                             context=8)
    assert other != first


def test_grouped_query_attention_runs_with_fewer_kv_heads():
    state = tiny_state(heads=4, kv_heads=2, head_dim=4)
    config = architecture(state, CONFIG)

    assert config["heads"] == 4 and config["kv_heads"] == 2
    ppl, predicted, _ = perplexity(state, tokens(16), config, context=4)

    assert predicted > 0
    assert ppl > 0 and ppl != float("inf")


def test_the_logit_block_size_does_not_change_the_score():
    """Logits are projected in blocks to bound memory; the score must not depend on the block."""
    state = tiny_state(seed=5)
    config = architecture(state, CONFIG)

    small, count, _ = perplexity(state, tokens(16), config, context=8, logit_block=2)
    large, count_again, _ = perplexity(state, tokens(16), config, context=8, logit_block=7)

    assert count == count_again
    # A different block shape reassociates the projection's float sum; the score must not move.
    assert abs(small - large) / small < 1e-5


def test_the_reference_check_is_recorded():
    """The harness matched transformers on a real checkpoint; the record is in docs/data."""
    data = json.loads((ROOT / "docs" / "data" / "perplexity_check.json").read_text())

    assert data["model"] == "HuggingFaceTB/SmolLM2-135M"
    assert abs(data["reference_ppl"] - data["harness_ppl"]) / data["reference_ppl"] < 1e-5
    assert data["predicted_tokens"]["reference"] == data["predicted_tokens"]["harness"]
    page = (ROOT / "docs" / "local-models.md").read_text(encoding="utf-8")
    assert f"{data['reference_ppl']:.6f}" in page


def test_tokens_load_from_npy_and_json(tmp_path):
    ids = np.arange(10, dtype="int64")
    npy = tmp_path / "tokens.npy"
    js = tmp_path / "tokens.json"
    np.save(npy, ids)
    js.write_text(json.dumps(ids.tolist()), encoding="utf-8")

    assert np.array_equal(read_tokens(npy), ids)
    assert np.array_equal(read_tokens(js), ids)
