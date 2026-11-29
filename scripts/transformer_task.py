#!/usr/bin/env python3
"""Compress a small transformer, and report what the archive costs in bits per character.

Every accuracy number in Part I comes from an MLP. §7 states that plainly and lists a trained
transformer as the missing measurement, because a transformer is where the weight distributions
this codec relies on — heavy near zero, per-channel scale differences of two orders of magnitude
— are least like the MLP's. This probe is the smallest honest version of that test: a 2-layer,
96-wide character model on TinyShakespeare, trained on CPU in a couple of minutes, then
compressed with each mode and scored on held-out bits per character.

The corpus is fetched once and cached; no new dependency (torch + urllib only).

Usage:
    python scripts/transformer_task.py                 # train, then compress
    python scripts/transformer_task.py --steps 400 --train-blocks 900
Writes docs/data/transformer.json (and a .js twin).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))

from real_task import CodebookLinear, QuantisedLinear, SparseLinear  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
CACHE = Path("/tmp/bat_shakespeare.txt")
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def corpus() -> str:
    if not CACHE.exists():
        with urllib.request.urlopen(URL, timeout=60) as response:
            CACHE.write_bytes(response.read())
    return CACHE.read_text(encoding="utf-8")


class CharTransformer(nn.Module):
    def __init__(self, vocab: int, width: int = 96, heads: int = 4, layers: int = 2,
                 block: int = 64) -> None:
        super().__init__()
        self.block = block
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Embedding(block, width)
        encoder = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=4 * width,
            dropout=0.0, batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder, num_layers=layers)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        positions = torch.arange(length, device=tokens.device).unsqueeze(0)
        hidden = self.token(tokens) + self.position(positions)
        mask = nn.Transformer.generate_square_subsequent_mask(length, device=tokens.device)
        hidden = self.encoder(hidden, mask=mask, is_causal=True)
        return self.head(self.norm(hidden))


def with_channel_threshold(model: nn.Module) -> nn.Module:
    """Make the ternary threshold per output channel instead of per layer.

    OneBitQuantizer already gives every output channel its own scale, but the *threshold* is
    taken against the largest normalised magnitude in the whole tensor — so a channel whose
    weights are large relative to its own mean is zeroed far more aggressively than a quiet
    channel. That is the asymmetry §5.39 was really pointing at; §5.45 measures it.
    """
    for name, child in list(model.named_children()):
        if isinstance(child, QuantisedLinear):
            child.per_channel_threshold = True
        else:
            with_channel_threshold(child)
    return model


def with_quantised_linears(model: nn.Module, kind: str, value: float) -> nn.Module:
    """Swap every nn.Linear for a wrapper that quantises its weights in the forward pass.

    Embeddings and LayerNorms are left alone: the codec stores them, but a straight-through
    estimator on a lookup table is a different (and worse understood) operation, so this test
    quantises exactly what a quantised transformer usually quantises.
    """
    if kind == "ternary":
        factory = lambda layer: type("Q", (QuantisedLinear,), {"threshold": value})  # noqa: E731
    elif kind == "codebook":
        factory = lambda layer: type("C", (CodebookLinear,),  # noqa: E731
                                     {"codebook_size": int(value)})
    else:
        factory = lambda layer: type("S", (SparseLinear,), {"sparsity": value})  # noqa: E731

    for name, child in list(model.named_children()):
        if isinstance(child, nn.Linear):
            replacement = factory(child)(child.in_features, child.out_features,
                                         bias=child.bias is not None)
            replacement.weight = child.weight
            replacement.bias = child.bias
            setattr(model, name, replacement)
        else:
            with_quantised_linears(child, kind, value)
    return model


def batch(data: torch.Tensor, block: int, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    starts = torch.randint(0, data.numel() - block - 1, (size,))
    inputs = torch.stack([data[s : s + block] for s in starts])
    targets = torch.stack([data[s + 1 : s + block + 1] for s in starts])
    return inputs, targets


def evaluate(model: nn.Module, data: torch.Tensor, block: int, batches: int = 40,
             seed: int = 0) -> float:
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    with torch.no_grad():
        for _ in range(batches):
            starts = torch.randint(0, data.numel() - block - 1, (32,), generator=generator)
            inputs = torch.stack([data[s : s + block] for s in starts])
            targets = torch.stack([data[s + 1 : s + block + 1] for s in starts])
            logits = model(inputs)
            total += float(nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)))
    return total / batches


def train(model: nn.Module, data: torch.Tensor, steps: int, block: int,
          lr: float = 1e-3, weight_decay: float = 0.01) -> None:
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    for step in range(1, steps + 1):
        inputs, targets = batch(data, block, 32)
        logits = model(inputs)
        loss = nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
        optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        if step % 100 == 0:
            print(f"  step {step}/{steps}: train loss {float(loss.detach()):.4f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--train-blocks", type=int, default=16000, help="training window in blocks")
    parser.add_argument("--qat", nargs="*", default=[], metavar="MODE",
                        help="also train with a quantiser in the loop: ternary codebook sparse")
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--tag", default="", help="write transformer<TAG>.json instead")
    parser.add_argument("--finetune", type=int, default=0, metavar="STEPS",
                        help="after the dense run, continue training with the quantiser in the "
                             "loop for this many steps (the literature's recipe, not from scratch)")
    parser.add_argument("--finetune-lr", type=float, default=3e-4)
    parser.add_argument("--channel-threshold", action="store_true",
                        help="ternary threshold per output channel rather than per layer")
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed: the weights and the data order both follow it")
    args = parser.parse_args()

    text = corpus()
    vocabulary = sorted(set(text))
    index = {c: i for i, c in enumerate(vocabulary)}
    codes = torch.tensor([index[c] for c in text], dtype=torch.long)
    split = int(codes.numel() * 0.9)
    train_data, val_data = codes[:split], codes[split:]
    print(f"corpus {codes.numel():,} chars, vocab {len(vocabulary)}")

    torch.manual_seed(args.seed)
    model = CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                            layers=args.layers)
    parameters = sum(p.numel() for p in model.parameters())
    fp32_bytes = parameters * 4
    print(f"model {parameters:,} parameters, {fp32_bytes:,} B fp32")

    started = time.perf_counter()
    train(model, train_data[: args.train_blocks * model.block], args.steps, model.block)
    print(f"trained in {time.perf_counter() - started:.0f}s")

    baseline = evaluate(model, val_data, model.block)
    print(f"baseline val loss {baseline:.4f} (bits/char {baseline / math.log(2):.4f})")

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    rows = [{
        "setting": "uncompressed",
        "archive_bytes": fp32_bytes,
        "ratio": 1.0,
        "bits_per_char": round(baseline / math.log(2), 4),
        "delta_bits": 0.0,
        "cosine": 1.0,
    }]

    settings: Dict[str, Dict[str, object]] = {
        "codebook 16": dict(mode="codebook", codebook_size=16),
        "ternary 0.2": dict(mode="ternary", threshold=0.2),
        "sparse 0.9": dict(mode="sparse", sparsity=0.9),
        "sparse 0.95": dict(mode="sparse", sparsity=0.95),
        "sparse 0.95, full stack": dict(mode="sparse", sparsity=0.95, container="deflate",
                                        code_values=True, side_dtype="fp16"),
    }
    for label, kwargs in settings.items():
        compressor = ModelCompressor(**kwargs)
        artifact = compressor.compress(state)["artifact"]
        restored = compressor.decompress(artifact)
        clone = CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                                layers=args.layers)
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        loss = evaluate(clone, val_data, model.block)
        size = ModelCompressor.artifact_bytes(artifact, kwargs.get("container", "zip"))
        cosine = float(torch.nn.functional.cosine_similarity(
            torch.cat([restored[k].float().reshape(-1) for k in state]),
            torch.cat([state[k].float().reshape(-1) for k in state]), dim=0))
        row = {
            "setting": label,
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "bits_per_char": round(loss / math.log(2), 4),
            "delta_bits": round((loss - baseline) / math.log(2), 4),
            "cosine": round(cosine, 5),
        }
        rows.append(row)
        print(f"  {label:<24} {size:>9,} B  {row['ratio']:6.2f}x  "
              f"{row['bits_per_char']:.4f} bpc  {row['delta_bits']:+.4f}  cos {row['cosine']:.5f}")

    trained: Dict[str, Dict[str, object]] = {
        "ternary": dict(kwargs=dict(mode="ternary", threshold=0.2), value=0.2),
        "codebook": dict(kwargs=dict(mode="codebook", codebook_size=16), value=16),
        "sparse": dict(kwargs=dict(mode="sparse", sparsity=0.95), value=0.95),
    }
    for mode in args.qat:
        spec = trained[mode]
        print(f"training with the {mode} quantiser in the loop")
        torch.manual_seed(args.seed)
        qat_model = with_quantised_linears(
            CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                            layers=args.layers), mode, spec["value"])
        if mode == "ternary" and args.channel_threshold:
            with_channel_threshold(qat_model)
        train(qat_model, train_data[: args.train_blocks * model.block], args.steps, model.block)
        qat_state = {k: v.detach().clone() for k, v in qat_model.state_dict().items()}
        compressor = ModelCompressor(**spec["kwargs"])
        artifact = compressor.compress(qat_state)["artifact"]
        restored = compressor.decompress(artifact)
        clone = CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                                layers=args.layers)
        clone.load_state_dict({k: v.float() for k, v in restored.items()})
        loss = evaluate(clone, val_data, model.block)
        size = ModelCompressor.artifact_bytes(artifact, "zip")
        row = {
            "setting": (f"{mode}, trained through the quantiser" if not (
                mode == "ternary" and args.channel_threshold)
                else "ternary, trained through the quantiser, channel threshold"),
            "archive_bytes": int(size),
            "ratio": round(fp32_bytes / size, 2),
            "bits_per_char": round(loss / math.log(2), 4),
            "delta_bits": round((loss - baseline) / math.log(2), 4),
            "cosine": None,
        }
        rows.append(row)
        print(f"  {row['setting']:<42} {size:>9,} B  {row['ratio']:6.2f}x  "
              f"{row['bits_per_char']:.4f} bpc  {row['delta_bits']:+.4f}")

    if args.finetune:
        for mode in ("ternary", "sparse"):
            spec = {"ternary": dict(kwargs=dict(mode="ternary", threshold=0.2), value=0.2),
                    "sparse": dict(kwargs=dict(mode="sparse", sparsity=0.95), value=0.95)}[mode]
            print(f"fine-tuning from the dense checkpoint with the {mode} quantiser "
                  f"({args.finetune} steps)")
            torch.manual_seed(1)
            warm = CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                                   layers=args.layers)
            warm.load_state_dict({k: v.clone() for k, v in state.items()})
            warm = with_quantised_linears(warm, mode, spec["value"])
            if mode == "ternary" and args.channel_threshold:
                with_channel_threshold(warm)
            train(warm, train_data[: args.train_blocks * model.block], args.finetune, model.block,
                  lr=args.finetune_lr)
            fine_state = {k: v.detach().clone() for k, v in warm.state_dict().items()}
            compressor = ModelCompressor(**spec["kwargs"])
            artifact = compressor.compress(fine_state)["artifact"]
            restored = compressor.decompress(artifact)
            clone = CharTransformer(len(vocabulary), width=args.width, heads=args.heads,
                                    layers=args.layers)
            clone.load_state_dict({k: v.float() for k, v in restored.items()})
            loss = evaluate(clone, val_data, model.block)
            size = ModelCompressor.artifact_bytes(artifact, "zip")
            row = {
                "setting": f"{mode}, fine-tuned from dense",
                "archive_bytes": int(size),
                "ratio": round(fp32_bytes / size, 2),
                "bits_per_char": round(loss / math.log(2), 4),
                "delta_bits": round((loss - baseline) / math.log(2), 4),
                "cosine": None,
            }
            rows.append(row)
            print(f"  {row['setting']:<42} {size:>9,} B  {row['ratio']:6.2f}x  "
                  f"{row['bits_per_char']:.4f} bpc  {row['delta_bits']:+.4f}")

    payload = {
        "task": f"TinyShakespeare char-level, {args.layers} layers x {args.width} wide, block 64",
        "finetune_steps": int(args.finetune),
        "parameters": int(parameters),
        "fp32_bytes": int(fp32_bytes),
        "steps": int(args.steps),
        "seed": int(args.seed),
        "baseline_bits_per_char": round(baseline / math.log(2), 4),
        "rows": rows,
    }
    name = f"transformer{args.tag}"
    (DATA / f"{name}.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / f"{name}.js").write_text("window.BAT_TRANSFORMER = " + json.dumps(payload) + ";\n")
    print(f"wrote {DATA / (name + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
