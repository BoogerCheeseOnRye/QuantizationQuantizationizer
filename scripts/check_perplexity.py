#!/usr/bin/env python3
"""Check scripts/perplexity.py against Hugging Face's implementation.

A developer check, not part of the test suite and not a dependency of the harness: it
needs ``transformers``, which this repository does not require. Run it after changing the
forward pass, because a wrong rotation layout or head mapping still produces a finite
perplexity — the first version of the harness rotated interleaved pairs and scored 1,596.8
where transformers scored 20.1105 on the same ids.

Both sides see the same pre-tokenised ids, the same non-overlapping windows and the same
tokens, so the only difference left is the maths. The result is written to
``docs/data/perplexity_check.json``; the check exits 1 if the two disagree by more than
0.1%.

Usage:
    python scripts/check_perplexity.py [--model HuggingFaceTB/SmolLM2-135M] [--context 1024]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from local_models import load  # noqa: E402
from perplexity import architecture, perplexity  # noqa: E402

OUT = ROOT / "docs" / "data" / "perplexity_check.json"


def reference_ppl(model, ids, context):
    """transformers' own forward over the same windows the harness uses."""
    total, count = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(ids) - 1, context):
            window = ids[start:start + context]
            logits = model(window[None]).logits[0].float()
            total += float(F.cross_entropy(logits[:-1], window[1:], reduction="sum"))
            count += int(window.numel() - 1)
    return math.exp(total / count), count


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=2048)
    args = parser.parse_args(argv)

    try:
        import transformers
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover - the check is optional
        raise SystemExit(f"transformers is needed for this check only: {exc}")

    snapshot = snapshot_download(args.model, allow_patterns=["*.json", "*.safetensors", "*.txt"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    text += "\n" + (ROOT / "docs" / "mechanics.md").read_text(encoding="utf-8")
    ids = tokenizer(text[:20000], return_tensors="pt").input_ids[0][:args.tokens]
    if int(ids.max()) >= tokenizer.vocab_size:
        raise SystemExit("token id outside the vocabulary; the tokenizer and model disagree")

    model = AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32).eval()
    hf_ppl, hf_tokens = reference_ppl(model, ids, args.context)

    config = json.loads(Path(snapshot, "config.json").read_text(encoding="utf-8"))
    state, aliases = load(Path(snapshot, "model.safetensors"))
    ours_ppl, our_tokens, seconds = perplexity(state, ids.numpy(), architecture(state, config),
                                               context=args.context, logit_block=128)
    delta = 100.0 * (ours_ppl - hf_ppl) / hf_ppl
    revision = Path(snapshot).name

    data = {
        "task": "the perplexity harness against transformers on the same token ids",
        "generated_by": "scripts/check_perplexity.py",
        "model": args.model,
        "revision": revision,
        "text": "README.md + docs/mechanics.md, first 20000 characters",
        "tokens": int(ids.numel()),
        "context": args.context,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "aliases": aliases,
        "reference_ppl": round(hf_ppl, 6),
        "harness_ppl": round(ours_ppl, 6),
        "delta_percent": round(delta, 8),
        "predicted_tokens": {"reference": hf_tokens, "harness": our_tokens},
        "harness_seconds": round(seconds, 2),
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"reference {hf_ppl:.6f}   harness {ours_ppl:.6f}   delta {delta:+.8f}%")
    print(f"wrote {OUT}")
    if abs(delta) > 0.1:
        print("FAIL: the harness disagrees with transformers")
        return 1
    print("OK: the harness matches transformers to floating point")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
