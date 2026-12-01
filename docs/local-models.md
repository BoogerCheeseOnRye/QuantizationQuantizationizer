# The 1B local checkpoints: a planned run, not a result

**Status: planned, not measured.** Nothing in this file is a number the repository has
observed. It is the protocol for the first run on checkpoints bigger than the 526k MLP, so
that the measurement week starts with a fixed matrix instead of an argument. When it runs,
the numbers go into `docs/data/` and the paper, and this page is rewritten to point at them.

## Why 1B and not 7B

Three things change at 1B that no smaller model in this repository can show:

1. The archive is bigger than the RAM of a small machine. A 1B checkpoint is arithmetic —
   1.24B parameters × 4 B ≈ 5 GB in fp32 — so the store-on-disk claim becomes a claim
   about a file, not a tensor.
2. The tensor count goes from 8 to roughly two hundred. Per-tensor Huffman tables, which
   are noise on a 526k MLP, are the first overhead that can matter.
3. The vocabulary embeddings become a large share of the bytes (a 128k × 2048 embedding is
   a quarter of a 1B model), and trained LLM weights are dense — the case §5.31 warned
   about, where sparse coding has nothing to find.

7B is out on arithmetic alone: 28 GB in fp32, about twice the codec's working set, against
32 GB of system memory. 3B is the practical ceiling and only as a stress case.

## Checkpoints

| Model | Format on disk | Embedding | Why it is in the set |
|---|---|---|---|
| Llama-3.2-1B | bf16 safetensors | tied | The tie is the dedupe test: one storage under two names, and a codec that counts both is wrong by a quarter of the model. Needs the HF licence accepted. |
| TinyLlama-1.1B | fp16 safetensors | untied | Plain dense Llama geometry at a small vocabulary — the clean "does the 526k ratio hold" case. |
| Qwen2.5-1.5B | bf16 safetensors | untied | GQA shapes and the largest vocabulary; the widest embedding share of the three. |

SmolLM2-1.7B is the substitute if the Llama licence is inconvenient: ungated, tied, and the
same test as the first row.

## Before any measurement

- `scripts/local_models.py` loads safetensors without the `safetensors` package, counts a
  shared storage once, upcasts floats to fp32 and leaves integer buffers alone. Its tests
  are in `tests/test_local_models.py`.
- `scripts/perplexity.py` scores held-out perplexity from pre-tokenised ids (`.npy` or a
  JSON list), with torch and numpy only, over non-overlapping context windows and with the
  logits projected in blocks so peak memory stays bounded; `--archive` scores the decoded
  archive against the checkpoint in the same pass. **Unrun** — no PPL is recorded until a
  checkpoint is pointed at it, and the ids come from the model's own tokenizer outside the
  harness. The forward is the Llama family as Hugging Face names it (RMSNorm, RoPE, GQA,
  optional q/k/v biases, SwiGLU, tied or untied head). It is checked against transformers
  5.24.1 on SmolLM2-135M: both score 20.110476 over 2,046 predicted tokens, a delta of
  7.5e-7% (`docs/data/perplexity_check.json`, written by `scripts/check_perplexity.py`).
  That check earned its keep at once — the first version rotated interleaved pairs instead
  of Llama's half-split rotation and scored 1,596.8 on the same ids.
- A control run on the 526k MLP has to reproduce the paper's known lossless and ternary
  ratios on the new machine before any 1B number is trusted.

## The matrix, per model

One deterministic archive per configuration, the same shape as §5.73–§5.84:

- lossless: zip, packed, deflate (the shipped default)
- ternary: τ = 0.1, 0.2, 0.3; mean and least-squares scale
- codebook: K = 8, 16, 64
- sparse: 0.90, 0.95, 0.97
- entropy: Huffman against rANS on the same streams; fp16 side channels on and off

Recorded for each: archive bytes, ratio against fp32 and against the shipped bf16,
bits per weight, encode and decode seconds, peak working set, and the split between
payload, Huffman tables and header. The header is expected to vanish as a share of the
file; whether the Huffman tables do is the open question.

The PPL pass runs only on the configurations that claim usable fidelity: ternary 0.2,
codebook 16, sparse 0.95, each on the same fixed slice.

## Predictions to falsify

- Lossless stays near the trained-model range. If it moves far, the loader's dedupe or
  upcast is wrong, not the codec.
- Codebook 16 and ternary 0.2 land near their MNIST-scale ratios. If materially lower, the
  per-tensor table overhead is the cause and it gets reported as such.
- Sparse 0.9 and 0.95 destroy the model. LLM weights are dense; this should reproduce
  §5.31's caveat at scale, and is a negative result worth stating.
- Ternary 0.2 is unusable without quantisation-aware training at 1B. If that holds, the
  honest headline is "lossless and codebook only", which bounds where the paper's fidelity
  claims extend.

## Devices

The target is a 32 GB DDR4 machine with a 12 GB RTX 3060 and NVMe storage. The GPU holds a
1B fp32 checkpoint with room for activations; the RAM, not the VRAM, is what rules out 3B
at full precision and 7B entirely. On WSL2 the default memory cap is half the system RAM
and has to be raised in `.wslconfig`, otherwise the encode swaps. Peak memory is measured
as the process working set, not with `/usr/bin/time -v`.

## The control, run

The 526k MLP (`test_model.pt`) has been through the loader and the codec on the current
tree. Lossless deflate lands within 3 B of the published 1,724,103 B and decodes
bit-exactly. Ternary τ = 0.2 reproduces Table 18's per-layer payload bits exactly
(227,504 / 437,816 / 218,664) at the same 21.69% sparsity. Its archive lands within 1% of
the published 123,001 B in the same zip container: that container is a `torch.save`
pickle whose storage ordering moves a percent between processes, so its byte count is the
only part of this control that is not exact. The payload bits, the sparsity and the
decode are, and the deflate container — now the shipped default — is byte-stable: it
writes 113,384 B, 18.56×, recorded in [`docs/data/control_526k.json`](data/control_526k.json)
by `scripts/control_526k.py`. `tests/test_local_models.py` holds both tolerance and
exactness, and pins the README's deflate figure to that file, so a regression cannot hide
in them.

Nothing else here is a result. The day the machine returns, the first row written is this
control on the new hardware, and the second is the lossless run on Llama-3.2-1B.
