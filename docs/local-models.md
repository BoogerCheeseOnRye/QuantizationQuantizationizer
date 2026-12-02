# The 1B local checkpoints: a planned run, not a result

**Status: planned at 1B, rehearsed at 135M.** No 1B checkpoint has been through this
protocol. SmolLM2-135M has, end to end, and what that run found is in "The dress
rehearsal, run" below. The rest is the protocol for the first 1B run, so that the
measurement week starts with a fixed matrix instead of an argument. When it runs, the
numbers go into `docs/data/` and the paper, and this page is rewritten to point at them.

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
- `scripts/rehearsal.py` runs the whole tape on one checkpoint — load, encode, write the
  archive, decode, score — one container per invocation, persisting after each so a killed
  run keeps what it finished.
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

## The dress rehearsal, run

SmolLM2-135M (revision `93efa2f…`, bf16, 272 tensors, no shared storage in the file) has
been through the whole tape on the current tree: loader, codec, archive on disk, decode,
harness. It is not a 1B number. It is the run that finds the failures a 1B number would
otherwise absorb. The held-out slice is the first 2,048 ids of this repository's own README
and mechanics page, tokenised with the model's tokenizer: 2,046 predicted tokens, context
1,024, checkpoint PPL 20.110476. Recorded in
[`docs/data/small_model_rehearsal.json`](data/small_model_rehearsal.json) by
`scripts/rehearsal.py`.

| Container | Bytes | × fp32 | × bf16 file | bits/weight | Cosine | PPL | Δ PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| lossless deflate | 180,180,288 | 2.99 | 1.49 | 10.72 | 1.000000 | 20.110476 | 0 |
| ternary τ = 0.2 | 4,950,756 | 108.68 | 54.35 | 0.294 | 0.413018 | 35,902.69 | +178,427% |
| codebook K = 16 | 66,644,725 | 8.07 | 4.04 | 3.964 | 0.985606 | 2,418,847.26 | +12,027,697% |

- **Lossless is exact and free.** Bit-exact decode, cosine 1.0, and PPL unchanged to the
  last digit. The honest ratio is the second one: 2.99× against fp32, **1.49× against the
  bf16 file a user actually downloads**, because the checkpoint arrives at half the fp32
  size and the codec is charged for upcasting it. A 1B headline quoting only the fp32
  denominator doubles the saving.
- **Ternary 0.2 is gone.** Cosine 0.41, PPL 35,903. The fourth prediction holds at 135M:
  the paper's fidelity claims do not extend to ternary without quantisation-aware
  training.
- **Codebook 16 is genuine loss, and the per-tensor scale is the cause.** The decoder was
  checked against a hand-built nearest-entry assignment element by element: max difference
  0.0, so encode is inverted exactly. No tensor is anomalous — the worst is the embedding
  at cosine 0.9512 and every layer sits at 0.97–0.98 — and the collapse grows on a longer
  slice (8.16M over 8,184 tokens), so it is not slice noise. The baselines say what it is:
  int8 per-tensor scores 21.35, so the pipeline is sound; 4-bit with per-channel scales
  scores 67.04 and grouped-128 scores 33.18, while 4-bit per-tensor uniform scores 282M
  and this codebook 2.42M. The codebook has no per-channel scale — unlike the ternary path
  — so its error is 0.20–0.32 relative per tensor rather than 0.03–0.05, and thirty layers
  compound it. The correction to the first reading: this is not "4-bit is hopeless at
  135M", it is "a scale-free per-tensor codebook is not a usable 4-bit baseline".
  [`docs/data/codebook_diagnosis.json`](data/codebook_diagnosis.json),
  `scripts/diagnose_codebook.py`.
- **Cosine is not a fidelity proxy.** The codebook's whole-model cosine is 0.9856 at PPL
  2.42M; per-channel int4 has a *worse* cosine, 0.9767, at PPL 67.04. The ordering by
  weight distance is wrong in both directions, so PPL is the only gate in the matrix.
- **Cost.** Lossless encode 97 s and decode 82 s for 538 MB on this CPU; ternary 14 s and
  21 s; codebook 17 s and 24 s; one PPL pass 4.5–4.9 s. A 1B lossless pass is eight times
  the bytes, so the archive should be written once and scored from disk.
- **Tied embeddings.** SmolLM2-135M stores one copy and the file carries no `lm_head`
  tensor: 272 tensors, no aliases, and the harness ties the head itself. Llama-3.2-1B is
  still the case that exercises the alias path, two names over one storage.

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

Nothing else here is a result: the rehearsal is a 135M pipeline check, and the control is a
526k MLP. The day the machine returns, the first row written is this control on the new
hardware, and the second is the lossless run on Llama-3.2-1B.
