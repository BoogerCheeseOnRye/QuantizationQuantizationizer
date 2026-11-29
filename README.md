# The Bat 🦇

Extreme model compression: **1-bit quantization + structured pruning + weight sharing + Huffman entropy coding**.

The Bat turns a PyTorch model into a self-contained `.thebat` archive, reports the
**measured** size of that archive, and decompresses it back into a usable state
dict. Every number below comes from bytes on disk, and `bat verify` checks the
reconstruction against the original weights.

📄 **[Paper](docs/paper.html)** — *Four-Stage Weight Compression, Measured End to End*
(v3): measured rate–distortion, the least-squares
scale theorem, and the rate floor behind the 50–200× question.
📐 **[Companion paper](docs/fidelity.html)** — *What Compression Fidelity Metrics Hide*
(v1): why output drift is scale-dominated and gameable, and what to report instead.
📊 **[Measurements](docs/visualize.html)** — interactive dashboard over 30
archives. Both pages are published from `docs/` by GitHub Actions; if the site
404s, enable Pages under *Settings → Pages → Source: GitHub Actions*.

## Version history

The paper is a living preprint, revised in place rather than forked, so the numbers in it
keep matching the code. Revisions add sections and leave earlier tables byte for byte
unchanged; the options behind every new section are opt-in for exactly that reason.

| Revision | What it added | Headline number |
|---|---|---|
| **v1** — codec and rate floor | End-to-end codec, analytic error model, Propositions 1–2, the 30-archive survey, the rate-floor argument, two probes of 2026 claims (§3–§7) | 25.33× at cosine 0.866 |
| **v2** — the roadmap | Real-model benchmark, packed container, per-layer thresholds (measured, not adopted), recovery stage, sparse-index coding, least-squares scales, delta patches (§5.11–§5.17) | 71.21× at cosine 0.172; 95% of task damage recovered for 0 bytes |
| **v3** — cost, scoring, fidelity | Decode speed, random access, Weissman and W<sub>D</sub> scores, the three containers, activation steering, the accuracy benchmark, value-stream coding, the scale-invariant axis; retitled (§5.18–§5.27) | 50.2× at 95% sparsity; 2.4× faster decode; drift shown gameable |

[`docs/paper.html`](docs/paper.html) carries the authoritative per-version changelog
("Changes in this version") and a `v3` stamp in its header. The archive format is
versioned separately (`version: 2` in every `.thebat`) and has not changed across any of
these revisions.

**The split.** The measurement argument now has its own paper:
[`docs/fidelity.html`](docs/fidelity.html) is *Part II* — "What Compression Fidelity
Metrics Hide" — at **v1**, reusing the same datasets and sections 5.20–5.27 of the main
paper but making a different claim. Its tables number independently from 1 and its figures
are quote-checked against `docs/data/*.json` by the test suite, so the two papers cannot
drift apart silently. Part I keeps every section it had; nothing was removed to make the
split.

Commits, if you want to see the sequence: [`c3c02ab`](https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer/commit/c3c02ab)
added the paper (v1), [`1e36f82`](https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer/commit/1e36f82)
through [`40b449c`](https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer/commit/40b449c)
are v2, and [`b79a02f`](https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer/commit/b79a02f)
onwards are v3.

## Did it deliver? The claim, and what this actually does

The repository opened with a claim. It is quoted here verbatim, because everything
below is an answer to it (first README, commit `24c5feb`):

> Compress models by **50-200x** while preserving performance. Combines cutting-edge
> techniques for aggressive redundancy elimination.
>
> Example: A 14B parameter model → **~100 MB** with combined techniques.

Measured on bytes on disk, that claim is false, and the interesting part is how it is
false: the arithmetic was sound, the fidelity was not.

| What was measured | Ratio | Cosine | Reading |
|---|---|---|---|
| Best fidelity–rate compromise (synthetic MLP) | **17.11×** | 0.933 | the honest headline |
| Highest ratio before fidelity collapses | **25.33×** | 0.866 | a quarter of the low end of the claim |
| Sparse-index mode, 99% of weights deleted | **71.21×** | 0.172 | reaches the claim; the model is gone |
| Real trained GNN, 225 tensors | **6.09–6.69×** | 0.72–0.95 | 11.14× with the packed container |

Three things worth saying plainly:

1. **The claim needed 0.64–0.16 bits per weight.** The cheapest honest code here is
   about 1 bit per weight, because every weight — zeros included — is a Huffman
   symbol. That alone caps the ratio near 25–30×.
2. **The worked example was more aggressive than the claim it illustrated.** 14B
   parameters in ~100 MB is 0.057 bits per weight, roughly 560× against float32, not
   50–200×. The two numbers never agreed with each other.
3. **Where 50× is reached, fidelity is already gone.** At 97–99% sparsity the archive
   reaches 71×, but cosine is 0.17–0.30: that is a file, not a model.

So: **this compresses the weights it was tested on about 6–25×, not 50–200×.** Cosine
is also a weight-space number; on the real network the output has already moved
further than it varies across inputs at a cosine of 0.945 (§5.14), so treat the table
as an upper bound on usefulness. Two things would close the gap, and both are
engineering rather than rhetoric: a packed container (measured: 6.09× → 11.14× on
the one real network tested) and a recovery stage that trains the decompressed model, with
the fidelity at 50× trained back rather than assumed. The rate floor is derived in
§6 of the paper; the roadmap below tracks what is done and what is not.

### What about a Weissman score?

**11.96** for the shipped ternary setting at τ = 0.2, against gzip as the reference —
and the number says almost nothing about
this codec. gzip cannot compress float32 mantissas (ratio 1.085), so the ratio term
carries the score, and the metric is defined for *lossless* compression while this
pipeline is lossy by construction. The same archive scores 17.58 or 38.17 depending on
which time field and which log the convention uses. A sparse setting that deletes 95% of
the weights scores 87. Reported because it was asked for, not as a result — the metric
that matters here is downstream error at a given size (paper §5.20, Table 17).

`python scripts/weissman.py` reproduces it.

#### The lossy analogue: W<sub>D</sub>

A ratio-only score cannot see fidelity, so `lossy_score.py` defines the distortion-matched
version:

```
W_D = G(D) · log10(T_ref + 1) / log10(T + 1),      G(D) = bytes_ref(D) / bytes
```

where `D` is the mean squared change in the model's **output** on 256 held-out inputs,
relative to the output's variance, and the reference is a grid of uniform quantisation
(1–8 bits) × magnitude pruning (0–95%) + gzip -9, scored at the cheapest grid point that
reaches the same drift. Both sides are lossy, so both pay for fidelity.

| Setting | Drift | Gain at matched drift | W_D | W (ratio-only) |
|---|---|---|---|---|
| ternary τ=0.2 | 0.364 | 1.04× | 0.82 | 12.5 |
| codebook K=16 | 0.0105 | 1.20× | 0.40 | 2.4 |
| sparse 0.95 | 1.43 | 0.15× | 0.37 | 78.3 |

The reading is much more sober than 11.96. At equal functional damage the ternary codec
is only ~4% smaller than the best prune-quantise-gzip point, and every W_D is below 1
because the decoder is about 10× slower than gzip roundtripping the raw state dict. The
sparse setting that wins the ratio-only score loses by 7× once fidelity counts — which is
exactly the trap the score exists to close (paper §5.21).

**A caveat this score needed.** That distortion axis is raw output drift, and §5.25 showed
drift is dominated by output scale. Recomputing every row on a scale-invariant axis
(§5.27) leaves the ternary and codebook scores unchanged to the second decimal, because
their outputs keep their magnitude — and moves the sparse ones by **7×**: sparse 0.95 goes
from 0.41 to **2.93**, sparse 0.90 from 0.16 to **1.10**. The pruned archive was being
charged for an error that one fitted scalar removes; a scale-only correction restored full
accuracy in §5.25. Neither axis is "the" distortion, so a W_D without its axis named is
not a comparable number.

`python scripts/lossy_score_probe.py` and `python scripts/lossy_shape_probe.py` reproduce
them.

## What it does

```
Model (FP32 state dict)
    ↓
[Structured pruning]   → whole blocks of low-saliency output channels are zeroed
    ↓
[1-bit quantization]   → {-1, 0, +1} codes with one FP32 scale per output channel
    ↓                    (or) [Weight sharing] → signed k-means codebook + indices
[Entropy coding]       → canonical Huffman bitstream over the code symbols
    ↓
.thebat archive  (codes + scales/codebook + code lengths + raw 1-D tensors;
                 or 8-bit values + entropy-coded positions in sparse mode)
    ↓
[Decompress]           → state dict with the original keys, shapes and dtypes
```

- **1-bit quantization** — ternary weights from a per-output-channel scale and a
  relative zero cut-off. Codes are `{-1, 0, +1}`, reconstructed as `code * scale`.
- **Structured pruning** — output channels are grouped into blocks, scored by L2
  norm, and the lowest-saliency blocks are zeroed as units (never all of them).
- **Weight sharing** — signed k-means (Lloyd iterations on a sample, then a
  chunked full assignment). The codebook keeps negative centroids.
- **Entropy coding** — canonical Huffman over the code alphabet. Ternary codes are
  skewed toward `0` when pruning is aggressive, so a real bitstream beats a fixed
  2-bit ternary format; code lengths are shipped inside the archive.

### What is verified, and what is lossy

The codec is **lossless with respect to the codes it stores**: re-encoding is
deterministic, save → load → decode is bitwise identical to the in-memory decode,
keys/shapes/dtypes survive, verbatim tensors are exact, and the analytic error
`Σ(w − s·q)²` matches the decoded error exactly. The *quantization* is lossy by
construction; its fidelity is reported as cosine similarity and RMSE over the
encoded tensors. `ModelCompressor.verify()` returns both
`cosine_similarity` (all tensors) and `cosine_similarity_encoded` (the honest one
— exactly stored LayerNorm/bias parameters otherwise inflate it).

## Installation

```bash
git clone https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer.git
cd QuantizationQuantizationizer
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install pytest            # for the test suite
pip install .                 # optional: installs the `bat` console script
```

CPU-only PyTorch keeps the install small:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

### Docker

```bash
docker build -t bat-compressor .
docker run --rm bat-compressor --help
```

## Quick start

```bash
# Compress to a measured archive
python bat.py compress model.pt --threshold 0.2 --output model.thebat

# Rebuild a state dict from the archive
python bat.py decompress model.thebat --output restored.pt

# Per-layer measured sizes
python bat.py analyze model.pt --threshold 0.2

# What would my model compress to? (encodes in memory, writes nothing)
python bat.py estimate model.pt --mode codebook --codebook-size 16

# Compress -> decompress -> compare against the original weights
python bat.py verify model.pt --threshold 0.2

# Sparse-index codec: 8-bit values at entropy-coded positions
python bat.py compress model.pt --mode sparse --sparsity 0.99 -o model.thebat

# Least-squares scales instead of mean |w|: same archive size, lower error
python bat.py compress model.pt --threshold 0.3 --scale ls -o model.thebat

# Apply recorded weight edits as a small delta instead of re-encoding
python bat.py patch model.thebat edits.json -o model.patched.thebat

# Packed container: one header plus raw tensor bytes (45% smaller on many-tensor models)
python bat.py compress model.pt -o model.thebat --container packed

# Smallest archive measured: deflate + coded values + fp16 side channels (57.78x at 95%)
python bat.py compress model.pt --mode sparse --sparsity 0.95 --container deflate \
  --code-values --side-dtype fp16 --output model.thebat

# Deflated container: packed, then zlib -9 (another 4% on ternary, 20% on sparse)
python bat.py compress model.pt -o model.thebat --container deflate
```

`compress` writes `model.thebat` plus `model_report.json` (per-layer bits, sparsity,
ratio). It accepts an `nn.Module` pickle, a plain state dict, or a dict wrapping
either.

### Demo

```bash
python example.py
```

```text
🦇 Test model: 526,080 params (2.01 MB FP32)
💾 Saved state dict to test_model.pt

1-bit only:
  archive:  116.6 KB
  ratio:    17.63x  (1.81 bits/weight)
  sparsity: 10.8%
  cosine:   0.9068 (encoded weights)  max|err|: 0.0346
  reloaded: test_model_ternary.thebat -> 8 tensors

1-bit + 50% block pruning:
  archive:  109.7 KB
  ratio:    18.74x  (1.71 bits/weight)
  sparsity: 55.3%
  cosine:   0.6458 (encoded weights)  max|err|: 0.0625
  reloaded: test_model_ternary_pruned.thebat -> 8 tensors

k-means weight sharing (16 entries):
  archive:  268.3 KB
  ratio:    7.66x  (4.18 bits/weight)
  sparsity: 0.0%
  cosine:   0.9980 (encoded weights)  max|err|: 0.0040
  reloaded: test_model_codebook.thebat -> 8 tensors

✅ Demo complete.
```

### Python API

```python
import torch.nn as nn
from weight_sharing import ModelCompressor

model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 10))

compressor = ModelCompressor(mode="ternary", threshold=0.2)
result = compressor.compress(model)
artifact, report = result["artifact"], result["report"]

print(f"{report['ratio']:.2f}x  ({report['bits_per_weight']:.2f} bits/weight)")
compressor.save(artifact, "model.thebat")

# Later, possibly in another process:
artifact = ModelCompressor.load("model.thebat")
state = ModelCompressor(mode=artifact["mode"]).decompress(artifact)
model.load_state_dict(state)

# Accuracy of the round trip
metrics = compressor.verify(artifact, model.state_dict())
print(metrics["cosine_similarity_encoded"], metrics["rmse_encoded"])
```

Lower-level pieces are usable on their own:

```python
from quantization import OneBitQuantizer, StructuredPruner
from weight_sharing import HuffmanCoder, CodebookGenerator

ternary, scale = OneBitQuantizer(threshold=0.1).quantize_tensor(weight)
pruned = StructuredPruner(block_size=8).prune_by_saliency(weight, prune_ratio=0.5)
codebook, indices = CodebookGenerator(codebook_size=16).fit(weight)
coder = HuffmanCoder.from_symbols(indices.reshape(-1).numpy(), 16)
data, nbits = coder.encode(indices.reshape(-1).numpy())
```

## Measured results

Generated by `python scripts/make_report.py` (30 archives, two models, every
archive decoded and checked). Fidelity is over encoded weights.

**MLP, default initialisation** — 526,080 parameters, 2.01 MB FP32:

| Configuration | Archive | Ratio | Bits/weight | Cosine | RMSE |
|---|---|---|---|---|---|
| ternary, τ = 0 | 83,065 B | **25.33×** | 1.26 | 0.8663 | 0.01425 |
| ternary, τ = 0.1 | 119,353 B | 17.63× | 1.81 | 0.9068 | 0.01229 |
| ternary, τ = 0.2 | 123,001 B | 17.11× | 1.87 | 0.9328 | 0.01132 |
| ternary, τ = 0.3 | 126,393 B | 16.65× | 1.92 | 0.9426 | 0.01160 |
| ternary, τ = 0.1, prune 75% | 97,785 B | 21.52× | 1.49 | 0.4581 | 0.02538 |
| codebook, K = 16 | 274,745 B | 7.66× | 4.18 | 0.9980 | 0.00178 |
| codebook, K = 64 | 406,457 B | 5.18× | 6.18 | 0.9999 | 0.00045 |

**MLP, trained (distillation)** — 74,256 parameters, 297 KB FP32:

| Configuration | Archive | Ratio | Bits/weight | Cosine | RMSE |
|---|---|---|---|---|---|
| ternary, τ = 0 | 18,047 B | 16.46× | 1.94 | 0.8469 | 0.02757 |
| ternary, τ = 0.2 | 22,591 B | 13.15× | 2.43 | 0.9141 | 0.02533 |
| codebook, K = 64 | 62,591 B | 4.75× | 6.74 | 0.9996 | 0.00156 |

Notes:

- Random initialisation is close to the worst case for an entropy coder; trained
  networks have more near-zero and near-duplicate weights, so measure your own
  model with `bat analyze`.
- 1-D tensors and anything below 64 elements are stored raw, and container
  overhead dominates small models (19.7% of the trained model's archive).
- Pruning buys ratio at a large fidelity cost here; codebook mode is the
  high-fidelity option, bounded by `32 / log2(K)`.

### The 50–200× claim

The original claim, the measured result and the structural reason are set out at the
top of this README, in *Did it deliver?*. In one line: coding one Huffman symbol per
weight — zeros included — costs at least **1 bit/weight**, so the ratio is bounded near
`32 / (1 + overhead)` ≈ 25–30×, and the measured maximum is 25.33×. Reaching 100× takes
roughly 95% sparsity under an *ideal* sparse-index code, a regime where the measured
cosine is about 0.5 before any retraining.

### Compared with other quantisation levels and architectures

Every row is measured by this repository on the same weights, with payload-only
accounting (`python scripts/compare.py` → [`docs/data/comparison.json`](docs/data/comparison.json)).
That makes it like-for-like: same models, same metric, same coder — unlike a table
of numbers copied from other papers, which are measured on different models.

| Scheme | Bits/weight | Ratio | Cosine (random) | Cosine (trained) |
|---|---|---|---|---|
| FP32 (baseline) | 32.11 | 1.00× | 1.0000 | 1.0000 |
| FP16 | 16.11 | 1.99× | 1.0000 | 1.0000 |
| int8 | 8.19 | 3.91× | 1.0000 | 1.0000 |
| int8 + Huffman | 8.19 | 3.90× | 1.0000 | 1.0000 |
| int4 | 4.19 | 7.64× | 0.9975 | 0.9950 |
| int4 + Huffman | 4.12 | 7.77× | 0.9975 | 0.9950 |
| int3 | 3.19 | 10.04× | 0.9870 | 0.9738 |
| int3 + Huffman | 3.02 | 10.59× | 0.9870 | 0.9738 |
| int2 | 2.19 | 14.63× | 0.9189 | 0.8033 |
| int2 + Huffman | 1.69 | 18.95× | 0.9189 | 0.8033 |
| int1 (sign) | 1.19 | 26.95× | 0.8664 | 0.8350 |
| int1 + Huffman | 1.19 | 26.95× | 0.8664 | 0.8350 |
| **ternary, τ = 0.1 + Huffman** | 1.63 | 19.68× | 0.9070 | 0.9107 |
| **codebook K = 16 + Huffman** | 3.99 | 8.02× | 0.9980 | 0.9957 |
| sparse 90% (FP16 + int32) | 4.91 | 6.52× | 0.5206 | 0.6030 |
| low-rank, r = 16 | 2.61 | 12.26× | 0.3664 | 0.5993 |

What the table actually says:

- **Entropy coding pays only where the levels are concentrated.** It takes int2 from
  14.63× to 18.95×, but changes int8 by −0.2%: eight levels over Gaussian weights are
  nearly uniform.
- **Uniform low-bit breaks on trained weights.** int2 holds 0.9189 on random weights
  and falls to 0.8033 on the trained model, because one step per channel cannot follow a
  distribution concentrated near zero. Ternary + Huffman holds 0.9070 / 0.9107.
- **At 1 bit, plain sign quantization is enough.** 26.95× at cosine 0.8664 slightly
  beats ternary at τ = 0 (25.33× at 0.8663); the threshold, not the code, is what buys
  fidelity.
- **The codebook is the one clean win.** K = 16 + Huffman beats uniform int4 on both
  ratio and fidelity (8.02× / 0.9980 against 7.64× / 0.9975).
- **A real competitor, scored the same way.** GPTQ-4bit and its round-to-nearest baseline,
  both at 128-wide groups and identical 264.6 kB, land at 0.0102 and 0.0146 output drift
  (GPTQ 30% better) and at weight cosine 0.99679 and 0.99845 (GPTQ worse) — and the lossy
  score puts GPTQ at gain 1.24 / W<sub>D</sub> 0.43 against RTN's 0.99 / 14.6, a 34× gap
  that is entirely encode time (194 ms against 4 ms). Three metrics, three winners, one
  pair of archives. Measured by `scripts/lossy_shape_probe.py`.
- **The score's time term is not a time term** (§5.29). W<sub>D</sub> divides by a wall
  clock — the same archive scored 1.02, 0.88 and 0.40 on three consecutive runs — and that
  clock covers *encode* as well as decode, which is why GPTQ lost to plain rounding by 34×.
  Counting decode steps instead (`scripts/work_probe.py`) is reproducible to the step, and
  it collapses the score into the gain: every one-symbol-per-weight codec lands at
  1.10–1.37, the ratio of the reference's 2.1M decode steps to its own 524k.
- **A borrowed codebook construction, and a correction** (§5.28, after
  [HazyResearch/ncm](https://github.com/HazyResearch/ncm)'s residual VQ tokenizer). Residual
  stages at matched index bits are fidelity-free and save only the table: 3,840 → 480 B at
  K = 256, 0.64% of that archive. One codebook shared across every encoded tensor is
  **smaller at the same fidelity** (−1.8% to −3.2% at matched K), and the two stack to
  **507,831 B against 528,128 B, 3.8% smaller**, at cosine 0.99997 against 0.99999. The
  first version of this section reported the shared codebook collapsing to cosine 0.818;
  that was the probe pooling biases and LayerNorm tensors the format stores raw and never
  indexes. Measured by `scripts/codebook_probe.py` and `scripts/shared_codebook_probe.py`.
- **The score's time term is not a time term** (§5.29). W<sub>D</sub> divides by a wall
  clock — the same archive scored 1.02, 0.88 and 0.40 on three consecutive runs — and that
  clock covers *encode* as well as decode, which is why GPTQ lost to plain rounding by 34×.
  Counting decode steps instead (`scripts/work_probe.py`) is reproducible to the step, and
  it collapses the score into the gain: every one-symbol-per-weight codec lands at
  1.10–1.37, the ratio of the reference's 2.1M decode steps to its own 524k.
- **A multiscale residual codebook does not pay here** (§5.28, after
  [HazyResearch/ncm](https://github.com/HazyResearch/ncm)'s residual VQ tokenizer).
  Two stages at matched index bits give the same cosine to five decimals and save only
  the codebook table: 1.66% of the archive at K = 256, 0.47% at K = 64, 0.10% at K = 16.
  One global codebook for the whole model — NCM's corpus-wide design — costs 0.18 cosine
  unscaled and still loses to per-tensor codebooks by 8×10⁻⁵ once each tensor is
  normalised. Measured in `scripts/codebook_probe.py`, not adopted.
- **Sparsity is not a compression ratio.** A 90% mask stored as FP16 values plus int32
  indices costs 4.91 bits/weight and reaches 6.52× — parameter-count sparsity and archive
  ratio are different quantities.

### Where this stands against 2025–2026 work

The paper is revised against the 2025–2026 literature (paper section 7). The short
version:

- **Extreme-sparsity pruning improved a lot.** ELSA, ETAPS, SEFT, RestoreLCC and BEST
  reach 90–99% sparsity with recovery training. They narrow this paper's claim rather
  than refute it: the numbers here are post-hoc, and at the ≥95% sparsity a 100×
  archive needs, the strongest published method still reports about 2.5× dense
  perplexity (BEST reports 13.48 vs 5.47 at 99%).
- **Compression order is nearly irrelevant in this pipeline.** Both orders tested at
  matched settings: |Δcos| ≤ 0.0006 on the random model, because block pruning removes
  whole output channels — the same groups the per-channel scale uses (paper §7.2).
- **Individual weight editing is not representable here.** In a ternary archive, edits
  below the channel scale (0.0221 on the random model) are stored as nothing, and any
  surviving edit costs a full layer re-encode: 50.9 kB and ~100 ms for one layer of a
  123 kB archive (paper §7.3).

Measured by `python scripts/literature_probe.py`, which writes
[`docs/data/literature.json`](docs/data/literature.json).

## Roadmap

**Status: every item that was on the list is now measured, and three of them came back
negative.** Nothing in the list below is "to be evaluated" — each is a number, a tick or
a documented refusal. What is genuinely still open is the short list at the end of this
section, all of it found by measurement rather than guessed at.

The paper named three next steps. All three are implemented and measured by
`python scripts/roadmap.py` → [`docs/data/roadmap.json`](docs/data/roadmap.json)
(paper sections 5.11–5.13):

- [x] **Sparse-index coding.** Positions are delta-encoded and Huffman-coded, values
  are 8-bit per channel. On the 526k-parameter MLP: 20.57× at 90% sparsity (cosine
  0.521), 32.82× at 95%, 44.33× at 97%, **71.21× at 99%** (cosine 0.172). The 50×
  point needs roughly 97–98% sparsity, where fidelity is already gone.
- [x] **Least-squares scales.** `--scale ls` stores `s* = (q·w)/(q·q)` instead of
  `mean |w|`. The archive size is unchanged; RMSE falls 2.21% at τ = 0.1 and 18.06% at
  τ = 0.3 on the random model, 8.03% and 17.41% on the trained one. At τ = 0 there is
  nothing to gain, exactly as Corollary 1 requires.
- [x] **Delta patches.** A patch records the intended values plus a SHA-256 of the
  base archive; applying it decodes, edits and re-encodes only the touched tensors. 100
  edits cost 3.4 kB against 50.9 kB to rewrite the layer, and a stale patch is
  rejected. The edit still snaps to the codec, so resolution is unchanged.
- [x] **Recovery stage.** `recovery.py` trains after decompression against any
  `loss_fn(state)`. Keeping the ternary codes fixed and learning only the per-channel
  scales recovers **95% of the damage** at τ = 0.2 and 0.3, and 65% at τ = 0.5, on a
  distillation task scored on held-out inputs — for **zero extra bytes**, because the
  scale count is unchanged and `replace_scales` writes them straight back into the
  archive (the decoded archive reproduces the recovered error exactly). Full
  straight-through QAT did worse (41/26/11%) and its gains vanish on re-encoding, which
  is the finding worth keeping: recovery has to know how the result will be stored.
  Weight cosine *falls* while the task recovers, which is the third time weight-space
  metrics point the wrong way (paper §5.17).
- [x] **Adaptive per-layer settings** — measured, and deliberately not the default.
  `threshold="auto"` gives each tensor its own cut-off from a grid, constrained to spend
  no more bits than the global reference, so it cannot lose per layer. Under a
  squared-error objective it saves 0.28–0.71% of the archive and cuts RMSE 0.5–2.3%, but
  it *lowers* cosine by 0.6–2.0%; pointed at cosine instead it buys ≤0.01% and costs up
  to 8.6% RMSE on the random MLP. The global threshold is already near the per-tensor
  optimum, and the search costs 45–80× the encode time (paper §5.16).
- [x] **Coding the sparse value stream.** The 8-bit codes carried 3.78 bits of entropy
  at 95% sparsity. `--code-values` Huffman-codes them with one shared table per archive:
  **64,112 → 51,117 B** (zip) and **46,900 → 41,887 B** (deflate), i.e. **50.2×** — the
  first sparse setting past 50×. Two design facts came out of it: a per-layer table makes
  small archives *bigger* (256 B each), so the table is shared and a gate leaves the
  stream raw when coding would not pay; and decode is **1.3× slower**, so the §5.23
  prediction that this would also be faster was wrong. Paper §5.26.
- [x] **Downstream accuracy, on a synthetic benchmark.** §5.25 trains a 10-class MLP to
  1.000 test accuracy and measures what compression and each correction cost. Three
  findings: raw drift is **scale-dominated** (τ = 0.2 keeps 90.5% accuracy at drift 0.950
  because its logits are 16.5× too small; 76% of the drift vanishes under optimal
  rescaling), the drift metric is **gameable** (steering fitted to it drops accuracy to
  30.4%), and the objective decides the outcome (KL steering restores 0.999). Correlation
  between drift and accuracy loss over 18 points: r = 0.65.
- [x] **Model steering.** Instead of retraining weights, add a fitted offset to a hidden
  activation. Held-out output drift falls 39% (τ = 0.2), 50% (τ = 0.3) and 60%
  (τ = 0.5) for **4,096 bytes** — 3.6% of the archive — and beats the free scale-only
  recovery by 13% relative at every threshold. Steered τ = 0.5 is better than unsteered
  τ = 0.2, so the offsets buy back more than halving the threshold costs. The textbook
  mean-difference steering vector, with no fitting, removes only 5% and loses to
  refitting scales — on this network the drift is not one direction in activation space.
  `steering.py` · paper §5.24.
- [x] **Deflated container.** Section 5.22's outer-pass finding is now a container:
  `--container deflate` is the packed stream compressed with zlib -9, verified to load
  and decode identically. **−20.15% on the sparse archive (32.82× → 44.87×)**, −4.10% on
  ternary (17.10× → 18.56×), −0.71% on codebook, −1.06% on the GNN. Deterministic, and
  patch digests are unaffected because they hash the packed stream (paper §5.23).
- [x] **Downstream accuracy on a real task.** MNIST, a trained 784→128→10 classifier
  (96.10% baseline, 101,770 parameters), compressed and evaluated with no retraining:
  **codebook 16 keeps 95.89% at 7.47×**, ternary 0.1 gives 16.77× for 3.05 points, and
  ternary 0.2 / sparse 0.9 cost 21.2 / 64.8 points. The result that matters is an inversion —
  drift ranks sparse 0.9 (0.881) as *better* than ternary 0.2 (0.945) while accuracy says
  31.3% against 74.9%, a **43.6-point disagreement** in the metric Part I ranks codecs with.
  `docs/data/real_task.json` · paper §5.31.
- [x] **Timing the option stack.** Decode, best of seven on the 526k MLP: fp16 side
  channels are free (ternary 55.2 → 55.4 ms, codebook 65.4 → 65.3 ms, sparse 9.8 → 9.9 ms).
  The coded value stream is the only option that costs — **9.8 → 13.2 ms (+35%)** — and
  sparse decoding stays **5.6× faster than ternary** because it decodes 5% of the weights.
  `docs/data/decode_options.json` · paper §5.30.
- [x] **Entropy-coding the float32 side channels.** §5.22 found 18% of the sparse archive
  uncoded; the scales, codebooks and passthrough tensors are now stored as fp16
  (`--side-dtype fp16`, opt-in, default byte-identical). Alone: **−4.9%** on ternary,
  **−9.4%** on sparse 0.95, −1.3% on codebook. Stacked with `--container deflate
  --code-values`: **64,112 → 36,422 B**, i.e. **57.78×** at 95% sparsity at cosine 0.3778
  (unchanged in the sixth decimal). `scripts/side_probe.py` · paper §5.30.
- [x] **Error-compensated quantisation as a baseline.** `scripts/competitors.py` implements
  GPTQ (4-bit, 128-wide groups, per-layer inverse-Hessian rounding) and its round-to-nearest
  baseline. At identical 264.6 kB GPTQ lowers output drift 30% (0.0146 → 0.0102) and lifts
  the reference gain from 0.99 to 1.24 — so it edges out the codebook at the same size on
  that axis (1.20) — while being *worse* by weight cosine (0.99679 vs 0.99845). The lossy
  score then ranks plain rounding 34× above GPTQ, entirely on encode time, which is what
  motivated §5.29. Paper §5.27, companion §5.1.
- [x] **An LZ stage over the coded stream** — this is what `--container deflate` is, and it
  is measured: −4.10% ternary, −20.15% sparse, −0.71% codebook, −1.06% on the GNN (§5.23).
  The order-1 residue it cannot find is now covered by the fp16 side channels above.
- [x] **Outer compression and media containers.** Asked whether gzip on top helps, and
  whether an archive can live in an image: xz over the archive saves **6.9%** (ternary),
  **4.2%** (packed ternary), **0.7–1.7%** (codebook) and **28–32%** (sparse). PNG is only
  gzip with worse framing, base64 costs a third, and a video container would corrupt the
  payload because H.264/H.265 are lossy. The diagnosis is the useful part: Huffman is
  order-0, so the coded stream still holds ~2.4%, and sparse `values` (44% compressible)
  plus float32 side channels (18–31%) are **never entropy-coded at all** — 18% of the
  sparse archive is sitting in plain sight (paper §5.22).
- [x] **Random access.** Huffman codes are not self-synchronising, so reading one
  slice meant decoding the whole tensor. `checkpoint_every=N` now records
  `(symbol index, bit offset)` pairs, and `decompress_slice(artifact, name, start,
  stop)` seeks to the nearest one: on a 4.19M-weight layer, **0.05% overhead buys a
  0.6 ms slice instead of a 455 ms full decode (756×)**. Off by default, so every
  archive measured earlier is bit-identical. Sparse layers refuse to slice, since
  they store positions rather than a dense stream (paper §5.19).
- [x] **Real trained weights.** `scripts/real_model.py` runs the codec over two
  checkpoints of a 405k-parameter trained GNN (225 tensors) from
  [mandala-gnn](https://github.com/BoogerCheeseOnRye/mandala-gnn). It reaches only
  **6.09–6.69×**, because 48–57% of the archive is `torch.save` framing at ~290 bytes
  per tensor object — visible only on a model with many small tensors. At matched
  weight RMSE, random noise moves the model's output 1.4–2.7× *less* than the ternary
  code does, so the error is structured, not benign noise.
- [x] **Packed container.** `container="packed"` writes one zlib-compressed header
  plus contiguous tensor bytes instead of a pickle of tensor objects. Measured: 266,133
  → **145,536 bytes** on the GNN above, **6.09× → 11.14×**, with the payload
  byte-identical and both containers decoding to the same weights. Saves 3.9% on the
  four-tensor MLP and 45.3–45.7% on 225 tensors (paper §5.15); opt-in, since
  `torch.save` archives stay inspectable.
- [x] **Faster decoding.** The decoder was rewriting each symbol's window with NumPy
  scalar lookups; a packed `symbo### Still open (and measured, not guessed)

1. **A ternary kernel.** Everything here decompresses to FP32 before inference, so the
   archive is a storage format, not an inference speedup. The decode path is 2.1–2.4×
   faster than it was (§5.18) and the symbols are still not usable in place.
2. **Quantisation-aware training.** §5.31 measures post-training quantisation, which is the
   hardest case for the quantiser: codebook 16 is shippable at −0.21 points but ternary 0.2
   costs 21.2. Deep Compression reached its 35–49× by retraining through the quantiser [2],
   and nothing here reproduces or refutes that — it is simply outside what this format does.
3. **A transformer.** Every accuracy number in both papers comes from a 101k-parameter MLP on
   MNIST. Perplexity on a trained transformer is the number a reader of this literature
   wants, and it is not in either paper.

5.18) and the symbols are still not usable in place.
2. **Downstream accuracy on real tasks.** §5.25 measures accuracy on a synthetic ten-class
   problem, where the corrections do restore it (1.000 → 0.905 → 1.000 with scales, 0.999
   with KL steering) and where raw drift turns out to be scale-dominated and gameable:
   fitting steering to the drift metric drops accuracy to 0.304. A trained transformer on a
   real task is still unmeasured, and everything in the companion paper says a single metric
   on one synthetic task is not enough to predict what happens there.

## Documentation

| Page | What it contains |
|---|---|
| [`docs/index.html`](docs/index.html) | Overview with headline measurements |
| [`docs/paper.html`](docs/paper.html) | Preprint v3: method, Propositions 1–2 and Corollaries 1–2, 32 measured tables from the codec to external competitors, steering, accuracy, codebook construction, reproducible scoring and the side channels, rate-floor analysis, version history, references |
| [`docs/visualize.html`](docs/visualize.html) | Interactive rate–distortion, per-layer Huffman efficiency vs entropy, bit budget, verification checks |
| [`docs/data/results.json`](docs/data/results.json) | The measured dataset every page renders |
| [`docs/data/literature.json`](docs/data/literature.json) | The 2025–2026 cross-check probes (compression order, edit representability) |
| [`docs/data/codebook.json`](docs/data/codebook.json) | Codebook constructions: residual stages, one global codebook, per-tensor scaling (§5.28) |
| [`docs/data/shared_codebook.json`](docs/data/shared_codebook.json) | Shared codebook with per-tensor and per-channel scales, against per-tensor fitting (§5.28) |
| [`docs/data/work_score.json`](docs/data/work_score.json) | The score recomputed on counted decode steps instead of a stopwatch (§5.29) |
| [`docs/data/side_channels.json`](docs/data/side_channels.json) | fp16 side channels, every container × coded-value combination (§5.30) |
| [`docs/data/decode_options.json`](docs/data/decode_options.json) | Decode time for each option in the stack (§5.30) |
| [`docs/data/real_task.json`](docs/data/real_task.json) | A trained MNIST classifier, compressed: accuracy, drop and drift per setting (§5.31) |

Regenerate the dataset and every figure:

```bash
python scripts/make_report.py
```

The pages work straight from `file://` (the data is loaded as `results.js`). To
serve them locally: `python -m http.server -d docs 3000`.

## Archive format

Archives use the extension `.thebat`, not `.bat`: on Windows `.bat` is a batch
script, so an archive with that name would be executable. The CLI refuses to write
one; reading an older `.bat` archive still works, because it is only a file.

A `.thebat` file is `torch.save` of a dict, readable with `weights_only=True`:

```python
{
  "format": "the-bat",
  "version": 2,
  "mode": "ternary" | "codebook" | "sparse",
  "config": {...},
  "tensor_order": ["fc1.weight", ...],
  "layers": {
    "fc1.weight": {
      "kind": "ternary",
      "shape": [64, 32],
      "dtype": "float32",
      "numel": 2048,
      "scale": Tensor[64],         # per-output-channel scale
      "code_lengths": Tensor[3],   # canonical Huffman lengths
      "data": Tensor[uint8],       # packed bitstream
      "nbits": 3212,               # exact number of valid bits
      "zeros": 221,
    },
    "fc1.bias": {"kind": "raw", "tensor": Tensor[64], ...},
  },
}
```

`decompress` rebuilds every tensor from the code streams and casts it back to the
stored dtype, so a bf16 checkpoint round-trips as bf16. Unknown/newer archive
versions and foreign files are rejected.

## CLI reference

| Command | Purpose |
|---|---|
| `compress MODEL [-o ARCHIVE]` | Write `.thebat` archive + JSON report |
| `decompress ARCHIVE [-o STATE.pt]` | Rebuild a state dict from an archive |
| `analyze MODEL [--limit N]` | Per-layer measured bits and ratio |
| `estimate MODEL` | Encode in memory, print the measured ratio |
| `verify MODEL` | Compress → decompress → cosine/error metrics |
| `patch ARCHIVE EDITS.json [-o OUT]` | Apply recorded weight edits as a delta sidecar |

Shared options: `--mode {ternary,codebook,sparse}`, `--threshold` (a number, or `auto`
for the per-layer search of paper §5.16), `--codebook-size`, `--block-size`,
`--prune-ratio`, `--sparsity` (sparse mode), `--scale {mean,ls}` (ternary scale rule),
`--container {zip,packed,deflate}` (archive serialisation; `load` sniffs the magic, so
all three read through the same call).

## How the pieces work

### 1-bit quantization

```
scale  = mean(|W|) per output channel, clamped to >= 1e-8
n      = W / scale
code   = sign(n), zeroed where |n| < threshold * max(|n|)
```

`threshold` is relative to the layer's largest normalized magnitude, so it behaves
the same regardless of weight scale.

The scale is not arbitrary: for a fixed ternary support, the least-squares optimal
scale is `s* = (q·w)/(q·q)`. When nothing is zeroed, `q = sign(w)` and that
expression collapses to `mean(|w|)` — the heuristic used here is exactly optimal.
It is also possible to predict fidelity in closed form for uniformly initialised
layers: cosine `√3/2` and RMSE `σ/2`. The measured values on the demo model are
0.8663 and 0.01425 against predictions of 0.8660 and 0.01426. See the paper,
Corollaries 1–2, and `analysis.py` for the code behind those checks.

### Structured pruning

Output channels are grouped into blocks of `block_size`. Each block's L2 norm is
its saliency; blocks below the `prune_ratio` quantile are zeroed as a unit. At
least one block survives, and the final partial block is handled.

### Weight sharing

Signed k-means: centroids initialized from quantiles, refined with Lloyd
iterations on a bounded sample, then every weight assigned in chunks. The codebook
is stored as FP32 and the indices are Huffman-coded.

### Recovery (optional)

Compression is lossy, so the archive is a starting point rather than a finished model.
`recovery.py` trains after decompression through a plain `loss_fn(state)` callback:

```python
from recovery import scale_recovery

state = compressor.decompress(artifact)
recovered, scales = scale_recovery(state, loss_fn, steps=200, threshold=0.2,
                                   return_scales=True)
artifact = ModelCompressor.replace_scales(artifact, scales)  # same size, better model
```

Keeping the codes fixed and learning one scale per channel is what works: it recovers
95% of the task damage at τ = 0.2 for zero extra bytes. A straight-through fine-tune is
also provided, and measured to do worse — its gains do not survive re-encoding (§5.17).

### Entropy coding

Canonical Huffman codes are built from symbol frequencies and stored as
`code_lengths`, so decoding needs no extra metadata. Symbols are packed
big-endian with an explicit `nbits`, and decoding is table-driven. Code lengths
are capped at 16 bits; if a very skewed distribution would exceed that, the
frequencies are square-rooted (flattened) and rebuilt, falling back to fixed-width
codes. Kraft equality, the `nH ≤ L < n(H+1)` bound and round-trip behaviour are
covered by tests.

## Testing

```bash
pytest tests/ -q          # 200 tests
```

Coverage includes:

- ternary alphabet, per-channel scales, threshold monotonicity, degenerate
  (all-zero, tiny, more-channels-than-block) tensors
- block pruning boundaries and the never-prune-everything guarantee
- k-means sign preservation, error decreasing with codebook size, constant and
  empty tensors
- Huffman round trips (skewed, single-symbol, padded, 16-symbol), Kraft equality,
  truncation and out-of-alphabet errors
- full archive round trip in both modes: keys, shapes, dtypes, lossless raw
  tensors, measured sizes, save/load, pruning sparsity, rejected inputs
- the analytic model: least-squares optimality, the uniform-weight closed form,
  entropy bounds, bit budgets
- every CLI command, including the measured report size matching the file on disk
- the roadmap features: sparse round trips, least-squares scales at identical
  archive size, delta patches (apply, stale rejection, save/load), and the
  generated roadmap dataset
- the real-model benchmark: byte accounting, constant container framing, and the
  matched-RMSE noise control
- both containers: packed streams decode bit-exactly in all three modes, are never
  larger than the zip form, load through the same classmethod, and reject corrupt or
  foreign files
- per-layer allocation: every layer stays within its reference bit budget and never
  scores worse under its objective, for both objectives, and "auto" round-trips
- recovery: scale fitting keeps the ternary codes, written-back scales reproduce the
  recovered weights bit-exactly at unchanged archive size, and the straight-through
  estimator passes gradients
- decoding: the fast path matches a reference decoder on four stream lengths, gives the
  same symbols for five block sizes, caches its packed table, and still raises on
  truncated streams and unassigned codes
- random access: seeked slices equal the full decode for ternary, codebook and raw
  layers, checkpoints land on symbol boundaries, the index stays under 1% of the tensor,
  and out-of-range or sparse-layer slices raise
- lossy score: code packing keeps every bit, quantiser error falls monotonically with
  width, constant tensors survive, the distortion lookup is a step over measured points,
  and the score reduces to gain × speed
- deflate container: round-trips equal to the packed artifact, is never larger than
  packed for any mode, saves and loads by magic-byte sniffing, is byte-deterministic, and
  rejects tampered or truncated streams
- scale-invariant distortion: zero shape error on identical outputs, invariance of the
  residual under any positive rescaling, never worse than raw error, a collapsed output
  falls back to raw error instead of producing NaN, and the fitted factor is reciprocal
  to the scale
- sparse value coding: default archives keep the raw stream in its original field order,
  coded layers decode identically, one table is shared per archive, a small model stays
  byte-identical when coding would cost more, all three containers round-trip, and the
  option is a no-op in other modes
- steering: activation hooks do not leak between calls, a zero offset is a no-op, the
  mean-shift vector equals the mean activation difference, a fitted offset cuts held-out
  drift by more than 10%, a custom loss changes what the fit optimises, the best
  rescaling never increases error, and fitting never touches the weights
- docs integrity: pages, assets and the generated dataset are present and
  internally consistent; paper tables are numbered in reading order and every row
  has a cell for every column

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.10–3.12, lints for
syntax errors, smoke-tests the demo/CLI, and builds the Docker image.
`.github/workflows/pages.yml` publishes `docs/`.

## Known limitations

1. **It is lossy.** Ternary quantization of the demo model reaches cosine 0.907
   (τ = 0.2) and block pruning at 75% drops it to 0.458. Recovery needs
   quantization-aware training or fine-tuning, which this repo does not do.
2. **Ratios are 5–25×, not 50–200×.** See the rate-floor discussion above and §6
   of the paper.
3. **Decode is Python-bound.** ~9M weights/second after the speedup in paper §5.18,
   and the loop is inherently serial; fine for experiments, not for a runtime.
4. **Memory savings only.** There is no ternary kernel, so decompress to FP32
   before inference.
5. **Container overhead.** Small models lose about half their archive to PyTorch
   serialization metadata — 48–57% on a 225-tensor network (paper §5.14), roughly
   290 bytes per tensor object. `--container packed` removes it (§5.15), but the
   default writer is still `torch.save` so archives stay inspectable.
6. **No architecture awareness.** Every floating-point tensor with ≥ 2 dims and
   ≥ 64 elements is encoded the same way, embeddings and conv weights included.

## Citation

```bibtex
@misc{thebat2026,
  title={Measured Rate--Distortion Limits of Combined Ternary Quantisation,
         Structured Pruning, Weight Sharing and Huffman Coding},
  author={BoogerCheeseOnRye},
  year={2026},
  orcid={0009-0003-2158-8376},
  note={https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer}
}
```

ORCID: [0009-0003-2158-8376](https://orcid.org/0009-0003-2158-8376)

## License

MIT — see [LICENSE](LICENSE).

## Contributing

Contributions welcome. The open items in the roadmap above are the useful ones;
in particular a packed container (see paper §5.14 for the measured target), a
recovery stage that attacks the structured part of the error, adaptive per-layer
settings, and any benchmark on real trained weights that reports the accuracy
delta alongside the ratio.
