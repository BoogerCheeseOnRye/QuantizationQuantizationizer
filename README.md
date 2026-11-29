# The Bat 🦇

Extreme model compression: **1-bit quantization + structured pruning + weight sharing + Huffman entropy coding**.

The Bat turns a PyTorch model into a self-contained `.bat` archive, reports the
**measured** size of that archive, and can decompress it back into a usable
state dict. It is not a size estimator: every number below comes from bytes on
disk, and `bat verify` checks the reconstruction against the original weights.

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
.bat archive  (codes + scales/codebook + code lengths + raw 1-D tensors)
    ↓
[Decompress]           → state dict with the original keys, shapes and dtypes
```

Four techniques, implemented end to end:

- **1-bit quantization** — ternary weights from a per-output-channel scale and a
  relative zero cut-off. Codes are `{-1, 0, +1}`, reconstructed as
  `code * scale`.
- **Structured pruning** — output channels are grouped into blocks, scored by L2
  norm, and the lowest-saliency blocks are zeroed as units (never all of them).
- **Weight sharing** — signed k-means (Lloyd iterations on a sample, then a
  chunked full assignment). The codebook keeps negative centroids.
- **Entropy coding** — canonical Huffman over the code alphabet. Ternary codes
  are heavily skewed toward `0`, so a real bitstream beats the fixed 2 bits a
  naive ternary format needs. Code lengths are sent in the archive.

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

### Docker Compose

```bash
# Place your model in ./models/model.pt
docker compose up
# Output: ./output/compressed.bat + ./output/compressed_report.json
```

## Quick start

### Command line

```bash
# Compress to a measured archive
python bat.py compress model.pt --threshold 0.1 --output model.bat

# Rebuild a state dict from the archive
python bat.py decompress model.bat --output restored.pt

# Per-layer measured sizes
python bat.py analyze model.pt --threshold 0.1

# What would my model compress to? (encodes in memory, writes nothing)
python bat.py estimate model.pt --mode codebook --codebook-size 16

# Compress -> decompress -> compare against the original weights
python bat.py verify model.pt
```

`compress` writes `model.bat` plus `model_report.json` (per-layer bits,
sparsity, ratio). Accepts an `nn.Module` pickle, a plain state dict, or a dict
wrapping either.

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
  cosine:   0.9417  max|err|: 0.0346
  reloaded: test_model_ternary.bat -> 8 tensors

1-bit + 50% block pruning:
  archive:  109.7 KB
  ratio:    18.74x  (1.71 bits/weight)
  sparsity: 55.3%
  cosine:   0.7968  max|err|: 0.0625
  reloaded: test_model_ternary_pruned.bat -> 8 tensors

k-means weight sharing (16 entries):
  archive:  268.3 KB
  ratio:    7.66x  (4.18 bits/weight)
  sparsity: 0.0%
  cosine:   0.9988  max|err|: 0.0040
  reloaded: test_model_codebook.bat -> 8 tensors

✅ Demo complete.
```

### Python API

```python
import torch
import torch.nn as nn
from weight_sharing import ModelCompressor

model = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 10))

compressor = ModelCompressor(mode="ternary", threshold=0.1)
result = compressor.compress(model)
artifact, report = result["artifact"], result["report"]

print(f"{report['ratio']:.2f}x  ({report['bits_per_weight']:.2f} bits/weight)")
compressor.save(artifact, "model.bat")

# Later, possibly in another process:
artifact = ModelCompressor.load("model.bat")
state = ModelCompressor(mode=artifact["mode"]).decompress(artifact)
model.load_state_dict(state)

# Accuracy of the round trip
print(compressor.verify(artifact, model.state_dict()))
```

The lower-level pieces are usable on their own:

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

From `python example.py` on a randomly-initialised 526k-parameter MLP
(`256 → 512 → 512 → 256`, FP32 = 2.01 MB):

| Configuration | Archive | Ratio | Bits/weight | Sparsity | Cosine |
|---|---|---|---|---|---|
| 1-bit (threshold 0.1) | 116.6 KB | 17.63x | 1.81 | 10.8% | 0.9417 |
| 1-bit + 50% block pruning | 109.7 KB | 18.74x | 1.71 | 55.3% | 0.7968 |
| Codebook, 16 entries | 268.3 KB | 7.66x | 4.18 | — | 0.9988 |

Notes on these numbers:

- They are for random weights, which are close to the worst case for an entropy
  coder. Trained networks have more near-zero and near-duplicate weights, so
  `bits/weight` usually drops; measure your own model with `bat analyze`.
- 1-D tensors (biases, LayerNorm) and tensors below 64 elements are stored raw,
  so small models lose ratio to fixed overhead.
- Pruning buys ratio and speed headroom at a real accuracy cost. On the demo it
  is the difference between cosine 0.94 and 0.80.
- Codebook mode is the high-fidelity option: 16 entries cost 4 bits/weight, but
  reconstruct almost exactly. Its ratio is bounded by `32 / log2(K)`.

### Honest comparison to the original pitch

The first version of this README claimed 50–200x and "a 14B model → ~100 MB".
That required the quantization, pruning, sharing and entropy stages to compound,
which they do not: quantization already forces ≥ 1 bit/weight, and the entropy
coder can only approach the entropy of the *code* stream, not below it. This
implementation measures **7–20x** on the demo model. Reaching ~100x needs
roughly 0.3 bits/weight, i.e. sub-1-bit methods (mixed-precision, heavily pruned
+ retrained sparse models, or distillation), which this repository does not
implement.

## Archive format

A `.bat` file is `torch.save` of a dict (readable with `weights_only=True`):

```python
{
  "format": "the-bat",
  "version": 2,
  "mode": "ternary" | "codebook",
  "config": {...},                 # options used to build it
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
      "zeros": 221,                # sparsity bookkeeping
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
| `compress MODEL [-o ARCHIVE]` | Write `.bat` archive + JSON report |
| `decompress ARCHIVE [-o STATE.pt]` | Rebuild a state dict from an archive |
| `analyze MODEL [--limit N]` | Per-layer measured bits and ratio |
| `estimate MODEL` | Encode in memory, print the measured ratio |
| `verify MODEL` | Compress → decompress → cosine/error metrics |

Shared options: `--mode {ternary,codebook}`, `--threshold`,
`--codebook-size`, `--block-size`, `--prune-ratio`.

## How the pieces work

### 1-bit quantization

```
scale  = mean(|W|) per output channel, clamped to >= 1e-8
n      = W / scale
code   = sign(n), zeroed where |n| < threshold * max(|n|)
```

`threshold` is relative to the layer's largest normalized magnitude, not to 1.0,
so it behaves the same regardless of weight scale. `dequantize` is
`code * scale`.

### Structured pruning

Output channels are grouped into blocks of `block_size`. Each block's L2 norm is
its saliency; blocks below the `prune_ratio` quantile are zeroed as a unit. At
least one block always survives, and the final partial block is handled. Pruned
blocks become ternary zeros, which the Huffman coder then encodes almost for
free.

### Weight sharing

Signed k-means: centroids are initialised from quantiles of the weights,
refined with Lloyd iterations on a bounded sample, then every weight is assigned
to its nearest centroid in chunks (so memory stays bounded for large layers).
The codebook is stored as FP32 (`16 * K` bits per layer) and the indices are
Huffman-coded.

### Entropy coding

Canonical Huffman codes are built from symbol frequencies and stored as
`code_lengths`, so decoding needs no extra metadata. Symbols are packed
big-endian with an explicit `nbits`, and decoding is table-driven with a
`2^max_length` lookup. Code lengths are capped at 16 bits; if a very skewed
distribution would exceed that, the frequencies are square-rooted (flattened)
and rebuilt, falling back to fixed-width codes. Kraft equality and round-trip
behaviour are covered by tests.

## Testing

```bash
pytest tests/ -v
```

55 tests cover:

- ternary alphabet, per-channel scales, threshold monotonicity, degenerate
  (all-zero, tiny, more-channels-than-block) tensors
- block pruning boundaries and the "never prune everything" guarantee
- k-means sign preservation, error decreasing with codebook size, constant and
  empty tensors
- Huffman round trips (skewed, single-symbol, padded, 16-symbol), Kraft
  equality, truncation and out-of-alphabet errors
- full archive round trip: keys, shapes, dtypes, lossless raw tensors, measured
  sizes, save/load, both modes, pruning sparsity, rejected inputs
- every CLI command, including the measured report size matching the file on
  disk

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.10–3.12, lints for
syntax errors, smoke-tests the demo/CLI, and builds the Docker image.

## Known limitations

1. **It is lossy.** Ternary quantization of untrained weights lands at cosine
   ~0.94; pruning pushes it to ~0.80. Expect accuracy loss unless you add
   quantization-aware training or fine-tune after compression. Nothing here
   retrains.
2. **Ratios are 7–20x, not 50–200x.** See the comparison above.
3. **Decompression is Python-loop bound.** The Huffman decoder walks the symbol
   stream one symbol at a time; expect roughly 10⁵–10⁶ weights/second. Encoding
   is vectorised. For multi-billion-parameter models, compress per-layer in
   separate processes.
4. **Memory savings only, no inference speedup.** There is no ternary kernel;
   decompress to FP32 before running the model.
5. **Codebook ratios are shallow.** `K` entries cost `log2(K)` bits/weight, so a
   256-entry codebook is only ~4x before entropy coding.
6. **No architecture awareness.** Every floating-point tensor with ≥ 2 dims and
   ≥ 64 elements is encoded the same way; embeddings and conv weights included.

## Roadmap

- [x] Real archive format with measured sizes
- [x] `decompress` / `verify` CLI and round-trip tests
- [x] Signed k-means and canonical Huffman coding
- [ ] Quantization-aware training (QAT) recipe
- [ ] Run-length coding for the zero symbol
- [ ] Vectorised decoder (numpy C loop or numba)
- [ ] Per-layer adaptive thresholds and mixed precision
- [ ] ONNX export and ternary inference kernels

## Citation

If you use this repository, cite the underlying techniques:

```bibtex
@misc{thebat2026,
  title={The Bat: 1-bit quantization, structured pruning, weight sharing and entropy coding},
  year={2026},
  note={https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer}
}
```

## License

MIT — see [LICENSE](LICENSE).

## Contributing

Contributions welcome: better saliency metrics, faster decoding, adaptive
per-layer settings, and benchmark results on real trained models (with the
accuracy delta reported alongside any ratio).
