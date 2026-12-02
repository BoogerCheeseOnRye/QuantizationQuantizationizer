# The Bat 🦇

The Bat turns a PyTorch state dict into one `.thebat` archive and reports the size of the
bytes it writes. It combines ternary quantisation, structured pruning, weight sharing and
Huffman coding; `bat verify` decodes the archive and checks it against the original weights.

| Goal | Setting | Ratio | Fidelity |
|---|---|---:|---|
| Almost no loss | codebook 16, trained through it | 7.47× | −0.06 points |
| Best balance | sparse 90%, trained mask | 20.45× | −1.91 points |
| Smallest usable | sparse 95%, trained mask, full stack | **51.94×** | −2.90 points |
| Transformer | codebook 16, 1.8M params | 7.52× | +0.015 bits/char |
| Conv-dominant | codebook 16, deflate | 7.28× | −0.02 points |

Every ratio is measured from bytes on disk, not estimated. The quantisation is lossy; the
archive format itself is deterministic and decodes bit-exactly.

**Read more:** [paper](docs/paper.html) (125 measured tables) ·
[fidelity paper](docs/fidelity.html) · [measurements](docs/measurements.md) ·
[dashboard](docs/visualize.html) · [format and CLI](docs/mechanics.md) ·
[history](docs/history.md).

## What it is

A model is pruned, quantised to `{−1, 0, +1}` or a signed k-means codebook, then entropy
coded:

```
FP32 state dict → pruning → ternary / codebook → Huffman → .thebat
```

Sparse mode stores only non-zeros: an entropy-coded position stream plus values. The archive
holds the codes, scales or codebook, code lengths and any raw tensors. Decompression restores
the original keys, shapes and dtypes. The codec is lossless with respect to the codes it
stores; the quantiser is where the accuracy cost enters.

## Install

```bash
git clone https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer.git
cd QuantizationQuantizationizer
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install pytest
```

On a small machine, `./scripts/local.sh setup` installs CPU-only PyTorch and remembers where
to keep downloads; `./scripts/local.sh test` runs the checks at the paper's two threads.
Docker: `docker build -t bat-compressor . && docker run --rm bat-compressor --help`.

## Quick start

```bash
# Compress, then rebuild a state dict
python bat.py compress model.pt --threshold 0.2 --output model.thebat
python bat.py decompress model.thebat --output restored.pt

# Encode in memory and report the size without writing
python bat.py estimate model.pt --mode codebook --codebook-size 16

# Compress, decompress and compare with the original weights
python bat.py verify model.pt --threshold 0.2

# Smallest measured archive: deflate, coded values, fp16 side channels
python bat.py compress model.pt --mode sparse --sparsity 0.95 --container deflate \
  --code-values --side-dtype fp16 --output model.thebat
```

`compress` also writes `model_report.json` with per-layer bits, sparsity and ratio. The full
CLI and format reference is in [docs/mechanics.md](docs/mechanics.md).

## Current numbers

| What | Ratio | Fidelity |
|---|---:|---|
| 526k MLP, ternary τ = 0.2 | 18.56× deflate / 17.11× zip | cosine 0.933 |
| 526k MLP, codebook 16 | 7.66× | cosine 0.998 |
| Sparse 0.95, full option stack | 57.78× | cosine 0.378 |
| Rate floor, one Huffman symbol per weight | 25.33× | cosine 0.866 |
| MNIST classifier, trained mask + full stack | 51.94× | 93.2% accuracy |
| Char transformer, 1.8M params, codebook 16 | 7.52× | +0.015 bits/char |
| MNIST conv net, three seeds | 6.60× | −0.28 points mean |
| Conv-dominant net, three seeds | 5.19× zip / 7.28× deflate | −0.02 points mean |
| Lossless, four trained models | 1.19–1.22× | exact |

The survey covers 30 archives from two models. The conv-dominant result, the container
comparison and the fixed-overhead measurement are paper §5.49, Tables 49–51. Full tables and
literature comparisons are in [docs/measurements.md](docs/measurements.md).

## Roadmap

Closed items are kept in [docs/history.md](docs/history.md). The ones that changed the codec:

- **Quantisation-aware training** — ternary 0.2 at −2.03 points instead of −21.22;
  codebook 8 reaches K = 16 accuracy in 25% fewer bytes.
- **Real task (MNIST)** — codebook 16 costs 0.21 points; weight-space drift ranks codecs
  backwards by 43.6 points.
- **fp16 side channels** — 64,112 → 36,422 B, **57.78×**; fp16 upcast is free, the coded
  value stream costs 35% decode time.
- **Channel thresholds** — the ternary cut is per-layer, not per-channel; fixing it gains
  0.13–0.65 bits/char but never rescues the model.
- **Container and kernel checks** — deflate removes 20.15% from sparse archives; a stock
  INT8 kernel is 3.49× faster than fp32, while 2-bit packing needs an ISA to win.

### Still open

1. **A fused kernel.** The format is 16× smaller at 2 bits, but is 1.17× slower than fp32
   BLAS; float-free inference is 27× slower. Speed needs an ISA, not another archive field.
2. **A 1B checkpoint.** The local protocol for Llama-3.2-1B, TinyLlama and Qwen2.5-1.5B is
   in [docs/local-models.md](docs/local-models.md); no 1B number is claimed yet.

## Documentation

| Page | Contents |
|---|---|
| [docs/index.html](docs/index.html) | Overview and headline measurements |
| [docs/paper.html](docs/paper.html) | The codec, rate floor and real-task checks |
| [docs/fidelity.html](docs/fidelity.html) | What fidelity metrics hide |
| [docs/visualize.html](docs/visualize.html) | Interactive measurements dashboard |
| [docs/measurements.md](docs/measurements.md) | Every measured table |
| [docs/mechanics.md](docs/mechanics.md) | Archive format, CLI and test coverage |
| [docs/history.md](docs/history.md) | Revision history and full roadmap |
| [docs/data/](docs/data/) | JSON behind every page |

Regenerate the data and figures with `python scripts/make_report.py`. The pages work from
`file://`; to serve them locally, `python -m http.server -d docs 3000`.

## Testing

`pytest tests/ -q` runs the 375 tests. The suite covers the codec, CLI, all containers and
the docs themselves, so measured numbers cannot drift silently.

## Known limitations

1. **Lossy by default.** Ternary at τ = 0.2 costs 5.6–21.2 MNIST points depending on the
   seed; `--mode lossless` is exact at 1.19–1.22×.
2. **Not 50–200× everywhere.** The 51.94× point is one MNIST classifier with a trained mask;
   a transformer tops out near 6.6–7.5×, and post-training sparse ratios that high are files,
   not models.
3. **Decode is Python-bound.** Roughly 9M weights/second; fine for experiments, slower than
   reading a dense checkpoint at small sizes.
4. **Container overhead is real.** Framing costs small models up to half their archive;
   `--container packed` or `deflate` removes much of it.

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

MIT — see [LICENSE](LICENSE).
