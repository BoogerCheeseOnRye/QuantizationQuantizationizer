# The Bat 🦇

Extreme model compression: **1-bit quantization + structured pruning + weight sharing + Huffman entropy coding**.

The Bat turns a PyTorch model into a self-contained `.thebat` archive, reports the **measured**
size of that archive, and decompresses it back into a usable state dict. Every number below comes
from bytes on disk, and `bat verify` checks the reconstruction against the original weights.

**The short version, in plain English.** The Bat writes a trained PyTorch model to disk as small
as it can, reads it back, and measures what the smaller file costs in accuracy:

| What you want | Setting | Archive | Cost |
|---|---|---|---|
| Almost no accuracy lost | codebook, 16 entries, trained through it | 7.47× | **−0.06 points** |
| The best balance | sparse 90%, mask trained | 20.45× | **−1.91 points** |
| The smallest usable file | sparse 95%, mask trained, all container options | **51.94×** (7,838 B) | **−2.90 points** |
| The same file, no training | sparse 95%, quantised after training | 30.28× | −79.39 points — a file, not a model |
| A transformer, 242k params | codebook 16 | 6.59× | +0.099 bits/char |
| A transformer, 1.8M params | codebook 16 | 7.52× | **+0.015 bits/char** (+1.0% perplexity) |

On a transformer only the codebook survives (§5.33); fine-tuning rescues the mask, not the level. Every
number is reproduced by a script under `scripts/`; whether the quantiser shapes the weights is the hard part.

📄 **[Paper](docs/paper.html)** — *Four-Stage Weight Compression, Measured End to End* (v3):
125 measured tables, the least-squares scale theorem, the rate floor behind the 50–200×
question, and real-task checks on an MLP and two transformers.
📐 **[Companion paper](docs/fidelity.html)** — *What Compression Fidelity Metrics Hide* (v1):
why output drift is scale-dominated and gameable, and what to report instead.
📊 **[Measurements](docs/visualize.html)** — dashboard over 30 archives, with the E200HA reference and the earlier Xeon check.
📚 **[Results in full](docs/measurements.md)** · **[Format, CLI and mechanics](docs/mechanics.md)** ·
**[Every roadmap item in full](docs/history.md)**

Pages are published from `docs/` by GitHub Actions; if the site 404s, enable Pages under
*Settings → Pages → Source: GitHub Actions*.

## What it is

```
Model (FP32 state dict)
    ↓
[Structured pruning]   → blocks of low-saliency output channels are zeroed
    ↓
[1-bit quantization]   → {-1, 0, +1} codes with one scale per output channel
    ↓                    (or) [Weight sharing] → signed k-means codebook + indices
[Entropy coding]       → canonical Huffman bitstream over the code symbols
    ↓
.thebat archive  (codes + scales/codebook + code lengths + raw 1-D tensors;
                 or 8-bit values + entropy-coded positions in sparse mode)
    ↓
[Decompress]           → state dict with the original keys, shapes and dtypes
```

The codec is **lossless with respect to the codes it stores** — re-encoding is deterministic,
save → load → decode is bitwise identical to the in-memory decode, and the analytic error
matches the decoded error exactly. The *quantization* is lossy by construction, and its
fidelity is reported as cosine, RMSE and (in the paper) output drift and task accuracy.

## Install

```bash
git clone https://github.com/BoogerCheeseOnRye/QuantizationQuantizationizer.git
cd QuantizationQuantizationizer
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install pytest            # for the test suite
pip install .                 # optional: installs the `bat` console script
```

On a small machine `./scripts/local.sh setup` does all of that in one go and `./scripts/local.sh
test` checks it: CPU-only PyTorch, two threads (the protocol the paper was measured under),
every download on the disk you choose (`--home`, remembered after `setup`; `drives` lists them), one job at a time. Docker:
`docker build -t bat-compressor . && docker run --rm bat-compressor --help`.

## Quick start

```bash
# Compress to a measured archive, and rebuild a state dict from it
python bat.py compress model.pt --threshold 0.2 --output model.thebat
python bat.py decompress model.thebat --output restored.pt

# What would my model compress to? (encodes in memory, writes nothing)
python bat.py estimate model.pt --mode codebook --codebook-size 16

# Compress -> decompress -> compare against the original weights
python bat.py verify model.pt --threshold 0.2

# Smallest archive measured: deflate + coded values + fp16 side channels (57.78x at 95%)
python bat.py compress model.pt --mode sparse --sparsity 0.95 --container deflate \
  --code-values --side-dtype fp16 --output model.thebat

# Per-layer measured sizes
python bat.py analyze model.pt --threshold 0.2
```

`compress` writes `model.thebat` plus `model_report.json` (per-layer bits, sparsity, ratio).
Full CLI, format and library reference: [docs/mechanics.md](docs/mechanics.md).

## Current numbers

| What | Ratio | Fidelity | Where |
|---|---|---|---|
| Ternary τ = 0.2 (526k MLP) | 17.11× (zip); **18.56× (deflate, shipped)** | cosine 0.933 | paper §5.5, Table 18; [control](docs/data/control_526k.json) |
| Codebook K = 16 | 7.66× | cosine 0.998 | paper §5.4 |
| Sparse 0.95, full option stack | **57.78×** | cosine 0.378 | paper §5.30, Table 28 |
| Trained GNN, packed container | 11.14× | cosine 0.72–0.95 | paper §5.15 |
| Rate floor (1 Huffman symbol/weight) | 25.33× | cosine 0.866 | paper §6 |
| MNIST classifier, codebook 16 | 7.47× | **−0.21 accuracy points** | paper §5.31, Table 29 |
| MNIST classifier, ternary τ = 0.2 | 19.74× | −21.22 accuracy points | paper §5.31, Table 29 |
| MNIST classifier, QAT: ternary τ = 0.2 / codebook 8 | 19.62× / 10.01× | −2.03 / **−0.23 points** (K = 8 is K = 16's accuracy in 25% fewer bytes) | paper §5.31, Table 29 |
| MNIST classifier, sparse 0.95 with a trained mask, full stack | **51.94×** | **93.2% accuracy** (−2.90 points) | paper §5.31, Table 29 |
| Char transformer, 242k, codebook 16 | 6.59× | +0.099 bits/char (+7.1% perplexity) | paper §5.33, Table 31 |
| Char transformer, 1.8M, codebook 16 | 7.52× | +0.015 bits/char (+1.0% perplexity) | paper §5.35, Table 33 |
| 2-bit packed ternary weights, CPU | 16× less memory | **1.17× slower** than fp32 BLAS (fp16: 67× slower) | paper §5.34, Table 32 |
| MNIST frontier, three seeds | 7.47–51.88× | codebook **−0.18 pts** (span 0.08); ternary **−5.6 to −21.2** | paper §5.36, Table 34 |
| Against the industry format at 4 bits | 7.92× (int4) vs 7.47× (codebook) | **int4 wins both**: −0.11 vs −0.23 points | paper §5.37, Table 35 |
| Stock INT8 linear layer, CPU | 3.96× on disk | **3.49× faster than fp32**, no custom code | paper §5.37 |
| Three bits: codebook vs int3 | 9.98× vs 9.04× | **codebook smaller (−0.49 pts)**, int3 better (−0.14 pts) | paper §5.38, Table 36 |
| Fine-tuning a transformer from dense | 15.88× (sparse) | mask: **5.36 bits/char**; level: 5.25, worse than rounding (4.38) | paper §5.39, Table 37 |
| 1996 coordinate triples vs the mask | 13.35× vs 42.84× | the triples cost **3.2× the bytes** at the same 95% sparsity | paper §5.40, Table 38 |
| A Norn-sized online learner | 4,766 B coded | **86.22%** at 5,000 synapses; sorting the support cuts the archive 1.93× | paper §5.41–5.42, Tables 39–40 |
| Migration, paired | -0.23 points | four supports, same data order: **a null result**; §5.41's 2.51 points withdrawn | paper §5.43, Table 42 |
| Per-channel ternary threshold, three seeds | 0.13–0.65 bits/char better | the cut was per layer, not per channel; fixing it helps on every seed and is still **0.57–0.81 bits worse than rounding** | paper §5.45, Table 44 |
| Float-free forward pass, ternary MLP | 19.56× (20,813 B) | **0 of 10,000 decisions** changed by integer arithmetic; 9 against float32 | paper §5.46, Table 45 |
| A conv net, three seeds | 6.60× | **−0.28 points** mean (span 0.33); trained ternary −1.21 is the paper's best; trained sparse costs 5.84 and the 51.94× headline does not follow | paper §5.48, Tables 47–48 |
| A conv-dominant net, three seeds | 5.19× (zip), **7.28× (deflate, now the default)**, 6.32× (K = 8) | codebook **−0.02 points** (span 0.38) on 81% kernels; the container is a bigger lever than the coder and cheaper to open; `--flat` trades 0.7% of the bytes for 4.29× faster decode — 34.7% of the archive is fixed bookkeeping | paper §5.49, Tables 49–51 |
| Lossless, four trained models, and six grids of four | 1.19–1.22× on fp32; on a grid 2.19–31.56× (ternary **1.014–1.441 bits/weight**, below the 1.585 alphabet cost; an int8 grid is worse than fp16 every time and reaches only 1.54–2.00×) | **exact** — 0.0 error, `torch.equal`, on all 24 variants | paper §5.73–5.75, §5.83–5.84, Tables 82–84, 93–94 |
| Programs in the weights (router, calculator, tool call, netlist, machine, program, interpreter, machine-with-memory, unrolled clock, self-written instruction, countdown loop) | 2.75× router, 2.98× / 6.81× tables, 3.54× tool call, 18.57× netlist, 32.81× machine, 34.50× program, 195.41× interpreter; 14–294× lossy, 1,546.90× for the unrolled clock | **163/163** routes, **129/129** sums; a 166-connection adder, an 81-row machine, a 69-row program counter and a 263-row interpreter in {−1, 0, +1} keep every answer, intermediate state, **three loaded programs** and an 8-cell **store** (a program that writes to the same memory it is fetched from) from their **ternary** archives (620 / 770 / 688 / 1,572 / 2,739 / 15,131 / 3,314 / 3,346 B); the unrolled one has its clock, latch and program image in the weights too, 2,415 rows read in one pass with all five cycles exact, the self-written one runs four different instructions from one fixed image (8 inputs each) because the operand writes the word a jump lands on, and the countdown one loops 3v clocks until its own state stops changing (1,584 clocks for 32 inputs); a 2-centroid codebook decays 8/4/2/1 states, never halts, breaks the loads 1/1/0, the store 2 answers / 1 store / 0 halts, the unrolled image 0/32 at the first clock, the written instruction 0/32, and the loop not at all — 0 of 32 inputs ever stop, so a terminating program becomes a divergent one; all nine machines are then priced together and the archive turns out to be 1.84–3.76 B **per connection**, which prices a machine only to a factor of two because the fixed cost of a small netlist and the width of a wide one dominate it; the eyeballed budget 350 + 2.0 × connections is then held out against four circuits it never saw (16-bit adder, 16-bit incrementer, 6-bit multiplier, barrel shifter) and over-predicts every one of them by 8.3–18.0% while the fitted line misses by up to 76.1%; a second held-out set reproduces the bias (−12.98% against −12.38%), and correcting the whole prediction by the measured ratio 0.876 rather than the slope centres it to −0.67%, worst 4.88%, over eight circuits; padding one circuit from 72 to 2,008 columns at fixed weights then measures the layout term directly (98 B for 28× the width) and turns the price into 398 + 1.44 × connections + 0.816 × entries/1000, within 11.5% on all seventeen circuits and 13.0% held out; an all-but-empty archive then measures the floor at 289 B, holding it there fixes the smallest circuit (+9.4%) but worsens the worst to 18.9%, and a rows term costs 18 points held out, so the fixed term stays a fit; the same nine circuits written as a plain deflated edge list are 3,390 B against the archive's 8,980 B, so the connection price is this codec's, not a floor; that edge list's own order-1 entropy is 2,022 B, so the archive is 4.4× its stream's floor and deflate leaves 1.68× on the table; the order-1 coder that collects that bound round-trips and still loses to deflate by 50.9%, so the quotable gap is 2.65× and the 4.4× is a floor nothing reached; composing LZ77 with that coder then helps by 18.7% and still loses to deflate by 22.7%, which measures the repetition (9.7–35.1% of tokens are matches) without beating a mature matcher; the nine machines read three ways then restate the arc: 978× against fp32 as archives, 2,252× as deflated edge lists, with the archive 2.3× the sparse format throughout; the edge writer is then shipped as netlist_edges.py (round-tripped exactly, sign matrices only), taking those nine machines from 29,444 B to 13,755 B and fp32 from 978× to 2,093.5×; that cheaper format then proves harder to price — a machine-fitted line is 23.3% out on nine circuits, against the codec price's 13.0% — where padding a matrix to 128× its width costs 3 B, refuting the width explanation and leaving the deflater: the archive is a 101–108 B header plus a stream whose ratio falls from 0.70 to 0.39 as it grows, so a price written in raw stream length lands within 18.15%, held out 9.98%; removing the two archives that price had already seen puts its worst at 25.38% on seven it had not, and the obvious content term is measured and rejected — the stream's own order-1 entropy is 33.74% low unfitted, 23.96% fitted and order-0 25.81%, because deflate's excess over that rate falls as matched tokens rise (r = −0.80); sorting rows so identical ones sit side by side then raises adjacent duplicates from 45 to 928 and the deflated total by 18.28%, reverse order saves 0.78% and is called deflate's asymmetry rather than a lever, and the ordering exposes a row delta the shipped decoder had never read (−1 for any odd delta, silently wrong on a matrix with gaps), fixed in the same commit; the header that §5.101 called constant is then measured field by field — 1,673 B over the sixteen archives, 55 B a file for the format string and a version that has only ever read 2 or 3, 56% of the smallest archive — and a compact 8-byte header would save 8.91%, which is budgeted and not taken because it would move every size in the five sections before it; the codec's own 289 B floor is then itemised the same way — 229 B of header, 16 of tensor, 26 of container, and the same file is 263 B packed, so the deflate container is a 9% loss exactly where §5.93's number came from (deflate wins on 6 of 11 artifacts, loses on 5, and is worth between −51 and +23 B on trained weights); the ideal sparse code of Section 6 is then stored rather than assumed — its payload meets h(p0) + (1 − p0) to within 1.5% at fourteen thresholds, but 12,872 B of scales, verbatim tensors and framing do not move with sparsity, so a packed fp32 rANS file cannot pass 163.5× while the other twenty-nine ceilings span 114.7–429.7× (zip with Huffman codes and checkpoints caps lowest at 114.7×), and 50× lands between 92.56% and 93.63% sparsity in the rANS files rather than at 91% | paper §5.76–5.82, §5.85–5.106, Tables 85–92, 95–122 |
| Prefix vs arithmetic coding | 18.36× → **20.28×** | a static rANS on the same symbol streams saves 3.9–9.5% at usable fidelity and 82% at τ = 0.95 (cosine 0.62); shipped as `--entropy rans`, archive version 3 | paper §5.47, Table 46 |

The full survey — two models, 30 archives, the comparison against int8/int4/int2/low-rank, and
the 2025–2026 literature cross-checks — is in [docs/measurements.md](docs/measurements.md).

### The claim this answers

The repository opened with a claim, quoted verbatim (first README, commit `24c5feb`):

> Compress models by **50-200x** while preserving performance. Example: A 14B parameter model
> → **~100 MB** with combined techniques.

Measured on bytes on disk, that claim is false, and the interesting part is how it is false:
the arithmetic was sound, the fidelity was not.

| What was measured | Ratio | Fidelity | Reading |
|---|---|---|---|
| Best fidelity–rate compromise (synthetic MLP) | **18.56×** (deflate; 17.11× zip) | cosine 0.933 | the honest headline |
| Highest ratio before fidelity collapses | **25.33×** | cosine 0.866 | a quarter of the claim's low end |
| Sparse-index mode, 99% of weights deleted | **71.21×** | cosine 0.172 | reaches the claim; the model is gone |
| Real trained GNN, 225 tensors | **6.09–6.69×** | cosine 0.72–0.95 | 11.14× with the packed container |
| MNIST classifier, trained mask + full stack | **51.94×** | **93.2% accuracy** | the claim, and the model is not gone |

1. **The claim needed 0.64–0.16 bits per weight.** The cheapest honest code here is about 1 bit
   per weight while every weight is a Huffman symbol, which caps the ratio near 25–30×. §5.47
   removes that tax — rANS reaches 0.68 bits/weight at τ = 0.8 — but only where cosine is 0.73.
2. **The worked example was more aggressive than the claim it illustrated.** 14B parameters in
   ~100 MB is 0.057 bits per weight, ~560× against float32, not 50–200×.
3. **Post-training, where 50× is reached, fidelity is gone.** At 97–99% sparsity the archive
   reaches 71× at cosine 0.17–0.30: that is a file, not a model. **The exception is measured
   and new (§5.31):** train the mask instead of imposing it and the same classifier archives at
   51.94× for 2.90 accuracy points. The ratio was never the problem; the training was.

So: **post-training, this compresses the weights it was tested on about 6–25×, not 50–200×.**
With the quantiser or the mask in the training loop the same model reaches 19.6× for 2.03
points, 10× for 0.23, and 51.94× for 2.90 — the last of which is the claim, answered, on a
101k-parameter model that had to be trained under the constraint. Cosine is a weight-space
number and treats damage as benign noise it is not.

### What about a Weissman score?

**11.96** for ternary at τ = 0.2 against gzip, and the number says almost nothing about this
codec: gzip cannot compress float32 mantissas (ratio 1.085), so the ratio term carries the
score, and the metric is defined for *lossless* compression while this pipeline is lossy. The
same archive scores 17.58 or 38.17 depending on which time field and which log the convention
uses, and a sparse setting that deletes 95% of the weights scores 87. The distortion-matched
`W_D` that `lossy_score.py` implements is soberer — every value below 1 — and §5.29 shows its
time term should be a *counted* number of decode steps rather than a stopwatch, because the
same archive scores 1.02, 0.88 and 0.40 on three consecutive runs otherwise.

Both scores, their ranges under different conventions, and the reason neither ranks these
codecs are in paper §5.20–5.21 and §5.29, with the data in
[`docs/data/lossy.json`](docs/data/lossy.json) and
[`docs/data/work_score.json`](docs/data/work_score.json).

## Roadmap

**Every closed item below was closed by a measurement; three came back negative and are
recorded as such.** The paragraph form, with caveats and retractions, is in [docs/history.md](docs/history.md).

| Closed | Result |
|---|---|
| Sparse-index coding | 20.57× @ 90%, 32.82× @ 95%, 71.21× @ 99%; 50× needs ~97–98% sparsity |
| Least-squares scales (`--scale ls`) | RMSE −2.21% / −18.06% at τ = 0.1 / 0.3, archive size unchanged |
| Delta patches | 100 edits in 3.4 kB against 50.9 kB to re-encode the layer; stale patches rejected |
| Recovery stage | 95% of task damage recovered at τ = 0.2 for **0 extra bytes**; full QAT did worse |
| Adaptive per-layer thresholds | 0.28–0.71% smaller but cosine −0.6–2.0%, so not the default |
| Coding the sparse value stream | 64,112 → 51,117 B zip, 46,900 → 41,887 B deflate; decode 1.3× slower |
| Synthetic accuracy benchmark | drift is scale-dominated and gameable (r = 0.65 with accuracy loss) |
| Model steering | held-out drift −39/50/60% for 4,096 bytes; beats free scale recovery by 13% |
| Deflated container | −20.15% sparse, −4.10% ternary, −0.71% codebook, −1.06% GNN |
| Real trained weights (GNN) | 6.09–6.69× — 48–57% of the archive was `torch.save` framing |
| Packed container | 266,133 → 145,536 B on the GNN, 6.09× → 11.14×, payload byte-identical |
| Faster decoding | 2.1–2.4× (4.18 → 8.93 M weights/s), bit-identical output |
| Random access | 0.05% overhead buys a 756× faster slice; off by default |
| Outer compression probe | xz 6.9% / 28–32%; PNG is worse gzip, base64 costs a third, video is lossy |
| Error-compensated quantisation (GPTQ) | drift −30% vs RTN at identical bytes, weight cosine *worse* |
| Counted score (§5.29) | every one-symbol-per-weight codec lands at gain × 1.105 |
| NCM residual codebook, and a correction | sharing is 1.8–3.2% smaller at matched fidelity; the first probe's 0.818 was an artefact |
| fp16 side channels | 64,112 → 36,422 B stacked, **57.78×**; fp16 upcast is free, the coded value stream costs +35% |
| Real task (MNIST) | codebook 16 at −0.21 points; drift ranks two codecs **backwards** by 43.6 points |
| Quantisation-aware training | ternary 0.2 at −2.03 points instead of −21.22; codebook 8 reaches K = 16's accuracy at 40,653 B instead of 54,477 |
| A trained mask | sparse 0.95 goes from 16.7% accuracy to **93.20%**, and to **51.94×** with the lossless stack — the 50× point at 2.90 points |
| A transformer | 242k and 1.8M char models: codebook 16 keeps 6.59× at +0.099 bits/char and 7.52× at +0.015 — the penalty shrinks with size. Ternary, sparse and both trained variants stay unusable |
| What a kernel would have to beat | 2-bit packing is 16× smaller and 1.17× slower than fp32 BLAS; fp16 is 67× slower; the speedup needs an ISA, not a format |
| The industry comparison | at 4 bits, plain int4 beats the codebook on size and accuracy; a stock INT8 kernel is 3.49× faster than fp32 |
| Channel thresholds | the ternary cut is per-layer, not per-channel (the scale already was); fixing it gains 0.13–0.65 bits/char over three seeds (mean 0.31), never a rescue |
| Integer inference | fixed-point multipliers reproduce the int8 model on **10,000/10,000** decisions; int8 logits alone change 32; no speedup (27× slower than fp32 BLAS) |
| Three bits | codebook wins bytes, int3 wins accuracy; a 3-bit file reaches a stock INT8 kernel after a 2.5 ms unpack — 2.67× smaller at rest, 3.6× faster in use |
| Fine-tuning from dense | the mask learns (6.53 → 5.36 bits/char, beating scratch); the level does not — ternary fine-tuned is worse than rounded |
| 1996 layouts | triples cost 3.2× the bytes of the blocked mask, and the 30× smaller archive loads *slower* — decoding is Python |
| Norn-sized learner | 5,000 online synapses reach 86.22% (85.02–86.76% over supports) for 4,766 B |
| The index bill | unsorted addresses cost 9.52 bits, sorted 2.41 (archive 1.93× smaller); the paper's own coder already sorts, at 4.26 bits a position |
| Any-Rate coded bit-plane | the half-bit step lands above the chord, and still loses to Huffman + ternary at 1.5 bits |
| The prefix-code tax | Huffman charges 1.00–1.66 bits/weight where the symbols' entropy is 0.02–1.58; rANS recovers 3.9–9.5% at usable fidelity and reaches 148× at τ = 0.95, where the model is gone |
| A conv net | codebook 16 −0.28 points mean over three seeds (span 0.33); trained ternary −1.21 at 14.92× is the best in the paper; trained sparse −5.84 at 17.31×, so the 51.94× headline does not transfer |

### Still open

1. **A fused kernel.** §5.34: 16× smaller weights, 1.17× slower. §5.46 runs it without floats
   but 27× slower than fp32 BLAS in numpy; the speed still needs an ISA.
2. **A 1B checkpoint.** The local-run protocol for Llama-3.2-1B, TinyLlama and Qwen2.5-1.5B is
   in [docs/local-models.md](docs/local-models.md); nothing has been run and no number is claimed.

## Documentation

| Page | What it contains |
|---|---|
| [`docs/index.html`](docs/index.html) | Overview with headline measurements |
| [`docs/paper.html`](docs/paper.html) | Part I: the codec, the leaky rate-distortion argument, scoring, real task |
| [`docs/fidelity.html`](docs/fidelity.html) | Part II: what fidelity metrics hide |
| [`docs/visualize.html`](docs/visualize.html) | Interactive rate–distortion, Huffman efficiency vs entropy, bit budget |
| [`docs/measurements.md`](docs/measurements.md) | Every measured table: both models, all 30 archives, comparisons, literature |
| [`docs/mechanics.md`](docs/mechanics.md) | Archive format, CLI reference, how each stage works, what the tests cover |
| [`docs/history.md`](docs/history.md) | Revision history and every roadmap item in full |
| [`docs/data/`](docs/data/) | The JSON behind every page, regenerated by `scripts/` |

`python scripts/real_task.py --qat --qat-codebook 8 16 --qat-sparse 0.9 0.95` reproduces the
task table, and `python scripts/transformer_task.py --steps 4000 --qat ternary sparse` reproduces
the transformer table in about eight minutes.

Regenerate the dataset and every figure with `python scripts/make_report.py`. The pages work
from `file://`; to serve them locally, `python -m http.server -d docs 3000`.

## Known limitations

1. **It is lossy, by default.** Ternary at τ = 0.2 reaches cosine 0.907 and costs 5.6–21.2 points on MNIST depending on the seed (§5.36); block pruning at 75% drops cosine to 0.458. `--mode lossless` is exact at 1.19–1.22× (§5.73–5.75).
2. **Ratios are 6–52× at usable fidelity, not 50–200× on every model.** 51.94× is one MNIST
   classifier with a trained mask; the same pipeline on a transformer tops out at 6.59× (§5.33).
3. **Decode is Python-bound.** ~9M weights/second after §5.18, and the loop is serial: fine for
   experiments, and §5.40 shows it costs more than reading a dense checkpoint at 100k parameters.
4. **This format buys memory, not time.** Per-channel INT8 is 3.49× faster than fp32 (§5.37) and
   §5.46 runs float-free without a speed gain; if speed is the goal, use that.
5. **Container overhead, no architecture awareness.** Framing costs small models half their archive
   (`--container packed` removes it, §5.15) and every tensor with ≥ 2 dims is encoded alike.

## Testing

`pytest tests/ -q` runs the 375 tests. The suite covers the codec, the CLI, all three
containers, every roadmap feature and the docs themselves — pages, data and tables are
cross-checked, so numbers cannot drift apart silently.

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

Contributions welcome; the open item above is the useful one.
