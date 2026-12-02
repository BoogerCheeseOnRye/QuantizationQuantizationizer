# Revision history, and every roadmap item in full

The paper is a living preprint, revised in place rather than forked, so the numbers in it
keep matching the code. This page keeps the full record: the per-revision table, the commit
sequence, and the long form of every roadmap item with the numbers it was closed on.

The top-level [README](../README.md) carries the short version — what the project is, how to
use it, headline numbers, and what is still open.

## Revision history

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
versioned separately: a Huffman archive is `version: 2` and keeps its bytes, and
`--entropy rans` writes `version: 3` (§5.47), which a version-2 reader refuses rather than
mis-decodes.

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


## Roadmap, in full

Every item below was closed by a measurement, not by a decision. Three of them came back
negative and are recorded as such; the top-level README compresses this list to one line each
and keeps only the open items.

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
- **Two scores** — §5.20 and §5.21. The Weissman score for ternary τ = 0.2 against gzip is
  **11.96**, and it says almost nothing about this codec: gzip cannot compress float32
  mantissas (ratio 1.085), so the ratio term carries the score; the same archive scores
  17.58 or 38.17 under other time-field conventions, and a sparse setting that deletes 95%
  of the weights scores 87. The distortion-matched W<sub>D</sub> is soberer — every value
  below 1 — and §5.29 later replaces its stopwatch with a counted number of decode steps.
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
  scalar lookups; a packed `symbol << 5 | length` table, Python-list lookups, `uint16`
  windows and block-wise conversion made it **2.1–2.4×** faster — 4.18 → 8.93M
  weights/s on the GNN archive (89.2 → 41.7 ms to decode 372,513 symbols), and 3.74 →
  8.66M/s on a 4.2M-weight layer. Output is asserted bit-identical to the old decoder.
  What remains is interpreter dispatch, and it cannot be vectorised: the length of the
  code just read decides where the next one starts. There is still no ternary kernel,
  so the archive must be expanded to float32 before inference — this is decode, not
  inference.

- [x] **Quantisation-aware training.** `scripts/real_task.py --qat` trains the MNIST model
  with the quantiser in the forward pass (straight-through at τ = 0.2). The archive is
  20,749 B, 19.62×, and test accuracy is 94.07% — **2.03 points** below the uncompressed
  baseline instead of the 21.22 that post-training quantisation costs at the same setting.
  Drift is exactly zero, because the trained weights are already the codes the codec stores,
  so the format costs nothing at all. The same run covers codebook mode: with eight centroids
  in the loop, K = 8 reaches 95.87% — post-training K = 16's accuracy — in 40,653 B instead of
  54,477, a quarter fewer bytes at the same task performance, and K = 16 with QAT lands at
  96.04%, within a tenth of a point of uncompressed. Sparse mode goes further because it had
  further to fall: 16.7% post-training becomes **93.20%** with the survivor set learned, 31.63×
  for the archive and **51.94× at 7,838 B** with the deflate container, coded values and fp16
  side channels stacked — the 50× point, on a real task, for 2.90 accuracy points. Paper §5.31
  and, for what that does to the ceiling argument, §6.

- **A coded bit-plane** — §5.32. Any-Rate's half-bit step lands above the chord between
  integer rates, and at **1.54 bits** it loses to this codec's ternary at 1.59 bits by
  **0.09 cosine** — measured, priced and not adopted.
- **A transformer, and the frontier that did not transfer** — §5.33, Table 31. TinyShakespeare,
  2 layers × 96 wide, 242,496 parameters, 4,000 steps on CPU: baseline 2.4445 bits/char. Codebook
  16 keeps **6.59× at +0.099 bits/char** (+7.1% perplexity); ternary 0.2 reaches 4.38 bits/char,
  sparse 0.95 reaches 6.53 — worse than the 4.78-bit unigram — and 32.63× with the full stack.
  Both trained arms fail: the ternary quantiser in the loop is *worse* than rounding (5.32 versus
  4.38 bits/char), so the §5.31 finding inverts here, and the paper says so instead of burying it.

- **What a kernel would have to beat** — §5.34, Table 32. 256×1024 by 1024×768, one thread, best
  of forty. fp32 BLAS 3.73 ms (108 GFLOP/s); 2-bit packed weights are **16× smaller** and
  **1.17× slower** (4.37 ms), because the unpack is 0.555 ms and the arithmetic is still fp32;
  fp16 is 67× slower (the CPU emulates it); unaccelerated int8 is 1.82× slower. The speedup needs
  an instruction, not a format.
- **A transformer at 7.5× the size** — §5.35, Table 33. 1,817,088 parameters, 16 minutes of CPU,
  2.2776 bits/char held out. Codebook 16 costs **0.0149 bits/char** (+1.0% perplexity) for 7.52×,
  against 0.0992 at 242k — the penalty shrinks with width, as weight sharing should. Ternary
  reaches 4.08 bits/char (finally under the 4.78 unigram, still 1.8 bits worse than dense); sparse
  0.95 keeps 27.57×, and 40.13× with the lossless stack, at 5.58 bits/char. Bigger did not make
  sparsity viable; it only made the archive look better.
- **JetDiffusion and TurboDiffusion** — §7. The 50–200× in the wild is a speed ratio bought by
  fused kernels and distillation (273× end-to-end on Wan2.1-14B, 100–200× respectively), not a
  storage ratio; §5.34 is why the two are not comparable.

- **Three seeds** — §5.36, Table 34. Seeds 0, 1, 2, 51 seconds of CPU. Codebook 16: −0.18 points
  mean, 0.08-point span. Trained ternary: −2.34 mean, 0.69 span, better than rounding on every seed
  by ≥2.9 points. Post-training ternary: **−5.61 to −21.22**, so §5.31's single-seed number was the
  worst of three and the honest claim is a range. Sparse 0.95 trained + stack: 51.88× mean, −3.03
  points, worst seed −3.33 — the 51.94× headline is one draw from a 0.3-point band.
- **Shifter Quantization and SELFWRITE** — §7, references [31], [32]. Shifter makes 2-bit weights
  fast by changing the format until an existing INT4 kernel accepts them (2.71–3.77× llama.cpp Q2_K
  prefill, 6.6–7.8% lower KL), which is the alternative to writing a kernel; SELFWRITE writes
  low-rank weight edits as programs with no gradients, which §5.27 says this codec cannot represent
  at 0.19 bits per weight.

- **The industry format at the same four bits** — §5.37, Table 35. On the §5.31 classifier, plain
  per-tensor int4 stores 51,376 B against the codebook's 54,477 and holds 95.96% against 95.84%:
  smaller *and* less damaging. Groupwise int4 (7.05×) and per-channel int8 (3.96×, −0.01) follow.
  The codebook's case is below 4 bits, where no stock integer format has levels to spare. And the
  cosine column ranks them backwards — codebook 0.99057 against int4's 0.95756 — while accuracy
  goes the other way, which is Part II's argument landing in the middle of Part I.

- **Three bits, where the codebook was supposed to win** — §5.38, Table 36. Codebook 8: 40,781 B
  (9.98×, 3.21 bits/weight) at −0.49 points. Groupwise int3, group 32: 45,016 B (9.04×, 3.54
  bits/weight — the 0.5-bit scale tax) at −0.14. So below four bits the codebook wins bytes and
  loses accuracy, and cosine ranks them backwards yet again (0.98108 for int3, 0.97602 for the
  codebook). A 3-bit stream packs 2.67× smaller than int8 and unpacks in 2.52 ms per layer; the stock
  INT8 layer then runs 3.60× faster than fp32, amortised by the fourth inference.

- **Fine-tuning from a dense checkpoint** — §5.39, Table 37. 1,500 and 4,000 constrained steps from
  the dense transformer. Sparse 0.95 fine-tuned 1,500 reaches 5.3579 bits/char against 6.5342 for
  rounding and 5.6859 from scratch — the first case here where fine-tuning beats both — but 4,000
  steps makes it worse (5.7867) because the mask churns. Ternary does not move: 5.2764 (1,500) and
  5.2471 (4,000), both worse than simply rounding (4.3774). Neither of §5.33's explanations survives
  as stated: the mask is learnable, the level is not, and the suspect is the per-tensor scale.

- **Two 1996 layouts** — §5.40, Table 38. Creatures' (sender, receiver, strength) triples at 5%
  density cost 30,492 B on an MNIST MLP where the blocked mask costs 13,509 B and deflate 9,503 B —
  3.2× in bytes, all of it the 48-bit index and the missing entropy coder. A Norn's 5,000 synapses
  are 4.9% of this model's connections. And the loading half of the 1996 story does not transfer:
  from process start to first prediction the 30× smaller archive is 82 ms *slower* (1,564 vs
  1,482 ms), with torch import 1,468 ms of it and load-to-weights 18.3 ms packed against 13.7 ms
  dense. The archive buys disk and memory, not latency.

- **Per-channel ternary thresholds** — §5.45, Table 44. The suspect §5.39 named was wrong in detail:
  <code>OneBitQuantizer</code> already scales per output channel, but the zeroing *threshold* is taken
  against the whole layer's maximum. Setting it per channel takes the trained ternary transformer
  from 5.3166 to 5.1847 bits/char (0.132 better, archive
  76,362 → 75,210 B) and it is still 0.81 bits worse than
  rounding, so the level constraint is not a threshold artefact. Seeds 1 and 2 keep the direction
  but not the size: 5.5293 → 4.8769 (0.65 bits) and 5.1037 → 4.9669 (0.14), mean 0.31, and still
  0.57–0.81 bits worse than rounding on every seed. The section's old "a fifth of the gap" was seed
  0's 14%; the share is 14–51%, so it now reports a range and a mean.

- **A Norn-sized learner** — §5.41, Table 39. The 1996 brain rebuilt at second hand: 5,000
  (input, class, strength) triples, an online perceptron update, and Grand's atrophy-and-migration
  cycle every epoch. On MNIST one support reaches 86.22% (coded 9,210 B)
  against 87.30% for a dense perceptron at 31,360 B. The claim that
  migration added 2.51 points did not survive §5.43 and is withdrawn there.
- **Sorting the support** — §5.42, Table 40. The wiring claim was a layout artefact. Sorting each
  class's support by input address and Huffman-coding the gaps takes the address from
  9.52 to 2.41 bits per synapse at 5,000 and to
  1.39 at 20,000, cutting the archive from 9,210 to
  4,766 B (1.93×) and from 37,217 to
  16,623 B (2.24×). §5.41's paragraph is corrected in place.
- **Three seeds and a paired ablation** — §5.43, Tables 41–42. The Norn over three supports:
  5,000 synapses 85.02–86.76% (spread
  1.74), 20,000 85.00–87.82%
  (spread 2.82); both means sit below the dense perceptron, so §5.41's claim that
  20,000 passed dense was one lucky support. Migration, paired on support and data order over four
  supports, is -0.23 points with 1 of 4 positive — a null
  result, and the 2.51 points are withdrawn.
- **A float-free forward pass** — §5.46, Table 45. §5.34's kernel item has a second route: the
  weights are already integers, so fold the weight scale, activation scale and bias into a Q20
  multiplier and an integer offset, accumulate in int32, and shift. On the ternary-QAT
  classifier (20,813 B, 19.56×) this reproduces the int8-activation model on all 10,000
  decisions, and at Q30 every one of the 100,000 logits is bit-identical; Q12 changed 8
  decisions and Q16 one. The 9 decisions between that model and float32 are the int8 grid,
  not the arithmetic, and rounding the output to int8 instead of Q16 changes 32 more by
  itself. It is not faster: 514.8 ms against 19.3 ms for fp32 BLAS over 10,000 images.

- **A conv net** — §5.48, Table 47. The frontier meets a geometry it was not tuned for: 8 and 16
  channels of 3×3, 52,138 parameters, 98.12% after three epochs. Codebook 16 keeps 97.77% at
  6.59× (−0.35 points) and K = 8 keeps 97.43% at 8.67×; post-training ternary 0.2 keeps 73.20%
  (−24.92) at 15.17× where the MLP kept 74.88% at 19.74×. The trained ternary arm is the best in
  the paper — −1.21 points at 14.92× over three seeds — and the sparse headline does not follow:
  trained 0.95 reaches 92.42% mean at 17.31× (−5.84, span 3.16), and the post-training full stack
  is 38.51× at 11.00%, a file. The first seed's −7.93 was the worst of three, the same trap §5.36
  documented, and the section now quotes the mean and the range. The mechanism is per-tensor
  overhead: under K = 16 conv1's 72 weights cost 12.889 bits each against fc1's 3.901, because a
  16-entry fp32 codebook is 7.1 bits/weight at 72 weights before the first index; pooling the four
  tables could save at most 176 B, 0.56% of the archive, so that stays a reference to §5.28.

- **The same seeds on a slower CPU** — §5.48. All three seeds repeated on an ASUS E200HA
  (Atom x5-Z8350, two threads, the same torch): the mean curve is within 2.40 points of the
  reference on every arm — codebook 16 by 0.07, trained ternary by 0.48, trained sparse by
  0.84 — and the biggest move, post-training ternary at τ = 0.1, sits inside that arm's own
  spread on either machine (16.56 against 18.07). Post-training 0.95 still keeps 8.54% —
  chance, as here — so the sparse negative is a property of the method while the digits are a
  property of the CPU. The recorded 212 s was also wrong: the runner log says the 11/29 seed-0
  run took 2,168 s, against 712 and 703 s for seeds 1 and 2, so run time is a property of the
  session. That run is now the reference: `docs/data/conv_task_means.json`.

- **A conv-dominant model** — §5.49, Tables 49–50. Kernels at 81.18% of the weights
  instead of 2.39%: the codebook transfers and costs almost nothing (−0.02 mean, span 0.38
  at 5.19×), trained ternary holds at −1.62 and 8.96×, and sparse is still chance after
  training (12.88% kept at 27.62×). The ratio nevertheless falls to 6.16 bits/weight against
  §5.48's 4.86, and the measurement says why: the payloads are 3.94 and 4.03 bits/weight while
  5,996 B and 6,140 B of each archive sit outside them. zip is `torch.save`, so that cost is
  per tensor, not per weight — 18.9% of a 52k archive, 34.7% of a 23k one, 58.6% of its
  ternary. Packed, codebook 8 is 9.76× for −0.18 points. The prediction that kernels would
  make §5.28's shared codebook matter is wrong: pooling the four tables saves 176 B, 0.99%,
  against 6,140 B of container.
- **The container, shipped** — §5.49, Table 51. The same frontier at three seeds in all
  three containers: codebook 16 5.19× → 7.28×, codebook 8 6.32× → 9.75×, trained ternary
  8.96× → 18.38×, at identical weights and accuracy. On this model the container is a bigger
  lever than K = 16 versus K = 8. Two caveats measured rather than assumed: deflate is 26 bytes
  larger than packed for codebook mode here, which makes §5.15's "never larger than packed"
  too strong, and deflate's inflate pass at load is unmeasured. The CLI now defaults to
  `deflate`; the paper's tables stay on zip.
- **The inflate pass priced** — §5.49, Table 51. Opening the conv-dominant codebook-16
  archive costs 2.55 ms in deflate against 11.43 ms in zip and 2.21 ms in packed — unpickling
  zip costs more than inflating zlib, so the container that saves 29% of the bytes also cuts
  the load by three quarters. Decode itself is 34.42 ms and dwarfs either. Every container is
  asserted to decode to identical tensors, so the speed numbers cannot come from a changed
  archive. `docs/data/container_decode.json`.
- **A fixed-width code, priced** — §5.49. The decode walk is serial, so the first idea
  was to vectorise codebook archives on the assumption their codes share a width. They do
  not: sixteen symbols average 3.929 bits, so that fast path measures 1.0× and the
  assumption is recorded as wrong. Choosing the width instead costs 0.7% of the archive and
  takes decompress from 33.69 ms to 7.85 ms (4.29×) on the conv-dominant net, 2.4% for
  6.86× at 52,138 weights; ternary pays 17.2% and sparse is untouched. `--flat` ships the
  option, the default stays Huffman so published bytes do not move. `docs/data/decode_speed.json`.
- **The loop that was not the bottleneck** — §5.49. Sparse position reconstruction was
  the last per-symbol Python loop; a cumulative sum over the gaps makes the step 1.38×
  faster and the whole decompress 1.00× at 0.90 and 0.96× at 0.95 sparsity. Kept
  for being shorter and bit-exact on 46 adversarial streams, not as a speed win — the
  sparse cost is the tensor scatter and the scale gather. `docs/data/sparse_positions.json`.
- **The fixed cost, taken apart** — §5.49. Field-by-field: sparse Huffman tables are
  1,024 B of a 10,407 B archive, codebook 64 B, ternary 12 B; layout JSON 1,208 B; per-tensor
  framing 4,893 B, which deflate removes. Pooling one table per archive saves 768 B raw but
  only 103 B after deflate (2.8%) on the conv-dominant sparse arm and is a wash elsewhere, so
  it is measured, priced and declined rather than shipped. The layout is the next candidate.
  `docs/data/archive_overhead.json`.
- **What a v4 header would be worth** — §5.49. The layout is 1,213–1,352 B raw and
  400–465 B after deflate: 12.5% of the smallest sparse archive, 1.5% of the largest
  codebook one. The fields that duplicate other fields are 83–105 B (0.7–2.8%). Neither is
  applied by default, because both move every new archive's bytes and the recorded tables
  were measured with this header; they are the case for a version 4 with positional fields.
  `docs/data/layout_cost.json`.
- **The payload knee** — §5.50, Table 52. One model, three seeds, five codebook sizes.
  Accuracy is flat from K = 8 up (−0.18 and −0.02 points, both inside the seed span) and
  vertical at K = 4 (−1.64 mean, −3.19 worst seed) for 14.15× against K = 16's 7.28×. K = 8
  is the highest ratio worth quoting, K = 16 stays the default. The means reproduce §5.49's
  recorded numbers exactly, which is the cross-check that lets sections be compared.
  `docs/data/codebook_sweep{,_s1,_s2,_means}.json`.
- **The knee on a second CPU** — §5.50. All three seeds repeated on the earlier Xeon
  (E-2388G, two threads): the mean curve is within 0.27 points of the E200HA reference at
  every K — K = 4 −1.91 against −1.64, K = 8 −0.21 against −0.18, K = 16 −0.04 against
  −0.02. K = 4 stays the knee and K = 8 the best ratio; the flat arms at K ≥ 16 sit within
  0.1 points and two swap order, so the low end and the means travel while the ties do not.
  Zip archives move by at most 128 bytes and deflate streams by at most 53; the per-seed
  spread is 2.52 points at K = 4 and 0.06 at K = 64, so no single draw does. That Xeon run
  is kept as the check: `docs/data/codebook_sweep_xeon*`; the E200HA sweep is the reference.
- **Which tensor should get the bits** — §5.51, Table 53. One tensor at a time, three seeds: at
  K = 16 every tensor is indifferent (±0.03 on the mean), at K = 4 the classifier is what
  breaks (−0.68 mean, −1.39 worst) while conv3 — 60.1% of the weights — costs 0.10 points for
  3,562 B. Kernels at K = 4 with fc at K = 16 is 6,706 B of payload and −0.42 mean, which is
  0.80 points above the uniform curve interpolated at the same payload, on every seed: mixing
  bends the frontier instead of sliding along it. It still loses to spending the bytes
  (uniform K = 8: 1,718 B more for 0.21 points), and a mixture needs a per-tensor mode field,
  which is the version 4 header question again. `docs/data/layer_choice{,_s1,_s2,_means}.json`.
- **The per-tensor field, written** — §5.52, Table 54. `--layer-codebook` ships the option, and
  the archive it writes — kernels at K = 4, classifier at K = 16 — is 13,043 B zip and 7,727 B
  deflate (11.90×) for −0.42, against uniform K = 8's 14,579 B, 9,450 B (9.74×) and −0.21. So
  1,723 B of container is bought for 21 B of deflated header, and the archive still says version
  2: every layer already stores its codebook, so a mixture needs no new format version, which
  corrects §5.51's guess. The decode is asserted tensor-equal to the stitched mixture, so the
  two probes measure one object. §5.51's estimate was 182 B low. `docs/data/mixed_archive*`.
- **Enumerate the choice** — §5.53, Table 55. All 16 assignments of K = 4 or K = 16 to the four
  tensors, three seeds, each a real archive. Two rows answer the budget question: 16/16/4/16 has
  the best mean under the K = 8 size (9,063 B, −0.13) but a 0.75 span, while 16/4/4/16 saves the
  bytes at equal mean — 7,818 B deflate for −0.21 against uniform K = 8's 9,450 B for −0.21,
  1,632 B or 17.3% less. The greedy endpoint is a frontier point 95 B smaller at −0.42, but the
  walk ranked steps by payload and had no stopping rule. 4/16/4/4 is the worst row (−2.51, span 4.82), worse than all-K = 4 at more bytes, though
  conv2 alone costs 0.17: per-tensor losses are not addends. `docs/data/layer_search*`.
- **The middle level** — §5.54, Table 56. The same enumeration with K = 8 allowed per tensor:
  81 assignments, 13 on the frontier. 8/8/8/16 (kernels at 8, classifier at 16) is 15,283 B zip
  / 10,090 B deflate at −0.05 with a 0.17 span, against uniform K = 16's 17,715 B / 12,624 B at
  −0.04 with 0.49: 2,534 B of deflate, 20.1%, for the same mean and a narrower spread. It also
  retires §5.52's assignment — 16/4/4/8 does its −0.42 in 7,210 B, 513 B less — while the
  budget answer stays 16/4/4/16 at 7,818 B, because only the classifier needs more than four
  entries. `docs/data/layer_frontier*`.
- **The field on a model with one big matrix** — §5.55, Table 57. The same 81 assignments on
  §5.48's 52k conv net, where `fc1` is 96.4% of the weight parameters and the other three
  tensors are 3.6% between them. The frontier steps only with `fc1`'s K — 690 B of movement
  inside a step, 5,866 B across one — so the field buys nothing the uniform parameter does not:
  at the K = 8 size the best assignment, 8/4/8/16, is 18,560 B of deflate, the same bytes as
  `--codebook-size 8`, for −0.52 against −0.83 with a 1.49 span, and at the K = 16 size
  8/16/16/16 saves 39 B for 0.06 points. That locates §5.54's 20.1%: it needs four tensors of
  comparable weight (0.6/20.1/60.4/18.9%), not a field. `docs/data/conv_grid*`.
- **The row, inside the one big matrix** — §5.56, Table 58. `fc1`'s 64 rows, each with its
  own codebook, walked down from 16 towards 4 by error added per byte saved. Rows cost 5,451 B
  more than one codebook at K = 16 (4,096 B of that the codebooks) and are −0.01 against
  −0.28; at 80% of the all-16 cost (22 rows at 4, 3 at 8, 39 at 16) the layer is 25,447 B of
  payload, 539 B cheaper than the single codebook and 0.27 points better on every seed, 4.06
  bits per weight against 4.14. The row is the first granularity here that beats one codebook
  on this model — the lever §5.55 said was left. Payload, not container: the row mode is not
  written yet. **Corrected the same day**: those accuracies were scored with the kernels left
  in FP32 while the single-codebook curve used their K = 16 decodes, which credited the rows
  with 0.42 points. Re-measured on the archived basis, the 75% walk is 23,949 B of payload for
  −0.27 against the single codebook's 25,986 B for −0.28 — a 7.8% size win at equal mean, not
  an accuracy win. `docs/data/row_codebook*`.
- **The row layer, in the archive** — §5.57, Table 59. `--row-codebook LAYER=SHARE` ships the
  layer: every row's codebook, Huffman table, stream and K are stored, decoding re-runs no
  policy, and the archive stays version 2. Rows at 16 cost 31,538 B of deflate against 26,524 B
  for one codebook for 0.01 points less; the walk pays it back, 703 B (2.6%) at the 80% budget
  and 3,482 B (13.1%) at 70%, 3.67 bits per weight against 4.23, and 0.21 points above the
  K = 8-to-16 chord at 20,074 B. Every archive decodes through packed and zlib to the same
  weights. `docs/data/row_archive*`.
- **Where the row stops paying** — §5.58, Table 60. The same shipped option on the 23k
  conv-dominant net, whose tensors are 10×432, 48×288 and 32×144: a 16-entry codebook per row
  is 0.65 bits/weight at 784, 1.19 at 432, 1.78 at 288, 3.56 at 144. The archive savings fall
  the same way — 2.6% at 432 weights a row for 0.29 points, 3.6% at 288 for 0.01, and at 144
  the row layer is 614 B bigger than `--codebook-size 16` and 0.06 points worse. §5.57's 13.1%
  is a wide-row result, not a property of the layer. `docs/data/row_small*`.
- **Letting the archive choose** — §5.59, Table 61. `--row-codebook LAYER=auto` decides per
  tensor from the tensor alone: fit the single codebook, give the row walk its payload, keep
  rows only at lower reconstruction error. On the 52k net it takes fc1 (26,036 B of deflate
  against 26,524 B, 488 B or 1.8%, 0.01 points) on two of three seeds and declines the third;
  on the 23k net it declines all three tensors on all three seeds and the archives are
  byte-identical to the plain ones. A decline records nothing, so asking for the policy costs
  nothing. `docs/data/row_auto*`.
- **A third model, and what a guard cannot see** — §5.60, Tables 62–63. The bare form
  `--row-codebook auto` on three models: 487 B (1.8%) on the 52k net, byte-identical archives on
  the 23k net and on §5.31's MNIST classifier (101,770 weights, a real task) where all are
  declined. The MLP is where the guard costs: its fc1 at a 70% row budget is 7,878 B or 15.7%
  smaller than K = 16 for 0.09 points, more than §5.57's 13.1%, and `auto` declines it because
  it prices squared error at matched payload, not accuracy. Width and row spread both fail to
  predict which tensor pays. `docs/data/row_bare*`, `row_mlp*`.
- **A looser guard, and who sets it** — §5.61, Tables 64–65. `--row-codebook auto:SAVE:BAND`
  ships the trade §5.60 named: walk the row budgets 100% → 50% and take the smallest payload
  that saves SAVE of the single codebook's and stays within BAND of its squared error. At
  SAVE = 10% the conv net accepts on all three seeds from band 0.75, the MLP from 1.00, and
  the 23k net never. At 1.00 the conv net is 20,555 B against 26,524 B (5,969 B, 22.5%) for
  0.21 points, the MLP 42,461 B against 50,334 B (7,873 B, 15.6%) for +0.09 points, and the
  narrow net keeps the plain archive byte for byte. The band is still a measured choice: two
  seeds of the same conv net split at 0.25–0.50, and the MLP reaches only 2/3 at 0.75.
  `docs/data/row_guard*`.
- **The row layer on a transformer, in both directions** — §5.62, Table 66. The 2-layer,
  96-wide character model (242,496 weights, three training runs) is the first transformer the
  row layer is pointed at. On its 384-wide `linear2` the rows are a wash: 429 B (0.3%) at a
  70% budget for −0.0008 bits/char, 2,832 B (2.2%) at 60% for +0.0009, both inside the
  0.0183 seed span. On the 96-wide `linear1`, same weights and transposed shape, they make
  the archive 19.2% larger at 100% and 6.8% at 60%. `auto` and `auto:0.10:1.00` decline every
  tensor, byte-identically. `docs/data/transformer_rows*`.
- **The shape §5.57 predicted, at 1,024 rows of 64** — §5.63, Table 67. An 8×8-MNIST
  64 → 1,024 → 10 MLP (76,810 parameters) puts the row layer on the 1,024×64 `fc1`. Every
  budget loses: 107,978 B at 100% (2.57× the plain 41,980 B) and still 71,496 B at 60%
  (1.70×), with accuracy unchanged. At 60% the walk still leaves 995 of the 1,024 rows paying
  at least 0.5 B/weight for their table. Bare `auto` declines every tensor on all three
  seeds; the 10%/1.00 band takes `fc2`, the 10×1,024 matrix, on one seed for 735 B and 0.18
  points. `docs/data/narrow_rows*`.
- **The shared table, built** — §5.64, Tables 68–69. `--codebook-blocks N` cuts every encoded
  2-D tensor into N contiguous groups of rows, one K = 16 codebook and table each, so a
  64-row tensor can pay 2 to 64 books instead of 64. It buys accuracy and never bytes: on the
  conv net 2 groups cost 27,005 B against 26,524 (−0.38 against −0.28 points), and 64 groups
  (33,893 B, −0.04) is level with K = 32 within the span; on the 1,024×64 net every count
  sits 0.6–12.5% above plain. The row layer at 70% is still 23,042 B, 3,963 B under the
  cheapest block archive, because what pays is the per-row K (23 rows at 4, 21 at 8, 20 at
  16 on seed 0), not the shared table. `docs/data/block_conv*`, `docs/data/block_narrow*`.
- **The block layer with a budget** — §5.65, Tables 70–71. `--block-share F` gives every
  block its own K through the row layer's walk, with the tables still shared. On the conv net
  that dominates both references: 16 blocks at 0.8 are 24,141 B for −0.27 points against
  plain's 26,524 B for −0.28, and 16 at 0.7 are 21,341 B for −0.32 against the row layer's
  23,042 B for −0.31; 8 at 0.6 is 17,196 B for −0.70 against plain K = 8's 18,560 for −0.83.
  On the 1,024×64 net the high-rate side is unchanged (39,379 B for −0.37 against 41,980 for
  −0.25), but the low end moves: 8 blocks at 0.7 is 30,665 B for −0.94 against K = 8's
  31,852 for −0.72. Encode is ~3× slower (three fits per block); decode is unchanged.
  `docs/data/block_budget_conv*`, `docs/data/block_budget_narrow*`.
- **Where the budgeted block layer pays** — §5.66, Tables 72–74. The 784 win replicates on a
  second architecture: the digit MLP's 128×784 `fc1` goes from 50,334 to 47,230 B at 16
  blocks/0.9 (6.2%) and 0.07 points better, and to 41,437 B at 0.8 (17.7%) for 0.02 points. On
  the transformer the global flag loses 0.035–0.078 bpc while saving 0.7–10.7% of deflate
  bytes. One tensor at a time says why: a 384-wide projection is 14.1% smaller for +0.0006
  bpc, a 96-wide 384-row projection 13.9% for +0.0037, but the 65×96 token matrix grows 18%
  for +0.0152, because 16 books of 64 B are a third of its payload. The deciding quantity is
  weights behind each book, not width; a per-tensor policy is the next build. `docs/data/
  block_digit*`, `block_widths*`, `block_single*`.
- **The per-tensor block policy** — §5.67, Tables 75–76. `--block-codebook LAYER=auto|N:SHARE`
  blocks a tensor only when its payload is smaller than one codebook's and its squared error
  within twice the codebook's, both on the tensor alone. It picks the digit MLP's 18.5% for
  −0.20 against −0.18 points without naming a tensor, takes 15.4% off the conv net for 0.22
  points, declines the 1,024×64 net byte-identically, and moves 0.9% on the transformer for
  0.0086 bpc. The decomposition correction: the conv net's 0.23 points came from one-row
  blocks on `conv1`/`conv2`/`fc2`, not the 784-wide tensor, whose byte win stands at 1,714 B
  for those points. `docs/data/block_auto_*`, `block_parts*`.
- **The auto band, swept** — §5.68, Table 77. `auto:BAND` admits a tensor within 1 + BAND
  times the codebook's squared error. 0.5 refuses everything on all four models; 1.0 keeps
  every model within 0.22 points and the transformer within 0.009 bpc; 2.0 buys the
  transformer's 11.4% for 0.024 bpc but costs the 1,024×64 net 0.35 points on a 0.06 span, and
  4.0 only adds conv/digit losses. No band is right for all four, so the default stays 1.0 and
  the sweep publishes the trade. `docs/data/block_bands_*`.
- **The 784 rule at four row counts** — §5.69, Table 78. Four 784 → R → 10 MLPs (R = 32, 64,
  96, 256), three seeds. Band 2's saving grows with the tensor, 16.1% to 19.9%; the band-1 guard
  declines the 25k-weight tensor and accepts the rest at ≤ 0.03 points. The best archive is
  R = 256 at band 2: 80,303 B against 100,242, 19.9% smaller, accuracy identical at 96.67%.
  `docs/data/block_rows784*`.
- **Width and rows together** — §5.70, Table 79. The 784 row trend does not carry: at 384 wide
  the payload saving is 13.7/11.0/13.8/18.7% as rows quadruple, and at 96 wide only the
  256-row tensor is accepted (11.4% for 0.01 points). 25,088 weights at 784 is declined while
  12,288 at 384 is accepted, so shape and band decide together and neither dimension alone
  predicts the guard. The §5.69 title is corrected in place. `docs/data/block_widths_rows_*`.
- **Past 784** — §5.71, Table 80. 1024×784 and 2048×784 (814k and 1.63M parameters), three
  seeds: band 2 takes 19.8% and 21.4% of the payload at 0.06 and 0.12 points, so the curve
  flattens near a fifth. Both are refused at the default band, because a bigger tensor lets the
  plain codebook fit better and the relative-error criterion tightens with it — the guard
  declines where the saving is largest. `docs/data/block_wide_*`.
- **Neither error statistic predicts the cost** — §5.72, Table 81. Forced 16-block layers on
  all fourteen trained tensors (3k to 4.2M weights) give rank correlations of 0.18 (error over
  variance) and 0.25 (error over plain) with the accuracy cost, and a 0.176 tensor costing 0.44
  points where 0.188 costs 0.16. The cost's 0.28-point spread is inside the seed noise (mean
  span 0.29), so the guard stays as a documented byte heuristic, not an accuracy guarantee.
  Corrects §5.71's suggestion that an absolute criterion would fix the refusals.
  `docs/data/block_absolute.json`.








- **The prefix-code tax** — §5.47, Table 46. Section 6 charges every weight one bit because it is a
  Huffman symbol; reading the symbol streams back out of the archives prices how much of that is
  the code. At τ = 0.1 the payload is 1.5529 bits/weight for symbols whose entropy is 1.3866, and
  a static rANS reaches 1.3870, taking the archive from 114,641 to 103,768 B (18.36× → 20.28×).
  The tax is 4.1–4.6% at τ = 0.2–0.3, 0.4% at 0.5, and zero at τ = 0 and K = 16, where the
  alphabet is uniform and Huffman is already optimal. Order-1 and order-2 entropy sit within
  0.0002 bits of order-0 on the ternary streams (0.001 at K = 16), so context is worth nothing: the stream is memoryless under its
  neighbouring weights. From τ = 0.8 the entropy falls below one bit (0.6803, 0.1942, 0.0204) and
  rANS builds a **147.96×** archive at τ = 0.95 in 14,222 B, at cosine 0.6150 — so the one-bit
  bound is a Huffman bound, and §6 is corrected to say the honest floor at usable fidelity is the
  1.39–1.58-bit entropy of the codes. Decoding costs 3.3–3.8× on non-uniform streams
  (0.51–0.53 → 1.67–2.40 s) and 63–181× where the codes are uniform and Huffman has the
  fixed-width path. The coder ships as
  `--entropy rans` (archive version 3): the real encoder reproduces the probe's substitution
  sizes to within 13 header bytes and decodes to identical weights, Huffman stays the default so
  every earlier archive keeps its bytes, and slicing, checkpoints and sparse mode refuse it.

- **The prefix-code tax, timed on the E200HA** — §5.47. The ten settings were re-run on the
  E200HA (Atom x5-Z8350, two threads, about 3 minutes) and that run is now the section's timing
  baseline: `docs/data/entropy.json`. Packed bytes and bit rates are unchanged. rANS takes
  1.67–2.40 s against 0.51–0.53 s for Huffman on the non-uniform streams (3.3–3.8×), while the
  uniform τ = 0 and K = 16 codes decode in 10.5 and 38.4 ms under the fixed-width path
  (`aacf7b9`), making rANS 63–181× slower there. The earlier 144–179 ms and 51–64 ms figures
  were Xeon timings from before that path landed and are superseded; the rate and byte results
  never depended on the machine.

- **What the sparse archive already does right** — §5.44, Table 43. The paper's own coder already
  sorts and delta-codes positions. Reading the artifact's payload back: positions are
  30.6% of it at 4.26 bits each against an unsorted
  order-0 bound of 16.54 (3.9×),
  values 57.4%, tables and scales
  12.0%.

- **Lossless, measured against the trade** — §5.73, Table 82. Every section before this one
  prices a smaller file in fidelity; this one measures the archive that prices nothing,
  `--mode lossless`: each tensor stored whole with its bytes split into significance planes,
  exact through `zip`, `packed` and `deflate` on four trained models (`torch.equal`, max |e|
  0.0), at **1.151–1.193×** — 13.1–16.2% smaller than the float32 checkpoint. The plane split
  is worth 6.90–9.03% over the interleaved stream and LZMA over the same planes adds only
  0.46–1.58%, so the back end is exhausted. Exactness costs 6.6–6.8× beside codebook K = 16's
  7.85–8.08× at 3.96–4.08 bits per weight; pruning, fp16 side channels and every codebook option
  raise in this mode rather than quietly breaking the promise. Data: `docs/data/lossless.json`.

- **The lossless floor** — §5.74, Table 83. §5.73's ratio is not a coder artifact: the four
  byte planes of a trained float32 model carry 26.11–26.66 bits per weight of order-0 entropy
  (the three mantissa bytes sit at 7.83–7.99 of 8; only the sign/exponent byte has structure,
  2.61–2.76 bits), so an ideal memoryless coder tops out at **1.200–1.225×** against the shipped
  container's 1.145–1.193× — a 1.4–5.1% gap, part of which LZMA already takes. A char
  transformer (242k, 29 tensors) lands at 1.145× shipped and 1.170× through xz, so the ceiling is
  architectural, not MLP-specific: past ~1.23× only storing fewer bits per weight helps, and
  every such technique in this paper costs fidelity. Data: `docs/data/lossless_floor.json`.

- **One stream per plane** — §5.75, Table 84. The 1.4–5.1% gap §5.74 left on the table was
  deflate's Huffman blocks mixing distributions: coding each byte plane as its own stream, and
  offering the exponent plane to the rANS coder when its stream plus the 512-byte table is
  smaller, shrinks every archive. Deep MLP 1,764,289 → **1,724,103 B (1.193× → 1.221×, 2.28%)**,
  96-wide 258,815 → 256,689 (0.82%), 1024-wide 2,752,552 → 2,720,059 (1.18%), CNN 181,140 →
  175,838 (2.93%), transformer 847,172 → 814,046 (3.91%). The mode now sits 0.25–1.23% above the
  order-0 bound, so §5.74's ceiling stands with 1–4% of it taken. Old archives still load
  through the single-array path. Data: `docs/data/lossless_floor.json`.

- **A tool router in the weights** — §5.76, Table 85. toolrx's router is a 27 × 4096 centroid
  table, i.e. a linear layer, so it archives like a model: `tmp/toolrx_router.pt` routed all
  35 pinned queries identically, and the lossless mode stores it exactly in 161,121 B
  (**2.75×**, because 71% of the matrix is zeros). Every lossy encoder rewrites the router:
  codebook K = 4 keeps 31/35 routes at 27.98×, K = 256 only 33/35 at 11×, sparse at the
  matrix's own zero fraction 5/35, and ternary is non-monotonic (6/35 at τ = 0, 23 at 0.05,
  20 at 0.2 and 260×). Storing a program is exactness work, not ratio work.

- **The calculator is the weights** — §5.77, Table 86. Addition as a 1 × 512 linear layer over
  one-hot operands and multiplication as a 256 × 256 times table, both exact on all 65,536
  pairs of a 0–255 domain. Exactness is *cheap* on code: **2.98× and 6.81×** in the lossless
  mode, against 1.19–1.22× for trained weights and 2.75× for the router. No lossy encoder
  computes — the best keeps 84 of 65,536 products (codebook K = 256, 10.16×), ternary keeps
  511 at a nominal 211.75× — and codebook K = 256 on the addition table is exact only by
  accident, at 1,097 B against the lossless 687 B. Data: `docs/data/calculator_weights.json`.

- **One archive that routes and adds** — §5.78, Table 87. The router (27 × 4096), the addition
  layer (1 × 512) and the times table in one state dict: decoded, it runs the whole tool call —
  hash, argmax, fold the operands through the arithmetic — for 163/163 routes and 129/129 sums
  at **199,677 B (3.54×)**. Lossy archives smaller than that do not work: ternary (51.02×)
  routes 8/163 and sums nothing, and a codebook sized for both tables keeps 151 routes and 124
  sums because the router's near-ties flip. Tokenizer, one-hot encoder and argument extraction
  stay code; the decision and every addition are the weights. Data: `docs/data/tool_agent.json`.

- **A gate netlist in the weights** — §5.79, Tables 88–89. §5.76–5.78 stored programs as float
  tensors, and every encoder but the lossless one broke them. A threshold netlist has nothing to
  break: each weight is a sign, so the rows are already in {−1, 0, +1}. Adders of 4, 8, 16 and 32
  bits (25, 53, 109 and 221 gates, 7n − 3 each) and a 4-bit multiplier (191 gates) were compiled
  into one tensor and verified by decoding the archive and running the circuit: every operand pair
  at 4 and 8 bits (256 and 65,536) and 65,536 sampled pairs at 16 and 32 bits all add correctly.
  The 8-bit adder is 3,816 float32 entries and **166 connections**, 822 B in the lossless mode —
  and **the ternary archive is 620 B, its weights come back as ±1/24 to ±1/18 instead of ±1, and
  all 65,536 sums are still right**, because the coder's per-row scale is a positive mean and a
  gate is a sign test. The codebook's three centroids are exactly −1, 0 and 1, which is exact at
  615 B (smaller than lossless) while K = 2 merges zero with minus one and keeps 321 sums. Sparse
  at 50% prunes nothing (96% of the matrix is already zero, exact at 671 B); at 99% it keeps 6
  sums out of 65,536 for 470 B, the smallest archive in the table. Data:
  `docs/data/gate_netlist.json`.

- **A machine with a clock** — §5.80, Table 90. §5.79's netlist is combinational: one pass, an
  answer, no state. Twenty register wires plus the rule "latch the last twenty rows" turn the same
  tensor into a machine, and the loop body is the weights: a shift-and-add multiplier (`P += A &
  B0; A <<= 1; B >>= 1`) of 81 rows multiplies every 4-bit pair in four clocks, against 191 rows
  and no clocks for §5.79's combinational version — 21.8% of the entries, 53% of the lossless
  archive, four times the latency. Lossless is 1,027 B and exact; codebook K = 3 is 760 B and
  exact; and **the ternary archive at 770 B has moved weights, every state bit at every clock and
  all 256 products**, because a positive per-row scale cannot change a sign test. The new
  measurement is the decay: codebook K = 2 keeps 8 states after one clock, then 4, then 2, then 1,
  and one product out of 256 — a wrong bit enters the state and every later clock inherits it —
  while sparse at 99% (522 B) does not survive a single clock. Data:
  `docs/data/gate_machine.json`.

- **Code and datapath in one tensor** — §5.81, Table 91. §5.80's clock had nothing to decide:
  same arithmetic every cycle. A 2-bit program counter plus a decode in the same matrix give the
  tensor a three-instruction program (`BZ` on `A == 0`, `BIT: P += A & 1; A >>= 1`, `HLT`) that
  counts the set bits of an 8-bit input in 1–17 clocks (mean 15.01), so the loop bound is data.
  69 rows — 16 control, 39 datapath, 14 latch — 183 connections, 5,934 entries. Lossless is 878 B
  and exact on every clock; codebook K = 3 is 675 B; and **the ternary archive at 688 B rescaled
  the weights and still reproduced all twenty clocks of all 256 traces including halt times**.
  The new failure is control flow: codebook K = 2 (575 B) gets 1 count and puts 0 of 256 inputs
  into `HLT` — the zero test moved, so the machine never stops — while sparse at 99% (512 B) never
  reaches the first branch. Data: `docs/data/gate_program.json`.

- **The program as data** — §5.82, Table 92. §5.81 compiled the sequence into the rows; here eight
  program wires are part of the initial state, the fetch reads two of them by the program counter,
  and an ALU selected by those bits executes (`NOP`, `ADD`, `SUB`, `XOR`; four slots). The tensor
  is 263 rows — 20 fetch, 205 execute, 12 sequencing, 26 latch — 705 connections in 76,796
  entries, and one
  archive of it computes **3A, −3A and 2A for all 256 inputs** depending only on the eight loaded
  bits. Lossless is 2,494 B, codebook K = 3 is 1,513 B, and the **ternary archive at 1,572 B keeps
  all three programs exact** — it can only damage the 225 fetch and execute rows, never the
  program. Sparse at 99% prunes nothing (the budget of 768 entries exceeds the 705 connections),
  so its 1,365 B is an exact archive, not a lossy one. New measurement: one damaged tensor fails
  per program — K = 2 (1,046 B) gives 3A 1/256, −3A 1/256, 2A 0/256, because the three programs
  reach the same wrong row at different slots. Data: `docs/data/gate_alu.json`.

- **Lossless on grids it did not choose** — §5.83, Table 93. The lossless mode had only ever been
  measured on trained float32 weights. Six tensors derived from one committed checkpoint (526,080
  parameters, 2,104,320 B) are archived with `--mode lossless` and decoded tensor for tensor: fp32
  1,724,103 B (1.22×, 26.218 bits/weight), an fp16 grid 920,097 B (2.29×, 13.992), an int8 grid
  1,367,102 B (**1.54×, 20.789** — a grid is not redundancy), a ternary grid 67,079 B (**31.37×,
  1.020 bits/weight, below the 1.585 alphabet floor** because a constant magnitude plane collapses
  and only the sign costs a bit), 90% zeros 332,568 B (6.33×, 5.057) and 97% zeros 129,127 B
  (16.30×, 1.964). All six exact. At comparable cost, sparsity loses to a coarse alphabet: 97%
  zeros costs 1.964 bits/weight while ternary costs 1.020 with no zeros at all. Data:
  `docs/data/lossless_grids.json`; `python bat.py compress tmp/grid_ternary.pt --mode lossless`
  reproduces the highlighted row.

- **Six grids of four checkpoints** — §5.84, Table 94. §5.83's ordering came from one checkpoint and
  the section said so; the same six transforms now run over the four models §5.73 archives (deep MLP
  526,080 parameters, MNIST MLP 76,330 and 814,090, MNIST CNN 52,138), every cell archived with
  `--mode lossless` and compared tensor for tensor. The ordering is identical on all four: ternary
  (1.014–1.441 bits/weight) < 97% zeros (1.829–2.181) < 90% zeros (5.041–5.485) < fp16
  (13.992–14.598) < int8 (15.959–20.789) < fp32 (26.218–26.980), or 22.21–31.56× down to 1.19–1.22×.
  What moves is the level, and it moves with the strength of the assumption: fp32 spreads 2.9% across
  the four models, ternary 42% — 1.014 on the wide MLP against 1.441 on the CNN, whose sign plane is
  the least predictable of the four. The int8 grid is worse than fp16 on every model, so a coarser
  grid is not a smaller archive; sparsity still never wins at equal cost. Data:
  `docs/data/lossless_grids_models.json`.

- **One tensor, one memory** — §5.85, Table 95. §5.82's eight registers were read-only. Here the
  cells *are* memory: the program counter indexes them, so instructions are fetched from the same
  array they can write to. 48 state wires (A 5, eight 5-bit cells, PC 3) in 530 rows — 206 fetch,
  276 datapath/store/counter, 48 latch — 1,478 connections in 307,930 entries, 1,231,720 B. The
  program `ADD 5; ST 6; ADD 6; HLT` with cell 5 = 3 reads a constant, stores the accumulator and
  reads back what it stored, so all 32 inputs end at A = 2A + 6 with cell 6 = A + 3 and all halt.
  Lossless 4,307 B, codebook K = 3 2,624 B, and the **ternary archive 2,739 B** keeps answers,
  stores and halts all at 32/32; sparse 99% prunes nothing (budget 3,079 entries against 1,478
  connections) so its 2,447 B is exact. K = 2 (1,688 B) is the new two-surface failure: 1 store,
  2 answers, 0 halts — a wrong value is written to memory and read back, so one damaged row is
  visited twice. Data: `docs/data/gate_memory.json`.
- **§5.86** — The clock goes into the weights: five copies of §5.85's clock chained by wire ids in
  one straight-line netlist, the program image built as constant rows, one evaluation for the whole
  run. 2,415 rows (482 per clock), 6,914 connections in 5,851,545 entries, 99.88% structural zero;
  ternary **15,131 B (1,546.90×)** exact at clocks 1, 3 and 5 and on stores and halts; lossless
  23,502 B, sparse 11,299 B exact, K = 3 14,976 B. One clock on its own is 2,520 B, so time is the
  expensive axis: 5.52× §5.85's archive to delete the interpreter. K = 2 (7,711 B) is a new failure
  — the image is weights, so the first clock answers 0/32 where §5.85's still ran the program.
  Data: `docs/data/gate_clock.json`.
- **§5.87** — One program, four behaviours. Cells grow to six bits (three opcode, three address) so a
  fifth opcode `JMP k` exists; `ADD 6; ST 7; JMP 7` writes A = v + 5 into cell 7 before the counter
  arrives, and the instruction the jump lands on is `(v + 5) >> 3`: ADD, XOR, ST or JMP, eight inputs
  each, from one fixed image. 630 rows (one constant wire, 253 fetch, 320 execute, 56 latch),
  1,748 connections in
  434,070 entries, 99.597% zeros; ternary **3,314 B (523.92×)** agrees with the reference on the
  executed instruction, the end state and the program word 32/32, lossless is 4,908 B (the plane coder
  loses to ternary at this density), sparse 2,829 B exact. K = 2 (1,944 B) executes the intended
  instruction for **0 of 32**, because the store sits on the fetch's critical path. Data:
  `docs/data/gate_jump.json`.
- **§5.88** — The loop the data decides. A sixth opcode `JZ k` (jump when A = 0, one gate) turns the
  unconditional jump into a branch: `ADD 6; JZ 4; JMP 0` with 31 = −1 in cell 6 counts every input
  down to zero, so the trip count is the operand — 3v clocks, 96 for v = 0, **1,584 clocks for the 32
  inputs**. The halt is read off the tensor (a stopped machine's state stops changing), so the cap of
  192 only bounds the harness. 658 rows, 1,820 connections in 471,786 entries, 99.614% zeros;
  ternary **3,346 B (564.00×)** reproduces every clock and every halt, lossless 5,207 B, sparse
  2,959 B exact. K = 2 (2,008 B, the smallest here) halts for **0 of 32** and spends the full
  192-clock cap on every input: a terminating program becomes a divergent one. Data:
  `docs/data/gate_loop.json`.
- **§5.89** — What a machine costs. §5.86's claim that the coder pays for connections is tested by
  rebuilding all nine circuits and holding each out of a least-squares line in connection count: the
  line is −25 + 2.15 × connections with R² 0.9939, but 84% of that variance is the unrolled clock, and
  the held-out errors run from +6% to +125%. B/conn falls 3.76 → 1.84 as machines grow and rises to
  2.19 for the 2,415-row clock, so the price is a property of **layout width**, which no integer
  counted from the circuit carries. Rows and entry counts are refuted as rivals. Least squares is the
  wrong estimator here, because one 15,131 B machine carries 84% of the variance: the eyeballed
  budget 350 + 2.0 × connections lands within **17.2%** on all nine, where the fitted line misses the
  adder by 125%. Data: `docs/data/price_machines.json`.
- **§5.90** — A price that survives circuits it never saw. The §5.89 budget is *held out*: four new
  families (16-bit adder, 16-bit incrementer, 6-bit multiplier, 8-bit barrel shifter) are priced from
  connections before encoding, in the same run. The budget over-predicts all four — by 8.3%, 10.0%,
  18.0% and 8.3%, mean 12.4% — and is closer than the fitted line on three of them, where the line
  misses by 26.3%, 76.1% and 54.8%. All four errors are negative, so the rule is a **ceiling** about
  12% high, not a centre; dividing the bias out would be a fit on the test set and is left undone.
  Bytes per connection reproduces the width story: 1.84 (multiplier plateau), 2.62 (16-bit adder),
  3.17 (mux-heavy shifter), 3.54 (incrementer). Data: `docs/data/price_check.json`.
- **§5.91** — The bias belongs to the multiplier, not the slope. §5.90's declined correction becomes the
  experiment: a third set of four circuits (24-bit adder, 12-bit incrementer, 5-bit multiplier,
  4-to-16 decoder) priced by three rules at once. The bias reproduces on a disjoint set — mean
  **−12.98%** against −12.38% — so it belongs to the generator and codec. Scaling the *slope* by it
  only halves the error (−6.11%); scaling the *whole prediction* by the ratio 0.8761 measured on set
  one centres it at **−0.67%**, worst 4.88%, with two circuits inside 1.5%. The decoder, 84
  connections, is the most expensive circuit per connection in the paper at 5.476 B. Data:
  `docs/data/price_centre.json`.
- **§5.92** — The layout term, measured. The 8-bit adder is rebuilt with unused input wires so its
  width goes 72 → 2,008 at fixed 166 connections, 53 rows and identical weights: the archive grows
  only 620 → 718 B, so unused columns are real but cheap and the marginal price of a column falls
  from 0.28 B to 0.018 B. §5.89's width reading was therefore right in direction, far too small in
  size, and wrong in its variable — what the machines pay for is the **entry count** (23 entries per
  connection for the adder, 846 for the clock). Three terms then cover the arc: fitted on the nine
  machines alone, 433 + 1.41 × connections + 0.846 × entries/1000 prices the sweep to 7.5%; fitted on
  all seventeen circuits, 398 + 1.44 × connections + 0.816 × entries/1000 is within 11.5% in sample
  and **13.0%** held out, with the unrolled clock at 0.01% in sample and 11.6% held out where the
  connection-only rules were 29% and 22% low. Data: `docs/data/price_width.json`.
- **§5.93** — The fixed term, measured. The one number in the price that was fitted rather than
  measured is the 398 B constant, and it decides the smallest circuits. An all-but-empty archive
  costs **289 B** (one weight in a 1×4 tensor: 289 B; four weights: also 289 B), while 64 rows with
  no weights cost 376 B — so the floor is real and rows are charged even when empty (11.7 B per row
  at the small end, under half a byte once long). Holding the intercept at 289 and refitting the
  slopes moves the decoder from −11.5% to +9.4% but makes the worst circuit 18.9%, so 398 was a
  compromise, not a mis-measurement. The fourth term the floor suggests, rows, fits better in sample
  (10.68%) and collapses held out (31.4% on the clock, against 13.0%), so it is rejected and the
  three-term price stands. Data: `docs/data/price_floor.json`.
- **§5.94** — The price is not a floor. Two plain formats — a deflated edge list and a deflated row
  bitmask — store the same sign matrices in a few lines each, and the archive **loses on all nine
  circuits**: 8,980 B against 3,390 B (edge) and 4,520 B (bitmask), 2.466 B per connection against
  0.931 B. Removing the 289 B container does not save it (6,379 B, still 1.69–2.16× the edge list).
  The 1.44 B per connection is therefore what this codec charges, not what a circuit costs: every
  netlist ratio in §5.76–§5.93 is against fp32 (4.7–360× on these circuits, ~500× on the machines),
  and none is against a sparse format. The fix — storing netlists as edge lists, 62% smaller on these
  nine — is named and not done. Data: `docs/data/netlist_baseline.json`.
- **§5.95** — The sparse stream's floor. Order-1 entropy of the same edge-list streams, computed from
  counts (no coder): **2,022 B** for the nine circuits, 0.555 B per connection. Deflate spends 3,390 B
  (1.68× its floor) and the archive 8,980 B (**4.44×**), per circuit 2.70–14.42×. Order-0 sits at
  4.2–4.8 bits/byte (2.77 on the decoder) and order-1 falls to 1.33–2.65, so the conditional
  structure deflate misses is most of the gap. The bound charges no model, so it is optimistic; a
  hand-written order-1 range coder failed its round trip and no coded size is reported. Data:
  `docs/data/netlist_context.json`.
- **§5.96** — The bound collected, and it loses. A textbook 32-bit interval coder with an adaptive
  order-1 model now round-trips every stream (plus random bytes, a 500-byte run of zeros, and seeds
  chosen to break it) and spends **5,115 B** against deflate's 3,390 — **50.9% worse**, on all nine
  circuits, at **2.53× its own order-1 bound**. So §5.95's 4.44× is a floor nothing reached, and the
  quotable gap is the measured **2.65×** against a deflated edge list (1.76× against this coder). The
  loss is not adaptation cost — the coder falls furthest behind (1.65×) on the 6-bit multiplier, the
  circuit that repeats itself most, where deflate's matches pay and a one-byte context cannot. Data:
  `docs/data/netlist_coded.json`.
- **§5.97** — Composing the two mechanisms. Greedy LZ77 (32 KiB window, chain 32, lazy parsing absent)
  plus §5.96's coder, three streams and every round trip asserted: **4,160 B**, 18.7% below the pure
  coder and **22.7% above deflate**, ahead on 0 of 9. The mechanism was right and the matcher is not
  good enough. What it does settle is §5.96's inference — match fractions run **9.7–35.1%** of tokens
  and peak on the 6-bit multiplier, exactly where the pure coder fell furthest behind. Data:
  `docs/data/netlist_hybrid.json`.
- **§5.98** — The arc restated. The nine machines of Table 99 read three ways: **28.8 MB** fp32,
  **29,444 B** archives, **12,787 B** deflated edge lists. The archive is 2.3× the sparse format
  (0.926 B/connection, matching §5.94's 0.931 on disjoint circuits), fp32 is 978× the archive and
  **2,252×** the sparse one. Per machine 1.84× (loop) to 3.28× (adder), ordered by size because of the
  289 B container. The quotable ratios become 1,000.74× (self-written instruction), 1,036.89× (loop)
  and 4,062.16× (unrolled clock) against the sparse format, where the sections reported 523.92×,
  564.00× and 1,546.90× against fp32. Data: `docs/data/netlist_machines.json`.
- **§5.99** — The fix, implemented. `netlist_edges.py` is the edge format as a module: magic, JSON
  header, one deflated stream per tensor, refuses anything outside −1/0/+1, and round-trips exactly.
  The nine machines go from **29,444 B to 13,755 B** (53.3% less), 2.14× the archive in total and
  1.73–2.58× per machine, fp32 rising from 978× to **2,093.5×**; the header costs 968 B over bare
  streams. Writing the decoder exposed a latent bug — the first row's delta is zero, the same byte as
  §5.94's terminator — so the module carries the non-empty row count in its header. Not a codec mode:
  a fifth mode would move every published size. Data: `docs/data/netlist_writer.json`.
- **§5.100** — The cheaper format is harder to price. A line fitted on the nine machines —
  **265 + 0.824 × connections**, R² 0.9961, the best of the arc — is **−23.29% mean** (worst −45.78%,
  the decoder) on nine circuits from another builder, and 27.01% off in sample on the 8-bit adder the
  two families share. Anchoring the intercept at the measured 109 B empty-archive header gives
  109 + 0.925c, within 23.64% of all eighteen and 13% on the circuits. Per-connection cost runs 0.85 B
  (clock, width 2,423) to 2.15 B (decoder, width 27), so the two effects — header spread and column
  width — pull opposite ways with no term for either. The codec's three-term price was the more
  transferable one: 13.0% held out against 23.29%. Data: `docs/data/price_edges.json`.
- **§5.101** — The width story was wrong, and the deflater is the price. Padding a matrix to the right
  with zeros at fixed connections — the clean test §5.100 should have run — costs **3 B for 128× the
  width** on both machines (293→296, 1,576→1,579), so width is nearly free in an edge list and §5.92's
  0.6 B/connection belongs to the dense codec, which writes something for every zero column. What is
  left is the container and the deflater: header 101–108 B constant (109 B for an empty tensor),
  stream 80–5,765 B, ratio 0.703 on the bit counter down to 0.386 on the clock, falling with stream
  length. Pricing header + raw × (1.147 − 0.196 log₁₀ raw) lands within **18.15%** of all eighteen,
  held out −9.98% against §5.100's −23.29%. Data: `docs/data/price_deflate.json`.
- **§5.102** — The correction, and the content term that makes the price worse. §5.101's held-out
  nine contained two archives its fit had seen: the 8-bit adder and the 4-bit multiplier are built by
  both families, byte for byte. Refitted on the seven machines the circuits do not contain, the same
  form — **109 + raw × (1.209 − 0.210 log₁₀ raw)** — misses the seven unseen circuits by **25.38%**
  worst (barrel shifter; −20.24% in §5.101's denominator) and 14.84% mean, all seven one-signed. The
  term §5.101 said was missing does not help: the order-1 entropy as a rate with nothing fitted lands
  **33.74%** low (−46.3% worst) because it is a floor, fitted it is 23.96% (42.18% worst), and order-0
  is 25.81% (51.4%); H₁ rises with length here, 1.63–2.87 bits/byte, so the entropy term only
  re-carries length. Deflate stands **19.6–292.5%** above the order-1 rate and that excess falls as
  matches rise, **r = −0.80** over nine, so pricing a matcher means running one. The quotable price
  stays the length line at 25.38% worst. Data: `docs/data/price_entropy.json`.
- **§5.103** — Row order: the sort that helps costs more than it saves. Four orders on the sixteen
  distinct archives — index (shipped), reverse, lexicographic pattern, length then pattern. Sorting so
  identical rows are adjacent raises adjacent duplicates from **45 to 928** (the unrolled clock alone 3→475)
  and the deflated total from 15,499 to **18,332 B (+18.28%)**, because naming the permutation costs 1,597
  raw bytes and deflate was already matching at a distance; it wins on 2 of 16, by 5 and 10 B.
  Length-then-pattern loses on all sixteen (+2,054 B, 13.25%). Reverse order is **121 B cheaper (0.78%)**,
  better on 10 of 16, but moves the raw stream by 12 B in total, so that is one deflater's asymmetry, not a
  lever. The measurement also found the row-delta rule: `decode_matrix` advanced by −1 for any odd delta
  instead of the zigzag magnitude, correct only for 0 and ±1, so pattern order raises `IndexError` on all
  sixteen while reverse only works because every archive's occupied rows are its first k, and a gapped 12 × 6
  matrix in reverse decodes silently to the wrong three rows. Fixed in the same commit; no published size
  moves. Data: `docs/data/order_rows.json`.
- **§5.104** — The header is a fifth of the small archive, and it is a name and a version string. The
  sixteen archives total **17,172 B**, **1,673 B** of it header, and rewriting each archive with fields
  removed measures them: format string and version **55 B a file** (880 over sixteen, half the header),
  shape and non-zero count 23–29 B (410), tensor name 15 B (240), seven-byte magic 7 B (112), stream length
  1–2 B (31). A compact header of magic, one varint length and the stream is **eight or nine bytes** and
  takes the sixteen to **15,642 B (−8.91%)** and the nine machines from 13,755 to **12,890 B (−6.29%)**, on
  a stream that does not change. The share is the story: 56% of the 4-to-16 decoder's 181 B, 35% of the
  8-bit adder's 293 B, 1.8% of the unrolled clock's 5,873 B. Not taken, because it moves every size
  §5.99–§5.103 report. Data: `docs/data/header_cost.json`.
- **§5.105** — The 289-byte floor is 263 bytes and a deflater that costs 26. §5.93's floor taken apart
  byte by byte: **229 B** of compressed header, 16 B of tensor, 15 B of deflate magic, 14 B of packed
  magic, 11 B of zlib growth and a 4 B length. Fields, by removal: config **81 B** (68 of it seven options
  a ternary archive never consults), the layer's duplicated shape and dtype 17 B, format string and
  version 14 B, tensor order 9 B, mode 2 B — 123 B, 43% of the floor. The container is the surprise: the
  same artifact written packed is **263 B** and loads, so 26 B of the 289 is a deflater that at that size
  enlarges the file. Across eleven artifacts deflate wins 6 and loses 5, worth −51 to +23 B on trained
  weights and −9,061 B on a 256 × 256 diagonal, so 289 B is the default container's floor, not the
  format's. Data: `docs/data/floor_fields.json`.
- **§5.106** — The ideal sparse code is reachable, and the ratio it implies is not. Section 6's table
  priced a mask at h(p0) plus a sign per survivor and printed 32 / (h(p0) + 1 − p0) as an implied
  ratio; this stores that code — ternary mode with `--entropy rans` is exactly it — at fourteen
  thresholds, decoding every stream and checking its zero count against the artifact's own record.
  The measured payload tracks the ideal to within 1.5% at every stop (**1.3867** against 1.3866 at
  10.84% sparsity, **0.0206** against 0.0207 at 99.82%) and sits *below* it at the sparse end, where
  the surviving signs cost 0.89 bits each rather than the full bit the term assumes. The ratio does
  not follow: 5,120 B of scales, 7,168 B of verbatim tensors and ~600 B of framing never move, so a
  free payload would still leave 12,872 B, so a **packed file with fp32 scales** cannot pass
  **163.5×** — the scope the first commit's "any sparse archive" overreached. Written in every
  file the writer can produce from them — three containers × two side precisions × five codings
  (rANS, Huffman, Huffman flat, Huffman with checkpoints every 4,096 symbols, and both), thirty
  files — the rANS floors are 9,865 / 6,755 / 4,933 / 17,589 / 11,553 B with ceilings of **213.3× /
  311.5× / 426.6× / 119.6× / 182.1×**, and zip, the torch.save frame the writer defaults to, caps
  below the packed file. Across all thirty the ceiling turns out to be the container's and not the
  coder's: packed fp32 stays within 163.3–163.9× (**163.9×** for Huffman, whose code-length tables
  are 34 B smaller than rANS's frequency tables), the highest ceiling is **429.7×** (deflated,
  fp16, Huffman), the lowest **114.7×** (zip, fp32, Huffman flat with checkpoints, because
  torch.save frames every checkpoint tensor), 22 of the other 29 files beat 163.5×, and the
  deflated half-precision rANS file measures **6,401 B (328.75×)** at 99.82% (Table 122). Only rANS
  approaches its ceiling — every packed or zip Huffman file tops out below 30×, because a prefix
  code cannot price a zero below one bit. The best packed ratio is **147.87×** at 99.82% sparsity (14,231 B), 9.5×
  short of the 1402.6× the table implied there and 8.6× inside its own overhead-free ceiling —
  4.3× and 3.3× against the loosest file. Measured in the packed file, **50× needs 92.56–93.63%
  sparsity** rather than 91% and **100× needs 98.21–98.83%** rather than 95% (deflated: 87.14–
  92.56% and 97.44–98.21%; half precision puts 100× at 95.64–97.44%), and the ratio is U-shaped:
  26.83× with
  nothing dropped, 18.02× at 32.61%, back to 26.23× only at 76.26%. Data:
  `docs/data/sparse_ideal.json`.
