# Archive format, CLI and mechanics

Reference material moved out of the top-level README so that page can stay about what the
project is and what it measures. Everything here is the current implementation, not history.

## Archive format

Archives use the extension `.thebat`, not `.bat`: on Windows `.bat` is a batch
script, so an archive with that name would be executable. The CLI refuses to write
one; reading an older `.bat` archive still works, because it is only a file.

A `.thebat` file is `torch.save` of a dict, readable with `weights_only=True`:

```python
{
  "format": "the-bat",
  "version": 2,
  "mode": "ternary" | "codebook" | "sparse" | "lossless",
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

With `--entropy rans` the archive is version 3 and an encoded layer replaces the code table
with a quantised frequency table:

```python
    "fc1.weight": {
      "kind": "ternary",
      "scale": Tensor[64],
      "data": Tensor[uint8],        # rANS bytes
      "nbits": 8 * len(data),       # bookkeeping; the symbol count is `numel`
      "freqs": Tensor[int16, 3],    # quantised to sum 4096
      "coder": "rans",
    },
```

`coder` is absent on Huffman layers, so every earlier archive keeps its bytes. Random-access
checkpoints and sparse mode stay on Huffman: an rANS stream is decoded from its start, and
sparse layers store positions and values rather than one symbol per weight.

`decompress` rebuilds every tensor from the code streams and casts it back to the
stored dtype, so a bf16 checkpoint round-trips as bf16. Unknown/newer archive
versions and foreign files are rejected: version 2 is the Huffman format, 3 adds the
rANS coder, and a reader accepts anything up to the version it knows.

## CLI reference

| Command | Purpose |
|---|---|
| `compress MODEL [-o ARCHIVE]` | Write `.thebat` archive + JSON report |
| `decompress ARCHIVE [-o STATE.pt]` | Rebuild a state dict from an archive |
| `analyze MODEL [--limit N]` | Per-layer measured bits and ratio |
| `estimate MODEL` | Encode in memory, print the measured ratio |
| `verify MODEL` | Compress → decompress → cosine/error metrics |
| `patch ARCHIVE EDITS.json [-o OUT]` | Apply recorded weight edits as a delta sidecar |

Shared options: `--mode {ternary,codebook,sparse,lossless}`, `--threshold` (a number, or `auto`
for the per-layer search of paper §5.16), `--codebook-size`, `--block-size`,
`--prune-ratio`, `--sparsity` (sparse mode), `--scale {mean,ls}` (ternary scale rule),
`--container {zip,packed,deflate}` (archive serialisation; `load` sniffs the magic, so
all three read through the same call), and `--entropy {huffman,rans}` (payload coder for
ternary and codebook layers; paper §5.47).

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
`--mode lossless` is the exception: every tensor is stored whole, its bytes split into
significance planes (layer kind `planes`), so save → load → decompress returns the input bit for
bit — `verify` reports a maximum absolute error of 0.0. Pruning, `--side-dtype fp16` and the
codebook options are refused in that mode, and the archive saves 15.7–18.1% of a float32 checkpoint
(§5.73).

Exactness also lets an archive hold a program rather than only numbers. toolrx's router is a
27 × 4096 centroid table, which is a linear layer; stored that way it routes all 35 of its pinned
queries identically, and the lossless mode keeps it bit for bit at 2.75× (§5.76). Every lossy
mode rewrites the decisions, so router weights belong in an exact archive —
`python bat.py compress tmp/toolrx_router.pt --mode lossless`, after
`python scripts/toolrx_weights.py` writes the checkpoint.

The arithmetic itself can live there too: `scripts/calculator_weights.py` writes an addition
map (a 1 × 512 layer over one-hot operands) and a 256 × 256 times table, both exact on all
65,536 operand pairs, and stores them at 2.98× and 6.81× — exactness is cheaper on code than on
trained weights (§5.77). Archive them with
`python bat.py compress tmp/calculator_weights.pt --mode lossless`.

The router and the arithmetic compose into one archive: `scripts/tool_agent.py` writes
`tmp/tool_agent.pt` (router 27 × 4096, addition 1 × 512, times table 256 × 256) and runs the
whole call from the decoded file — 163/163 routes and 129/129 sums at 199,677 B, 3.54×
(§5.78). The tokenizer, the one-hot encoder and the argument extractor stay code; the decision
and every addition are the weights.

A program written in the codec's own alphabet does not need the exact mode to stay a program.
`scripts/gate_netlist.py` compiles a threshold netlist — adders of 4 to 32 bits and a 4-bit
multiplier — into one tensor whose weights are all in {−1, 0, +1}, and measures each encoder by
decoding the archive and running the circuit. The ternary mode keeps every gate's decision at
620 B for the 8-bit adder even though its weights come back rescaled, because it stores a
positive per-row scale and a gate is a sign test (§5.79). `python bat.py compress
tmp/gate_netlist.pt --mode ternary --threshold 0` reproduces it.

A netlist with a register file is a machine, and the loop body is still the weights.
`scripts/gate_machine.py` states one as twenty register wires plus the rule "latch the last
twenty rows": a shift-and-add multiplier of 81 rows that does every 4-bit product in four
clocks, exact under lossless and under ternary (770 B), with weights that come back rescaled
(§5.80). The clock and the latch rule are code; the arithmetic and every next-state line are
the weights. `python bat.py compress tmp/gate_machine.pt --mode ternary --threshold 0`.

A program counter is enough to make the tensor hold code. `scripts/gate_program.py` states a
three-instruction machine — `BZ` on `A == 0`, `BIT: P += A & 1; A >>= 1`, `HLT` — whose decode
and branch are gates in the same matrix, so the loop length is data: 69 rows (12 control, 39
datapath, 14 latch) count the set bits of an 8-bit input in 1–17 clocks, exactly, from a
ternary archive of 688 B (§5.81). A lossy archive that moves the zero test does not miscount,
it never halts, which is the failure a final-answer metric cannot see.
`python bat.py compress tmp/gate_program.pt --mode ternary --threshold 0`.

Load the sequence instead of compiling it and the tensor holds an interpreter.
`scripts/gate_alu.py` keeps eight program wires in the initial state, fetches two of them by the
program counter and muxes an ALU on those bits (`NOP`, `ADD`, `SUB`, `XOR`, four slots), so one
263-row archive computes 3A, −3A and 2A for every 8-bit input depending only on the load. The
ternary archive keeps all three programs (1,572 B) because the program is data and only the 225
fetch and execute rows are at risk; at 99.08% zeros a 99% sparse budget prunes nothing, so that
row is exact too. `python bat.py compress tmp/gate_alu.pt --mode ternary --threshold 0`.

Exactness does not decide size when the tensor already sits on a grid. `scripts/lossless_grids.py`
archives one committed checkpoint six ways with `--mode lossless`: fp32 1.22×, an fp16 grid 2.29×,
an int8 grid only 1.54× (the coder is not told the scale), a ternary grid 31.37× at 1.020
bits/weight — below the 1.585 alphabet floor, because a constant magnitude plane collapses and
only the sign costs a bit — and 90% / 97% zeros at 6.33× and 16.30× (§5.83).
`python bat.py compress tmp/grid_ternary.pt --mode lossless`.

The ordering is not a property of one checkpoint: `scripts/lossless_grids_models.py` runs the same
six grids over the four models §5.73 archives, and all four order identically — ternary 1.014–1.441
bits/weight, 97% zeros 1.829–2.181, 90% zeros 5.041–5.485, fp16 13.992–14.598, int8 15.959–20.789,
fp32 26.218–26.980 (§5.84). The level moves with the strength of the assumption: fp32 spreads 2.9%
across models, ternary 42%.

Memory makes it a machine rather than a calculator. `scripts/gate_memory.py` gives the tensor eight
5-bit cells that the program counter indexes — so instructions are fetched from the same array a
store can write — plus a 5-bit accumulator: 530 rows, 1,478 connections in 307,930 entries (§5.85).
The program `ADD 5; ST 6; ADD 6; HLT` with cell 5 = 3 computes 2A + 6 for all 32 inputs and leaves
the stored value in cell 6; the ternary archive keeps answers, stores and halts at 32/32 for 2,739 B,
and a 2-centroid copy fails on both surfaces at once because the wrong value is written and then
read back. `python bat.py compress tmp/gate_memory.pt --mode ternary --threshold 0`.

Unrolling puts the clock itself in the tensor. `scripts/gate_clock.py` chains five copies of that
clock by wire ids — the initial image built as constant rows, the 5-bit accumulator the only input,
the last 48 rows the output — so one evaluation produces the whole run: 2,415 rows (482 per clock),
6,914 connections in 5,851,545 entries, 99.88% zeros (§5.86). The ternary archive is 15,131 B
(1,546.90×) and exact at every clock; one clock on its own costs 2,520 B, so trading the interpreter
for rows costs 5.52× §5.85's archive. A 2-centroid copy now corrupts the program image before the
first instruction, and its first clock answers 0/32. `python bat.py compress tmp/gate_clock.pt
--mode ternary --threshold 0`.

A jump and a store make the program choose itself. `scripts/gate_jump.py` grows the cells to six
bits (three opcode, three address) so `JMP k` exists: `ADD 6; ST 7; JMP 7` writes A = v + 5 into cell
7 before the counter arrives, and the opcode the jump lands on is `(v + 5) >> 3` — ADD, XOR, ST or
JMP, eight inputs each, from one fixed image of 630 rows (one constant wire, 253 fetch, 320
execute, 56 latch), 1,748 connections in 434,070 entries
(§5.87). The ternary archive is 3,314 B (523.92×) and agrees with the reference on the executed
instruction, the end state and the program word 32/32; a 2-centroid copy executes the intended
instruction for 0/32, because the store sits on the fetch's critical path. `python bat.py compress
tmp/gate_jump.pt --mode ternary --threshold 0`.

A conditional branch makes the running time a measurement. `scripts/gate_loop.py` adds `JZ k` (jump
when A = 0, one gate) and loops `ADD 6; JZ 4; JMP 0` with 31 = −1 in cell 6, so every input counts
down and stops after *v* decrements: 3*v* clocks, 96 for *v* = 0, 1,584 for the 32 inputs
(§5.88). A halted machine's state stops changing, so the halt is read off the tensor and the cap only
bounds the harness. 658 rows, 1,820 connections in 471,786 entries; the ternary archive is 3,346 B
(564.00×) and reproduces every clock, while a 2-centroid copy at 2,008 B halts for **0 of 32** — a
divergent program rather than a wrong answer. `python bat.py compress tmp/gate_loop.pt --mode ternary
--threshold 0`.

What all nine machines cost together: `scripts/price_machines.py` rebuilds every circuit from
§5.79–§5.88 and fits ternary bytes against connection count — 166 to 6,914 connections, 15,264 B to
23,406,180 B of float32 (§5.89). One line gives −25 + 2.15 × connections with R² 0.9939, and holding
each machine out of the line shows why that is not a law: the held-out errors run from +6% to +125%.
Bytes per connection falls from 3.76 at 183 connections to 1.84 at 1,820, then rises to 2.19 for the
clock, whose rows are 2,423 wide — the price tracks **layout width**, not the connection count alone.
Least squares is the wrong estimator on nine points where one machine carries 84% of the variance:
the eyeballed budget 350 + 2.0 × connections lands within 17.2% on all nine. `scripts/price_machines.py`.

That budget is then held out against four circuits it never saw — a 16-bit adder, a 16-bit
incrementer, a 6-bit multiplier and an 8-bit barrel shifter — priced from connections before encoding
(§5.90). It over-predicts all four by 8.3–18.0% (mean 12.4%) while the fitted line misses by up to
76.1%, so the rule is a ceiling about 12% high rather than a centre. Bytes per connection reproduces
the width story: 1.84 for the multiplier at the plateau, 2.62 for the 16-bit adder, 3.17 for the
mux-heavy shifter, 3.54 for the incrementer. `scripts/price_check.py`.

A second held-out set (24-bit adder, 12-bit incrementer, 5-bit multiplier, 4-to-16 decoder) shows
where the correction belongs (§5.91). The bias reproduces on a disjoint sample — −12.98% against
−12.38% — so it is a property of the generator and codec, not of the four points that revealed it.
Scaling the slope by it only halves the error (−6.11%), because the fixed 350 B is left high; scaling
the whole prediction by the ratio 0.8761 measured on set one centres it at −0.67%, worst 4.88%. The
usable form is *a*(350 + 2.0 × connections) with *a* ≈ 0.876. `scripts/price_centre.py`.

What the layout actually costs is measured by padding one circuit with unused input wires: the
8-bit adder keeps 166 connections, 53 rows and every weight while its width goes 72 → 2,008, and the
archive grows 620 → 718 B (§5.92). Unused columns are cheap — 0.28 B each at the narrow end, 0.018 B
at the wide end — and far too cheap to explain the machine residuals; what those pay for is the
**entry count** (23 per connection for the adder, 846 for the clock). Three terms then cover all
seventeen circuits: 398 + 1.44 × connections + 0.816 × entries/1000 is within 11.5% in sample and
13.0% held out, against 94% for the connection-only fit. `scripts/price_width.py`.

The fixed term is measured separately: an archive holding one weight in a 1×4 tensor is **289 B**,
four weights are the same 289 B, and 64 empty rows are 376 B, so the floor is a container cost plus
per-row metadata. Holding the intercept at 289 improves the smallest circuit (−11.5% → +9.4%) and
worsens the worst (18.9%), which is the signature of a compromise rather than an error; a fourth
`rows` term fits in sample (10.68%) and collapses held out (31.4%), so the price keeps three terms.
`scripts/price_floor.py`.

That price describes this codec and is not a floor for the format. A deflated edge list — row delta,
count, then column deltas with the sign in the low bit — stores the same sign matrix and is smaller on
all nine circuits measured: 3,390 B against 8,980 B, 0.931 B per connection against 2.466 B, and
still smaller with the 289 B container removed (6,379 B, 1.69–2.16×). Storing netlists as edge lists
would be 62% smaller on those nine; it is named in §5.94 and deliberately not done, because it would
invalidate every size in the arc. `scripts/netlist_baseline.py`.

How much the deflated edge list itself leaves is exact arithmetic: the order-1 entropy of its byte
stream is 2,022 B for the nine circuits (0.555 B per connection), so deflate's 3,390 B is 1.68× its
floor and the archive's 8,980 B is 4.44× (2.70–14.42× per circuit). The bound assumes an ideal coder
and charges no model — a real order-1 coder must pay for 256 contexts — so no coded figure is
claimed; the arc's correction is therefore "4.4× above the sparse floor" rather than §5.94's 1.9×
against one deflated strawman. `scripts/netlist_context.py`.

Collecting that bound does not help the sparse case as much as the bound suggests. A textbook 32-bit
interval coder with an adaptive order-1 model round-trips every stream and spends 5,115 B against
deflate's 3,390 (50.9% worse, 1.405 against 0.931 B per connection) — 2.53× its own bound — because
deflate matches repeated rows that a one-byte context cannot see. Three numbers describe the same
archive and are not interchangeable: **2.65×** a deflated edge list (measured), **1.76×** the coded
edge list (measured), **4.44×** the stream's order-1 entropy (a bound). Quote the first.
`scripts/netlist_coded.py`.

Composing matches with context does not beat the mature matcher: greedy LZ77 (32 KiB window, chain 32,
min match 4) plus that coder in three streams spends 4,160 B, 18.7% below the pure coder and 22.7%
above deflate, ahead on none of the nine. It does measure the repetition §5.96 inferred — 9.7% to
35.1% of tokens are matches, peaking on the 6-bit multiplier — so the diagnosis holds while the
implementation loses. `scripts/netlist_hybrid.py`.

Closing the arc means quoting the right ratio. The nine machines read three ways total 28.8 MB as
fp32, 29,444 B as ternary archives and 12,787 B as deflated edge lists: the archive is 2.3× the
sparse format, fp32 is 978× the archive and **2,252×** the sparse one, and the per-machine gap runs
1.84× (countdown loop) to 3.28× (8-bit adder) in order of size. So the self-written instruction is
1,000.74× and the countdown loop 1,036.89× against the smallest encoding measured, not the 523.92×
and 564.00× against fp32 that their sections reported. `scripts/netlist_machines.py`.

The format the comparison points at is shipped as **`netlist_edges.py`**: magic, JSON header, then one
deflated edge stream per tensor (row deltas, counts, column deltas with the sign in the low bit), and
a decoder that refuses anything outside −1/0/+1 rather than rounding. Nine machines fall from 29,444 B
to **13,755 B**, fp32 from 978× to **2,093.5×**, with the header costing 968 B over bare streams. The
first row's delta encodes as zero — the same byte §5.94's probe used as a terminator — so the module
stores the count of non-empty rows in its header instead. `python netlist_edges.py --check` round-trips
all nine; `scripts/netlist_writer.py` prints the table.

That format is cheaper but not easier to predict. A line through the nine machines
(265 + 0.824c, R² 0.9961) is **23.29% out on average** on nine circuits it never saw, worst 45.78% on
the decoder; anchoring the intercept at the measured 109 B empty-archive header and fitting the slope
(109 + 0.925c) is within 23.64% of all eighteen, 13% on the circuits. Per-connection cost spans 0.85 B
on the 2,423-wide clock to 2.15 B on the 27-wide decoder: a narrow circuit spreads the header over few
connections, a wide one pays more per column index. The codec's three-term price, which pays per entry,
was the more transferable one at 13.0% held out. `scripts/price_edges.py`.

The width half of that explanation is false, and the test is cheap: pad a matrix to the right with
zeros at fixed connections. 128× the width costs **3 B** (293→296 on the adder, 1,576→1,579 on the
machine with memory), because an edge list never writes a zero. What is left is the header (101–108 B,
constant) and deflate. Its ratio is not a circuit property: 0.703 on the bit counter, 0.386 on the
clock, falling with the length of the stream it is given. So a price in raw stream length — header plus
raw × (1.147 − 0.196 log₁₀ raw), fitted on the machines — is within **18.15%** of all eighteen and
−9.98% held out. Reproduce with `scripts/price_deflate.py`.

That held-out figure is too kind: two of its nine circuits, the 8-bit adder and the 4-bit multiplier,
are also machines and were in the fit. Refitting on the seven machines the circuits do not contain
puts the same form (109 + raw × (1.209 − 0.210 log₁₀ raw)) **25.38%** worst on the seven circuits no
fit has seen, all seven one-signed. The content term §5.101 asked for does not help — the order-1
entropy as a rate with nothing fitted is **33.74%** low because it is a floor, fitted it is 23.96%,
order-0 25.81%, and H₁ rises with stream length in this set (1.63–2.87 bits/byte) so the entropy term
only re-carries length. Deflate runs **19.6–292.5%** above the order-1 rate and the excess falls as
matched tokens rise (**r = −0.80**), so a price that reads the matcher has to run one.
`scripts/price_entropy.py`.

The row order looks free, because the delta between rows is zigzagged and an arbitrary permutation is
therefore expressible, and it is not. Sorting rows so identical ones sit together raises adjacent
duplicates from **45 to 928** over the sixteen archives and the deflated total by **18.28%** (2,833 B):
naming the permutation costs 1,597 raw bytes, and deflate was already matching those rows at a distance.
It wins on 2 of 16. Length-then-pattern is worse (13.25%, 0 of 16). Reverse order saves **121 B (0.78%)**
on 10 of 16, which is one deflater's asymmetry rather than a lever, so the writer keeps index order. The
experiment also exposed the row-delta rule: `decode_matrix` advanced by −1 for any odd delta instead of
the zigzag magnitude, which is correct only for 0 and ±1, and no stream in the paper had exercised it.
Fixed, with no published size moving. `scripts/order_rows.py`.

What is left is the container. The sixteen archives total **17,172 B**, of which **1,673 B** is header,
and removing fields one at a time says what the bytes are: the format string and a version that has only ever
read 2 or 3 cost **55 B a file** (880 over sixteen, half the header), the shape and non-zero count 23–29 B, the
tensor name 15 B, the magic 7 B, the stream length 1–2 B. A compact header — magic, one varint length, the
stream — is **eight or nine bytes** and would take the sixteen archives to 15,642 B (**−8.91%**) and the
nine machines from 13,755 to **12,890 B** (−6.29%). The share is what matters: 101 B is 56% of the smallest
archive and 1.8% of the largest, the same per-file shape §5.93 measured in the codec. It is not taken,
because it would move every size §5.99–§5.103 report. `scripts/header_cost.py`.

The codec's own floor takes apart the same way. The 289 B of §5.93 is a 15-byte deflate magic, a
14-byte packed magic, a 4-byte length, a **229 B compressed header**, 16 B of tensor and 11 B by which
zlib grew the 263-byte packed file. Inside the header, removing fields says what they cost: the config
**81 B** (68 of it seven options a ternary archive never consults), the layer's duplicated shape and
dtype 17 B, the format string and version 14 B, the tensor order 9 B, the mode 2 B — 123 B that a format
change could drop, and does not, for the reason above. The container is already a choice: the same
artifact written packed is **263 B** and loads, so 289 B is the deflate container's floor, not the
format's. Deflate wins on 6 of 11 artifacts and loses on 5, worth −51 to +23 B on trained weights and
−9,061 B on a 256 × 256 diagonal. `scripts/floor_fields.py`.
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
- deflate container: round-trips equal to the packed artifact, saves and loads by
  magic-byte sniffing, is byte-deterministic, and rejects tampered or truncated streams.
  It wins where the payload carries redundancy (up to a third over packed on the ternary arm)
  and can lose by the zlib framing where it does not: §5.49 measures 12,613 B against packed's
  12,587 B for codebook 16 on a 23k-parameter model, so "never larger than packed" was
  too strong a claim
- flat codes (`--flat`): every symbol the same width, so decode is a reshape and one
  table lookup; bit-exact against the walk, +0.7% of the archive for codebook 16 and
  4.61x faster decompress, +17.2% in ternary, and no change in sparse because its
  positions and raw values never consult a code width (§5.49)
- the rANS coder: round-trips its symbols exactly, stores the same codes as Huffman in
  fewer bytes where the alphabet is skewed but not where it is even, writes version 3 with
  the coder recorded, patches and survives all three containers, and refuses slicing,
  checkpoints and sparse mode with a message that says why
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
- ideal sparse code: the payload Section 6 priced is measured by storing it, with sparsity read
  from the artifact's own zero counts, every rANS stream decoded and compared to them, and every
  archive decompressed; the payload meets h(p0) + (1 − p0) within 1.5% at fourteen thresholds, the
  12,872 B that are not payload move by 30 B across the same sweep, so 2,104,320 / 12,872 = 163.5×
  bounds the packed fp32 file's ratio, and 50× lands between 92.56% and 93.63% sparsity there. The
  same archives are also written in five codings (rANS, Huffman, Huffman flat, Huffman with
  checkpoints every 4,096 symbols, and both), three containers and two side precisions — thirty
  files: packed and zip files subtract their floor, deflated files cannot (one zlib stream), so
  the deflated floor is the smallest artifact serialised with its streams emptied and its
  checkpoints dropped — 9,843–9,865 and 4,897–4,933 B, while zip pays 4,717–4,854 B of per-tensor
  framing on the rANS rows and another 677–758 B once checkpoints add a tensor per layer. The
  ceiling is the container's, not the coder's: packed fp32 spans 163.3–163.9×, the highest is
  429.7× (deflate, fp16, Huffman) and the lowest 114.7× (zip, fp32, Huffman flat with
  checkpoints), and 22 of the 29 other files beat 163.5×. Only rANS gets near its ceiling; every
  packed or zip Huffman file tops out below 30× (§5.106)
- docs integrity: pages, assets and the generated dataset are present and
  internally consistent; paper tables are numbered in reading order and every row
  has a cell for every column

CI (`.github/workflows/ci.yml`) runs the suite on Python 3.10–3.12, lints for
syntax errors, smoke-tests the demo/CLI, and builds the Docker image.
`.github/workflows/pages.yml` publishes `docs/`.

