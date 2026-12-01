#!/usr/bin/env python3
"""Pre-flight for the 1B run: archive a real checkpoint and score the decoded weights.

This is the dry run the 1B protocol needs. It takes a checkpoint the loader can read, a
config, and a file of held-out ids, then writes the shipped containers, decodes them and
measures held-out perplexity for each. Nothing here is a 1B result: the 1B checkpoints are
not on this machine, and the point of the rehearsal is to find the failures that only a
real model has — tied embeddings, a vocabulary larger than the corpus, an archive that
decodes but does not score.

Both denominators are reported: fp32 bytes (the paper's accounting) and the checkpoint
file's own size, because a bf16 checkpoint is half the fp32 model and quoting only the
former overstates what a deployment saves.

Usage:
    python scripts/rehearsal.py --state model.safetensors --config config.json \
        --tokens heldout.npy --out docs/data/small_model_rehearsal.json
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from local_models import load  # noqa: E402
from perplexity import architecture, perplexity, read_config, read_tokens  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402
from bat import build_compressor  # noqa: E402


def codec(state, mode, threshold, container, path):
    compressor = build_compressor(mode=mode, threshold=threshold, codebook_size=16,
                                  block_size=8, prune_ratio=0.0, container=container)
    started = time.time()
    artifact = compressor.compress(state)["artifact"]
    encoded = time.time() - started
    written = ModelCompressor.save(artifact, path, container=container)
    started = time.time()
    restored = compressor.decompress(ModelCompressor.load(path))
    decoded = time.time() - started
    return written, encoded, decoded, {name: tensor.float() for name, tensor in restored.items()}


def distance(state, restored):
    """Cosine over the whole model, accumulated in float64.

    In float32 a 538M-element dot product loses enough precision to report cosines above
    1.0, so the accumulator is double and each tensor is summed once.
    """
    dot = norm_a = norm_b = 0.0
    exact = True
    for name in state:
        first = state[name].double().reshape(-1)
        second = restored[name].double().reshape(-1)
        dot += float(torch.dot(first, second))
        norm_a += float(torch.dot(first, first))
        norm_b += float(torch.dot(second, second))
        if exact and not torch.equal(state[name], restored[name]):
            exact = False
    return dot / ((norm_a * norm_b) ** 0.5), exact


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--state", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--out", default=str(ROOT / "docs" / "data" / "small_model_rehearsal.json"))
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--modes", default="lossless,ternary,codebook")
    parser.add_argument("--skip-existing", action="store_true",
                        help="keep archives already in --out and measure only the rest")
    args = parser.parse_args(argv)

    started = time.time()
    state, aliases = load(args.state)
    fp32 = sum(tensor.numel() * tensor.element_size() for tensor in state.values())
    config = architecture(state, read_config(args.config))
    ids = read_tokens(args.tokens)
    checkpoint_bytes = Path(args.state).stat().st_size
    params = sum(tensor.numel() for tensor in state.values())
    print(f"loaded {len(state)} tensors, {fp32:,} B fp32, checkpoint {checkpoint_bytes:,} B, "
          f"aliases {len(aliases)}", flush=True)

    base_ppl, predicted, seconds = perplexity(state, ids, config, context=args.context)
    print(f"checkpoint PPL {base_ppl:.6f} over {predicted} in {seconds:.1f}s", flush=True)

    tmp = Path(tempfile.mkdtemp(prefix="rehearsal-"))
    out = Path(args.out)
    data = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    results = data.get("archives", {})
    modes = [name for name in args.modes.split(",") if name]
    if args.skip_existing:
        modes = [name for name in modes if name not in results]
    print(f"modes to measure: {modes}", flush=True)
    for mode in modes:
        threshold = 0.2 if mode == "ternary" else 0.0
        path = tmp / f"{mode}.thebat"
        written, encoded, decoded, restored = codec(state, mode, threshold, "deflate", path)
        cosine, exact = distance(state, restored)
        ppl, count, ppl_seconds = perplexity(restored, ids, config, context=args.context)
        results[mode] = {
            "bytes": written,
            "ratio_fp32": round(fp32 / written, 4),
            "ratio_checkpoint": round(checkpoint_bytes / written, 4),
            "bits_per_weight": round(8 * written / params, 4),
            "encode_seconds": round(encoded, 2),
            "decode_seconds": round(decoded, 2),
            "cosine": round(cosine, 6),
            "exact": exact,
            "ppl": round(ppl, 6),
            "ppl_delta_percent": round(100 * (ppl - base_ppl) / base_ppl, 4),
            "predicted_tokens": count,
            "ppl_seconds": round(ppl_seconds, 2),
        }
        print(f"{mode:9s} {written:>12,} B  {fp32/written:7.2f}x fp32  "
              f"{checkpoint_bytes/written:5.2f}x checkpoint  PPL {ppl:.4f}  "
              f"cosine {cosine:.4f}  exact {exact}", flush=True)
        _write(data, out, args, state, fp32, checkpoint_bytes, params, ids, base_ppl,
               predicted, seconds, results, started)

    data = {
        "task": "pre-flight rehearsal: archive a real checkpoint, decode it, score it",
        "generated_by": "scripts/rehearsal.py",
        "note": ("A rehearsal on SmolLM2-135M, not a 1B result. The tape is the loader, the "
                 "codec, the archive and the perplexity harness in one line. ratio_fp32 is "
                 "the paper's accounting; ratio_checkpoint is what a bf16 release actually "
                 "saves. The checkpoint is upcast to fp32 before coding, so 'exact' means "
                 "exact with respect to that upcast, which represents every bf16 value."),
        "state": Path(args.state).name,
        "checkpoint_bytes": checkpoint_bytes,
        "fp32_bytes": fp32,
        "tensors": len(state),
        "aliases": aliases,
        "tokens": int(ids.size),
        "context": args.context,
        "torch": torch.__version__,
        "checkpoint": {"ppl": round(base_ppl, 6), "predicted_tokens": predicted,
                       "seconds": round(seconds, 2)},
        "archives": results,
        "total_seconds": round(time.time() - started, 1),
    }
    _attach_diagnosis(data)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out} in {data['total_seconds']}s", flush=True)
    return 0


def _attach_diagnosis(data):
    """Carry the codebook diagnosis into the rehearsal record when it exists."""
    path = ROOT / "docs" / "data" / "codebook_diagnosis.json"
    if path.exists():
        record = json.loads(path.read_text(encoding="utf-8"))
        data["diagnosis"] = {"file": path.name, "verdict": record["verdict"],
                             "inversion_max_abs_diff": record["inversion"]["max_abs_diff"]}


def _write(data, out, args, state, fp32, checkpoint_bytes, params, ids, base_ppl,
           predicted, seconds, results, started):
    """Persist after every mode, so a killed run leaves the archives it finished."""
    data.clear()
    data.update({
        "task": "pre-flight rehearsal: archive a real checkpoint, decode it, score it",
        "generated_by": "scripts/rehearsal.py",
        "note": ("A rehearsal on SmolLM2-135M, not a 1B result. The tape is the loader, the "
                 "codec, the archive and the perplexity harness in one line. ratio_fp32 is "
                 "the paper's accounting; ratio_checkpoint is what a bf16 release actually "
                 "saves. The checkpoint is upcast to fp32 before coding, so 'exact' means "
                 "exact with respect to that upcast, which represents every bf16 value."),
        "state": Path(args.state).name,
        "checkpoint_bytes": checkpoint_bytes,
        "fp32_bytes": fp32,
        "tensors": len(state),
        "tokens": int(ids.size),
        "context": args.context,
        "torch": torch.__version__,
        "checkpoint": {"ppl": round(base_ppl, 6), "predicted_tokens": predicted,
                       "seconds": round(seconds, 2)},
        "archives": results,
        "total_seconds": round(time.time() - started, 1),
    })
    _attach_diagnosis(data)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
