#!/usr/bin/env python3
"""Run the ternary MNIST archive's forward pass with no floating-point arithmetic.

Section 5.34 measured what a custom kernel would have to beat and left the speed question
open: 2-bit packing is 16x smaller than fp32 and 1.17x slower, and the gap needs an ISA.
There is a second way to deploy a ternary model without touching floats, and it does not
need a vector unit: the weights are already integers in {-1, 0, +1}, so give the
activations a fixed scale, fold each channel's weight scale, activation scale and bias
into a fixed-point multiplier and offset, accumulate in int32, and shift. The forward pass
is then addition, multiplication and arithmetic shift end to end.

This probe trains the section 5.31 ternary-QAT classifier, decompresses the archive, and
scores four paths on the 10,000 test images:

  1. float32 on the dequantised weights (the model the archive stores),
  2. int8 activations quantised the same way, but multiplied in float,
  3. the same int8 activations and int8 logits, multiplied and requantised in integers,
  4. the same int8 activations but wide (Q16) logits in integer arithmetic.

Path 4 against path 2 is the question the section answers: does fixed-point arithmetic
change a decision? Path 2 against path 1 is the cost of int8 activations, which is the
part a float-free deployment cannot avoid. Path 3 against path 4 separates the arithmetic
from the output resolution: with int8 logits some images sit inside one quantisation step
of a tie, and no amount of extra fractional bits in the multiplier recovers them. The
sweep over multiplier widths shows the arithmetic itself converging; the pure-Python
integer reference re-computes a sample one image at a time, so the vectorised path is not
trusted to be integer-exact by assertion.

Writes docs/data/int_infer.json (and a .js twin).

Usage:
    python scripts/int_infer.py
    python scripts/int_infer.py --sweep 12 16 20 24 30
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from real_task import fetch, images, labels, train  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

DATA = ROOT / "docs" / "data"
WIDE_BITS = 16


def stored_model(state: dict) -> dict:
    """Recover the codes, per-channel scales and biases the archive actually holds."""
    layers = {}
    for name in ("fc1", "fc2"):
        weight = state[f"{name}.weight"].detach().to(torch.float64).numpy()
        flat = weight.reshape(weight.shape[0], -1)
        scale = np.abs(flat).max(axis=1)
        safe = np.where(scale > 0, scale, 1.0)
        codes = flat / safe[:, None]
        nonzero = np.abs(codes) > 1e-9
        assert np.abs(np.abs(codes[nonzero]) - 1.0).max() < 1e-6, name
        codes = np.where(nonzero, codes, 0.0)
        scale = np.where(scale > 0, scale, 0.0)
        rebuilt = codes * scale[:, None]
        assert np.abs(rebuilt - flat).max() < 1e-9, f"{name}: archive is not codes x scale"
        layers[name] = {
            "codes": codes.astype(np.int32),
            "scale": scale.astype(np.float64),
            "bias": state[f"{name}.bias"].detach().to(torch.float64).numpy(),
        }
    return layers


def float_forward(layers: dict, x: np.ndarray) -> tuple:
    """The archive's model in float64: ReLU between the two stored layers."""
    w1 = layers["fc1"]["codes"] * layers["fc1"]["scale"][:, None]
    w2 = layers["fc2"]["codes"] * layers["fc2"]["scale"][:, None]
    h = np.maximum(x @ w1.T + layers["fc1"]["bias"], 0.0)
    return h, h @ w2.T + layers["fc2"]["bias"]


def quantise_pixels(pixels: np.ndarray) -> np.ndarray:
    """x in [0, 1] to int8 in units of 1/127, in integer arithmetic only."""
    return ((pixels.astype(np.int32) * 127 + 127) // 255).astype(np.int32)


def round_shift(values: np.ndarray, bits: int) -> np.ndarray:
    """Arithmetic right shift with round-half-up."""
    return (values + (1 << (bits - 1))) >> bits


def round_half_up(values: np.ndarray) -> np.ndarray:
    """The float reference's rounding, matching round_shift for both signs."""
    return np.where(values >= 0, np.floor(values + 0.5), -np.floor(-values + 0.5))


def build_plan(layers: dict, scales: dict, out_scales: dict, q_bits: int) -> dict:
    """Fold weight scale, activation scale and bias into integers the inner loop can use."""
    plan = {}
    for name in ("fc1", "fc2"):
        in_scale = scales["input"] if name == "fc1" else scales["hidden"]
        out_scale = out_scales[name]
        multiplier = np.rint(layers[name]["scale"] * in_scale / out_scale
                             * (1 << q_bits)).astype(np.int64)
        offset = np.rint(layers[name]["bias"] * (1 << q_bits) / out_scale).astype(np.int64)
        assert np.abs(multiplier).max() < (1 << 40), f"{name}: multiplier too large"
        plan[name] = {"multiplier": multiplier, "offset": offset, "q_bits": q_bits}
    return plan


def integer_forward(layers: dict, plan: dict, x_int: np.ndarray) -> tuple:
    """The same two layers, all arithmetic in int32 accumulators and int64 requantisation."""
    q_bits = plan["fc1"]["q_bits"]
    acc1 = x_int @ layers["fc1"]["codes"].T
    pre1 = round_shift(acc1.astype(np.int64) * plan["fc1"]["multiplier"]
                       + plan["fc1"]["offset"], q_bits)
    hidden = np.clip(pre1, 0, 127).astype(np.int32)
    acc2 = hidden @ layers["fc2"]["codes"].T
    logits = round_shift(acc2.astype(np.int64) * plan["fc2"]["multiplier"]
                         + plan["fc2"]["offset"], q_bits)
    return hidden, logits


def python_reference(layers: dict, plan: dict, pixels: np.ndarray) -> list:
    """Recompute the integer path one image at a time with Python ints, not numpy."""
    q_bits = plan["fc1"]["q_bits"]
    results = []
    for row in pixels.astype(np.int64):
        x = [(int(p) * 127 + 127) // 255 for p in row]
        hidden = []
        for channel in range(layers["fc1"]["codes"].shape[0]):
            acc = sum(int(c) * v for c, v in zip(layers["fc1"]["codes"][channel], x))
            acc = acc * int(plan["fc1"]["multiplier"][channel]) + int(plan["fc1"]["offset"][channel])
            hidden.append(min(127, max(0, (acc + (1 << (q_bits - 1))) >> q_bits)))
        logits = []
        for channel in range(layers["fc2"]["codes"].shape[0]):
            acc = sum(int(c) * v for c, v in zip(layers["fc2"]["codes"][channel], hidden))
            acc = acc * int(plan["fc2"]["multiplier"][channel]) + int(plan["fc2"]["offset"][channel])
            logits.append((acc + (1 << (q_bits - 1))) >> q_bits)
        results.append(logits)
    return results


def evaluate(layers: dict, plan: dict, x_int: np.ndarray, reference: np.ndarray,
             reference_pred: np.ndarray, float_pred: np.ndarray, y: np.ndarray) -> dict:
    _, logits = integer_forward(layers, plan, x_int)
    pred = logits.argmax(axis=1)
    diff = logits - reference
    return {
        "q_bits": plan["fc1"]["q_bits"],
        "accuracy": round(float((pred == y).mean()), 4),
        "disagreements_vs_reference": int((pred != reference_pred).sum()),
        "disagreements_vs_float": int((pred != float_pred).sum()),
        "max_logit_lsb": int(np.abs(diff).max()),
        "logit_entries_off_by_one_lsb": int((diff != 0).sum()),
        "logit_entries": int(diff.size),
    }


def seconds(fn, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - started)
    return best


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sweep", type=int, nargs="+", default=[12, 16, 20, 24, 30])
    parser.add_argument("--python-images", type=int, default=64)
    args = parser.parse_args()

    torch.set_num_threads(1)
    pixels_train = images(fetch("train_images"))
    y_train = labels(fetch("train_labels"))
    pixels_test = images(fetch("test_images"))
    y_test = labels(fetch("test_labels"))
    print(f"MNIST {pixels_train.shape[0]:,} train / {pixels_test.shape[0]:,} test")

    data = {
        "x_train": torch.from_numpy(pixels_train.astype(np.float32) / 255.0),
        "y_train": torch.from_numpy(y_train.astype(np.int64)),
        "x_test": torch.from_numpy(pixels_test.astype(np.float32) / 255.0),
        "y_test": torch.from_numpy(y_test.astype(np.int64)),
    }
    print(f"training the ternary-QAT classifier ({args.epochs} epochs, seed 0)")
    model = train(data, args.epochs, quantised=True)
    master = {k: v.detach().clone() for k, v in model.state_dict().items()}

    compressor = ModelCompressor(mode="ternary", threshold=0.2)
    artifact = compressor.compress(master)["artifact"]
    restored = compressor.decompress(artifact)
    archive_bytes = ModelCompressor.artifact_bytes(artifact, "zip")
    layers = stored_model({k: v.float() for k, v in restored.items()})
    print(f"archive {archive_bytes:,} B")

    x_test = pixels_test.astype(np.float64) / 255.0
    hidden_ref, logits_ref = float_forward(layers, x_test)
    float_pred = logits_ref.argmax(axis=1)
    float_accuracy = float((float_pred == y_test).mean())

    # Calibrate each activation scale on the training set, never on the test set.
    x_train = pixels_train.astype(np.float64) / 255.0
    hidden_train, logits_train = float_forward(layers, x_train)
    scales = {
        "input": 1.0 / 127.0,
        "hidden": float(hidden_train.max() / 127.0),
        "logits8": float(np.abs(logits_train).max() / 127.0),
        "logits_wide": 1.0 / (1 << WIDE_BITS),
    }

    # Path 2: int8 activations, float arithmetic. This is the quantisation a deployment
    # cannot avoid; everything below it is arithmetic. Its input is the same int8 grid the
    # integer path consumes, so the comparison is arithmetic and not input resolution.
    x_int = quantise_pixels(pixels_test)
    x_quant = x_int.astype(np.float64) * scales["input"]
    hidden_q, _ = float_forward(layers, x_quant)
    hidden_int = np.clip(np.rint(hidden_q / scales["hidden"]), 0, 127)
    w2 = layers["fc2"]["codes"] * layers["fc2"]["scale"][:, None]
    logits_q = (hidden_int * scales["hidden"]) @ w2.T + layers["fc2"]["bias"]
    quant_pred = logits_q.argmax(axis=1)
    quant_accuracy = float((quant_pred == y_test).mean())

    wide_ref = round_half_up(logits_q * (1 << WIDE_BITS)).astype(np.int64)
    narrow_ref = round_half_up(logits_q / scales["logits8"]).astype(np.int64)
    wide_pred = wide_ref.argmax(axis=1)
    narrow_pred = narrow_ref.argmax(axis=1)
    assert (wide_pred == quant_pred).all(), "2^-16 logits must not create new ties"
    # Rounding the output to int8 can tie two logits before argmax sees them; that is a
    # property of the step, not of the arithmetic, and it is measured rather than assumed.
    rounding_changes = int((narrow_pred != quant_pred).sum())

    wide_sweep = [evaluate(layers, build_plan(layers, scales,
                                              {"fc1": scales["hidden"],
                                               "fc2": scales["logits_wide"]}, bits),
                           x_int, wide_ref, wide_pred, float_pred, y_test)
                  for bits in args.sweep]
    narrow_plan = build_plan(layers, scales,
                             {"fc1": scales["hidden"], "fc2": scales["logits8"]}, 16)
    narrow = evaluate(layers, narrow_plan, x_int, narrow_ref, narrow_pred, float_pred, y_test)

    for row in wide_sweep:
        print(f"  Q{row['q_bits']:<2} wide logits: {row['accuracy']:.4f}  "
              f"{row['disagreements_vs_reference']:>4} changed vs int8-float  "
              f"max LSB {row['max_logit_lsb']}")
    print(f"  Q16 int8 logits: {narrow['accuracy']:.4f}  "
          f"{narrow['disagreements_vs_reference']:>4} changed vs its own reference  "
          f"max LSB {narrow['max_logit_lsb']}  "
          f"{rounding_changes} changed by the output step alone")
    exact = [row for row in wide_sweep if row["disagreements_vs_reference"] == 0]
    chosen = exact[0] if exact else wide_sweep[-1]

    sample = min(args.python_images, pixels_test.shape[0])
    plan = build_plan(layers, scales,
                      {"fc1": scales["hidden"], "fc2": scales["logits_wide"]},
                      chosen["q_bits"])
    reference = python_reference(layers, plan, pixels_test[:sample])
    _, chosen_logits = integer_forward(layers, plan, x_int)
    reference_matches = int(sum(
        list(row) == [int(v) for v in chosen_logits[index]]
        for index, row in enumerate(reference)
    ))

    int_time = seconds(lambda: integer_forward(layers, plan, x_int), 3)
    float_batch = torch.from_numpy(x_test.astype(np.float32))
    float_time = seconds(lambda: model(float_batch), 3)

    zeros = int((layers["fc1"]["codes"] == 0).sum() + (layers["fc2"]["codes"] == 0).sum())
    weights = int(layers["fc1"]["codes"].size + layers["fc2"]["codes"].size)
    state_bytes = int(
        x_int.shape[1] * 1                       # int8 input activations
        + 128 * 1                                # int8 hidden activations
        + 10 * 4                                 # int32 logits at 2^-16
        + (128 + 128 + 10 + 10) * 4              # multipliers and offsets
        + 3 * 8 + 2 * 4                          # activation scales and shifts
    )

    rows = [
        {"path": "float32 on the dequantised archive", "accuracy": round(float_accuracy, 4),
         "disagreements_vs_float": 0, "max_logit_lsb": 0},
        {"path": "int8 activations, float arithmetic", "accuracy": round(quant_accuracy, 4),
         "disagreements_vs_float": int((quant_pred != float_pred).sum()), "max_logit_lsb": 0},
        {"path": "int8 activations, int8 logits, integer arithmetic",
         "accuracy": narrow["accuracy"],
         "disagreements_vs_float": narrow["disagreements_vs_float"],
         "disagreements_vs_int8_float": narrow["disagreements_vs_reference"],
         "max_logit_lsb": narrow["max_logit_lsb"]},
        {"path": f"int8 activations, Q{WIDE_BITS} logits, integer arithmetic",
         "accuracy": chosen["accuracy"],
         "disagreements_vs_float": chosen["disagreements_vs_float"],
         "disagreements_vs_int8_float": chosen["disagreements_vs_reference"],
         "max_logit_lsb": chosen["max_logit_lsb"],
         "logit_entries_off_by_one_lsb": chosen["logit_entries_off_by_one_lsb"]},
    ]

    payload = {
        "task": "MNIST 10-class, 784-128-10 MLP, ternary tau=0.2 trained through the "
                "quantiser, 3 epochs, seed 0",
        "archive_bytes": int(archive_bytes),
        "ratio": round(407080 / archive_bytes, 2),
        "parameters": weights,
        "zeros": zeros,
        "sparsity": round(zeros / weights, 4),
        "state_bytes": state_bytes,
        "deployed_bytes": int(archive_bytes + state_bytes),
        "activation_scales": {k: round(v, 8) for k, v in scales.items()},
        "paths": rows,
        "sweep_wide_logits": wide_sweep,
        "int8_logit_rounding_changes": rounding_changes,
        "chosen_q_bits": chosen["q_bits"],
        "parity": {
            "images": int(pixels_test.shape[0]),
            "integer_vs_int8_float": int(pixels_test.shape[0]
                                         - chosen["disagreements_vs_reference"]),
            "integer_vs_float": int(pixels_test.shape[0] - chosen["disagreements_vs_float"]),
            "max_logit_lsb": chosen["max_logit_lsb"],
        },
        "python_reference": {"images": sample, "matches": reference_matches},
        "timing": {
            "integer_ms_10k": round(int_time * 1000.0, 1),
            "float_ms_10k": round(float_time * 1000.0, 1),
            "note": "numpy int32 matmul against torch fp32 BLAS on one CPU thread; "
                    "not a kernel",
        },
    }
    (DATA / "int_infer.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "int_infer.js").write_text("window.BAT_INT_INFER = " + json.dumps(payload) + ";\n")

    ok = pixels_test.shape[0] - chosen["disagreements_vs_reference"]
    print(f"float32 {float_accuracy:.4f}  int8-float {quant_accuracy:.4f}  "
          f"integer Q{chosen['q_bits']} {chosen['accuracy']:.4f}")
    print(f"integer vs int8-float decisions: {ok}/{pixels_test.shape[0]} identical")
    print(f"python reference {reference_matches}/{sample} identical")
    print(f"archive {archive_bytes:,} B + state {state_bytes:,} B = "
          f"{archive_bytes + state_bytes:,} B")
    print(f"wrote {DATA / 'int_infer.json'}")
    return 0 if reference_matches == sample else 1


if __name__ == "__main__":
    raise SystemExit(main())
