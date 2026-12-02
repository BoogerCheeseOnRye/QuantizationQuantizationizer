#!/usr/bin/env python3
"""One archive that routes a request and does the arithmetic: a tool call without code.

§5.76 stored toolrx's router as a weight layer and §5.77 stored addition and multiplication
as weight tensors. This probe puts the three in one state dict and runs the whole call from
the decoded archive: hash the request, argmax the router, and if it lands on `math.sum`,
fold the operands through the addition layer — the same 512 weights, applied once per
operand after the first. Nothing in the pipeline is a lookup table in Python; the routing
decision and every addition are weights.

Two encoders are run, because the point of the last three sections is that the archive
decides whether the tool still works: the lossless one, and a lossy one for contrast.

What stays code: the hashing tokenizer that turns text into features, the one-hot encoder
that turns an integer into an operand vector, and the argument extraction that pulls the
numbers out of the sentence. Those are the interpreter, not the tool, and the section says
so. Writes tmp/tool_agent.pt and docs/data/tool_agent.json (with a .js twin).

Usage:
    python scripts/tool_agent.py
"""

from __future__ import annotations

import json
import random
import re
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from calculator_weights import DOMAIN, addition, multiplication  # noqa: E402
from toolrx_weights import CACHE, features, load_router  # noqa: E402
from weight_sharing import ModelCompressor  # noqa: E402

GENERATED = 128

DATA = ROOT / "docs" / "data"
NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20,
}
WORD = re.compile(r"[A-Za-z0-9./_\-~]+")


def operands(query: str) -> list:
    """toolrx's own argument rule for math.sum: integers, digits or number words."""
    found = [int(text) for text in re.findall(r"-?\d+", query)]
    for token in WORD.findall(query.lower()):
        if token in NUMBER_WORDS:
            found.append(NUMBER_WORDS[token])
    return found


def fold(values: list, weight: torch.Tensor) -> float:
    """Sum through the addition layer: one-hot the pair, read the layer's output."""
    total = values[0]
    for value in values[1:]:
        left = torch.nn.functional.one_hot(torch.tensor(int(total)), DOMAIN).float()
        right = torch.nn.functional.one_hot(torch.tensor(int(value)), DOMAIN).float()
        both = torch.cat([left, right]).reshape(1, -1)
        total = float((both @ weight.reshape(1, -1).T).reshape(-1)[0])
    return total


def run(state: dict, cases: list, idf: dict, tools: list, tokenizer) -> dict:
    router, add = state["router.weight"], state["add.weight"]
    routes, sums, skipped = [], [], 0
    for case in cases:
        row = features(case["query"], idf, tokenizer).reshape(1, -1)
        route = tools[int((row @ router.T).argmax(dim=-1))]
        routes.append(route)
        if route != "math.sum":
            continue
        values = operands(case["query"])
        if len(values) < 2 or any(v < 0 for v in values) or sum(values) >= DOMAIN:
            skipped += 1
            continue
        got = fold(values, add)
        sums.append({
            "query": case["query"],
            "values": values,
            "sum_from_weights": got,
            "sum_from_python": float(sum(values)),
            "agrees": abs(got - float(sum(values))) < 1e-3,
        })
    return {"routes": routes, "sums": sums, "skipped": skipped}


def encode(state: dict, mode: str, options: dict, folder: Path) -> tuple:
    compressor = ModelCompressor(mode=mode, container="deflate", **options)
    artifact = compressor.compress(state)["artifact"]
    size = ModelCompressor.save(artifact, folder / "agent.thebat", container="deflate")
    return compressor.decompress(ModelCompressor.load(folder / "agent.thebat")), size


def main() -> int:
    folder = CACHE
    if not (folder / "micro_model.json").exists():
        from toolrx_weights import fetch
        folder = fetch()
    sys.path.insert(0, str(folder))
    import tokhash  # noqa: E402

    weight, tools, idf, _ = load_router(folder)
    cases = json.loads((folder / "tests.json").read_text(encoding="utf-8"))
    # toolrx pins five arithmetic requests; add generated ones so the end-to-end call is
    # measured over more than a handful of sums.
    rng = random.Random(0)
    for _ in range(GENERATED):
        left = rng.randrange(0, DOMAIN)
        right = rng.randrange(0, DOMAIN - left)
        cases.append({"query": f"add {left} and {right}", "tool": "math.sum", "generated": True})
    state = {"router.weight": weight, "add.weight": addition(), "mul.weight": multiplication()}
    fp32_bytes = 4 * sum(int(value.numel()) for value in state.values())

    reference = run(state, cases, idf, tools, tokhash)
    expected = [case.get("tool") for case in cases]
    hits = sum(1 for route, want in zip(reference["routes"], expected) if want and route == want)

    encoders = []
    with tempfile.TemporaryDirectory() as scratch:
        for mode, options in (("lossless", {}),
                              ("ternary", {"threshold": 0.0}),
                              ("codebook", {"layer_codebook_sizes": {
                                  "router.weight": 16, "add.weight": 256, "mul.weight": 256}})):
            decoded, size = encode(state, mode, options, Path(scratch))
            got = run(decoded, cases, idf, tools, tokhash)
            kept = sum(1 for a, b in zip(got["routes"], reference["routes"]) if a == b)
            sums_ok = sum(1 for item in got["sums"] if item["agrees"])
            exact = all(torch.equal(decoded[name], state[name]) for name in state)
            encoders.append({
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(fp32_bytes / size, 2),
                "routes_preserved": kept,
                "routes_total": len(cases),
                "sums_correct": sums_ok,
                "sums_total": len(reference["sums"]),
                "exact": bool(exact),
            })
            print(f"  {mode:<9} {json.dumps(options):<48} {size:>8,} B {fp32_bytes / size:>6.2f}x  "
                  f"routes {kept}/{len(cases)}  sums {sums_ok}/{len(reference['sums'])}  exact {exact}")

    torch.save(state, ROOT / "tmp" / "tool_agent.pt")
    payload = {
        "task": "one archive that routes a tool call and adds the arguments",
        "parts": {
            "router": {"shape": list(weight.shape), "source": "toolrx micro model centroids"},
            "addition": {"shape": [1, 2 * DOMAIN], "source": "the a + b linear map of §5.77"},
            "multiplication": {"shape": [DOMAIN, DOMAIN], "source": "unused here, stored anyway"},
        },
        "pipeline": {
            "code": ["hashing tokenizer", "one-hot operand encoder", "argument extraction"],
            "weights": ["the tool decision", "every addition"],
        },
        "fp32_bytes": fp32_bytes,
        "reference": {
            "generated_queries": GENERATED,
            "routes_matching_toolrx_labels": hits,
            "labels_total": sum(1 for want in expected if want),
            "sums": len(reference["sums"]),
            "sums_agrees": sum(1 for item in reference["sums"] if item["agrees"]),
            "skipped_outside_domain": reference["skipped"],
        },
        "examples": reference["sums"][:5],
        "encoders": encoders,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "tool_agent.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "tool_agent.js").write_text(
        "window.BAT_TOOL_AGENT = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"routes {hits}/{sum(1 for want in expected if want)} labels, "
          f"sums {payload['reference']['sums_agrees']}/{payload['reference']['sums']} exact, "
          f"skipped {reference['skipped']}")
    print(f"wrote {DATA / 'tool_agent.json'} and tmp/tool_agent.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
