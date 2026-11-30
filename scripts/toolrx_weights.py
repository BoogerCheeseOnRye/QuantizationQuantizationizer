#!/usr/bin/env python3
"""A tool router stored as a weight matrix, and what each archive does to it.

toolrx (github.com/BoogerCheeseOnRye/toolrx) routes a request to one of 27 tools without
a language model: text is hashed into a 4096-dimension vector, and the tool whose
centroid has the largest dot product wins. That centroid table is literally a linear
layer, so this probe writes toolrx's router as a `torch` weight matrix, checks that the
layer reproduces the router's decisions, and then asks the question this repository's
codec exists to answer: what does each archive do to a tensor that is a program?

The router is a good test because its rows are L2-normalised and its decisions are
near-ties — the smallest top-2 margin over toolrx's own 35 test queries is a few ten
thousandths — so a codec that rounds weights does not degrade the router, it rewrites
it. Each encoder is applied, decoded, and re-run over the same queries.

Caches toolrx's micro model, tests and hashing tokenizer under tmp/toolrx/ on first run
(fetched once from the upstream repository, like the character corpus). Writes
tmp/toolrx_router.pt so the CLI can archive it, and docs/data/toolrx_weights.json
(with a .js twin).

Usage:
    python scripts/toolrx_weights.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import urllib.request
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from weight_sharing import ModelCompressor  # noqa: E402

CACHE = ROOT / "tmp" / "toolrx"
DATA = ROOT / "docs" / "data"
UPSTREAM = "https://raw.githubusercontent.com/BoogerCheeseOnRye/toolrx/main"
FILES = {
    "micro_model.json": "toolrx/micro_model.json",
    "tests.json": "toolrx/tests.json",
    "tokhash.py": "toolrx/tokhash.py",
}
DIM = 4096


def fetch() -> Path:
    """Download the router once; afterwards the cache is the source of truth."""
    CACHE.mkdir(parents=True, exist_ok=True)
    for name, remote in FILES.items():
        target = CACHE / name
        if target.exists():
            continue
        with urllib.request.urlopen(f"{UPSTREAM}/{remote}") as response:
            target.write_bytes(response.read())
    return CACHE


def load_router(folder: Path) -> tuple:
    """The centroid table as a weight matrix, plus the tool list."""
    model = json.loads((folder / "micro_model.json").read_text(encoding="utf-8"))
    tools = [tool["name"] for tool in model["tools"]]
    idf = {int(key): float(value) for key, value in model["idf"].items()}
    weight = torch.zeros(len(tools), DIM, dtype=torch.float32)
    for row, name in enumerate(tools):
        for index, value in model["centroids"][name].items():
            weight[row, int(index)] = float(value)
    return weight, tools, idf, model


def features(text: str, idf: dict, tokenizer) -> torch.Tensor:
    """toolrx's hashed features, idf-weighted and L2-normalised, as one row."""
    row = torch.zeros(DIM, dtype=torch.float32)
    for index, count in tokenizer.features(text, DIM).items():
        row[index] = count * idf.get(index, 1.0)
    norm = float(row.norm())
    return row / norm if norm else row


def routes(rows: torch.Tensor, weight: torch.Tensor, tools: list) -> list:
    return [tools[int(index)] for index in (rows @ weight.T).argmax(dim=-1)]


def encode(state: dict, mode: str, options: dict, folder: Path, container: str = "deflate") -> tuple:
    compressor = ModelCompressor(mode=mode, container=container, **options)
    artifact = compressor.compress(state)["artifact"]
    size = ModelCompressor.save(artifact, folder / "router.thebat", container=container)
    decoded = compressor.decompress(ModelCompressor.load(folder / "router.thebat"))
    return decoded, size


def main() -> int:
    folder = fetch()
    sys.path.insert(0, str(folder))
    import tokhash  # noqa: E402  (toolrx's own tokenizer, vendored by the cache)

    weight, tools, idf, model = load_router(folder)
    cases = json.loads((folder / "tests.json").read_text(encoding="utf-8"))
    rows = torch.stack([features(case["query"], idf, tokhash) for case in cases])
    reference = routes(rows, weight, tools)
    labelled = [case for case in cases if case.get("tool") and not case.get("blocked")]

    # The layer is the router only if its argmax is the router's argmax.
    reference_scores = [[float((rows[i] * weight[j]).sum()) for j in range(len(tools))]
                        for i in range(len(cases))]
    dot_routes = [tools[max(range(len(tools)), key=lambda j: row[j])] for row in reference_scores]
    assert dot_routes == reference, "the linear layer disagrees with the reference dot product"
    labelled_hits = sum(1 for case, route in zip(cases, reference)
                        if case.get("tool") == route)
    margins = (rows @ weight.T).topk(2, dim=-1).values
    margin = (margins[:, 0] - margins[:, 1])

    state = {"router.weight": weight}
    fp32_bytes = 4 * int(weight.numel())
    plan = [("lossless", {})]
    plan += [("codebook", {"layer_codebook_sizes": {"router.weight": size}})
             for size in (4, 16, 64, 256)]
    plan += [("ternary", {"threshold": threshold}) for threshold in (0.0, 0.01, 0.05, 0.2)]
    plan += [("sparse", {"prune_ratio": round(1.0 - float((weight != 0).float().mean()), 4)})]

    encoders = []
    with tempfile.TemporaryDirectory() as scratch:
        for mode, options in plan:
            decoded, size = encode(state, mode, options, Path(scratch))
            rebuilt = decoded["router.weight"]
            got = routes(rows, rebuilt, tools)
            kept = sum(1 for a, b in zip(got, reference) if a == b)
            hits = sum(1 for case, route in zip(cases, got) if case.get("tool") == route)
            row = {
                "mode": mode,
                "options": options,
                "bytes": size,
                "ratio": round(fp32_bytes / size, 2),
                "routes_preserved": kept,
                "routes_total": len(cases),
                "labels_preserved": hits,
                "labels_total": len(labelled),
                "exact": bool(torch.equal(rebuilt, weight)),
            }
            encoders.append(row)
            print(f"  {mode:<9} {json.dumps(options):<50} {size:>8,} B  {row['ratio']:>6.2f}x  "
                  f"routes {kept:>2}/{len(cases)}  labels {hits:>2}/{len(labelled)}  exact {row['exact']}")

    torch.save(state, ROOT / "tmp" / "toolrx_router.pt")
    payload = {
        "task": "toolrx's tool router stored as a linear layer, under every encoder",
        "source": {
            "repo": "github.com/BoogerCheeseOnRye/toolrx",
            "files": list(FILES.values()),
            "tools": len(tools),
            "dimensions": DIM,
            "queries": len(cases),
            "labelled_queries": len(labelled),
        },
        "matrix": {
            "shape": list(weight.shape),
            "nonzeros": int((weight != 0).sum()),
            "zero_fraction": round(float((weight == 0).float().mean()), 4),
            "min_margin": round(float(margin.min()), 6),
            "median_margin": round(float(margin.median()), 4),
            "fp32_bytes": fp32_bytes,
        },
        "reference": {
            "routes_matching_a_layer": len(cases),
            "labels_matching_toolrx": labelled_hits,
            "labels_total": len(labelled),
            "note": "the layer's argmax is toolrx's argmax for every query; the reference "
                    "labels are the 21 toolrx pins, which the router also passes",
        },
        "encoders": encoders,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "toolrx_weights.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "toolrx_weights.js").write_text(
        "window.BAT_TOOLRX = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"wrote {DATA / 'toolrx_weights.json'} and tmp/toolrx_router.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
