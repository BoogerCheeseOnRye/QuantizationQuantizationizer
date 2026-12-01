#!/usr/bin/env python3
"""What the price was missing, and two archives §5.101 had already seen.

§5.101 fitted a ratio on the nine machines and then quoted its error over eighteen circuits,
nine of which were held out — except that two of the held-out nine, the 8-bit adder and the
4-bit multiplier, are also machines and were in the fit. This script refits without them, so
the held-out set is seven circuits the price never saw, and reports what that costs.

It then tests the term §5.101 said was missing: a number about the stream's content that the
encoder can compute before compressing anything. The obvious one is the stream's own order-1
entropy — the price §5.95 put under the sparse format — and it needs one pass over bytes that
are already in memory.

Four price forms, each the measured 109 B floor plus the raw length times a rate:
    A  already-§5.101   header + raw × (a + b × log10 raw)
    B  the entropy floor  header + raw × H1 / 8
    C  entropy, fitted    header + raw × (a + b × H1)
    E  order-0 instead     header + raw × (a + b × H0)
Every archive is written through netlist_edges.py, read back and compared to its matrix.

Writes docs/data/price_entropy.json (with a .js twin).

Usage:
    python scripts/price_entropy.py
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import zlib
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import netlist_edges  # noqa: E402
from price_edges import held_out  # noqa: E402
from price_machines import circuits as machines  # noqa: E402

DATA = ROOT / "docs" / "data"


def entropy(stream: bytes, order: int) -> float:
    """Bits per byte of a stream under an order-0 or order-1 model."""
    if not stream:
        return 0.0
    if order == 0:
        counts = Counter(stream)
        total = len(stream)
        return -sum(count / total * math.log2(count / total) for count in counts.values())
    pair = Counter(zip(b"\x00" + stream[:-1], stream))
    context = Counter(b"\x00" + stream[:-1])
    return -sum(count / len(stream) * math.log2(count / context[previous])
                for (previous, _current), count in pair.items())


def measure(matrix: torch.Tensor, folder: Path) -> dict:
    raw = netlist_edges.encode_matrix(matrix)
    stream = zlib.compress(raw, netlist_edges.LEVEL)
    size = netlist_edges.save({"gates": matrix}, folder / "gates.batedges")
    assert torch.equal(netlist_edges.load(folder / "gates.batedges")["gates"], matrix)
    return {"connections": int((matrix != 0).sum()), "rows": int((matrix != 0).any(dim=1).sum()),
            "raw": len(raw), "deflated": len(stream), "bytes": size,
            "entropy1": round(entropy(raw, 1), 4), "entropy0": round(entropy(raw, 0), 4)}


def line(points, x_of, y_of) -> tuple:
    mean_x = sum(x_of(point) for point in points) / len(points)
    mean_y = sum(y_of(point) for point in points) / len(points)
    spread = sum((x_of(point) - mean_x) ** 2 for point in points)
    slope = sum((x_of(point) - mean_x) * (y_of(point) - mean_y) for point in points) / spread
    return slope, mean_y - slope * mean_x


def errors(points, predict) -> dict:
    """Predicted against measured, as a percentage of the measured size.

    ``against_prediction`` repeats it with §5.101's denominator, which divided by the prediction, so
    the correction can be compared to the number that section published.
    """
    out = []
    for point in points:
        predicted = predict(point)
        out.append({"name": point["name"], "bytes": point["bytes"],
                    "predicted": round(predicted, 1),
                    "percent": round(100 * (predicted - point["bytes"]) / point["bytes"], 2),
                    "against_prediction": round(100 * (point["bytes"] - predicted) / predicted, 2)})
    values = [entry["percent"] for entry in out]
    against = [entry["against_prediction"] for entry in out]
    return {"mean_percent": round(sum(values) / len(values), 2),
            "worst_percent": round(max(abs(value) for value in values), 2),
            "mean_absolute_percent": round(sum(abs(value) for value in values) / len(values), 2),
            "against_prediction_mean": round(sum(against) / len(against), 2),
            "against_prediction_worst": round(max(abs(value) for value in against), 2),
            "points": out}


def main() -> int:
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        floor = netlist_edges.save({"gates": torch.zeros(1, 1)}, folder / "empty.batedges")
        fitted = [dict(name=name, family="machine", **measure(net.matrix(), folder))
                  for name, _s, net in machines()]
        tested = [dict(name=name, family="circuit", **measure(net.matrix(), folder))
                  for name, net in held_out()]

    shared = sorted({point["name"] for point in fitted} & {point["name"] for point in tested})
    print(f"floor {floor} B; shared between the two families: {', '.join(shared)}")

    # The correction: the fit no longer contains anything the test set contains.
    fit_machines = [point for point in fitted if point["name"] not in shared]
    test_circuits = [point for point in tested if point["name"] not in shared]
    # The other direction, which has no overlap at all.
    all_points = fitted + tested

    print(f"\n{'name':<30}{'family':>9}{'raw':>7}{'H1':>6}{'H0':>6}{'defl':>7}{'bytes':>7}")
    for point in all_points:
        print(f"{point['name']:<30}{point['family']:>9}{point['raw']:>7}"
              f"{point['entropy1']:>6.2f}{point['entropy0']:>6.2f}"
              f"{point['deflated']:>7}{point['bytes']:>7}")

    forms = {}
    # A: §5.101's ratio line, refitted on the seven machines the circuits do not contain.
    slope, intercept = line(fit_machines, lambda p: math.log10(p["raw"]),
                            lambda p: p["deflated"] / p["raw"])
    forms["A"] = {
        "name": "header + raw × (a + b × log10 raw)",
        "fit": {"a": round(intercept, 4), "b": round(slope, 4)},
        "predict": lambda p, a=intercept, b=slope: floor + p["raw"] * (a + b * math.log10(p["raw"])),
    }
    # B: the order-1 entropy as a rate, with nothing fitted.
    forms["B"] = {
        "name": "header + raw × H1 / 8",
        "fit": {},
        "predict": lambda p: floor + p["raw"] * p["entropy1"] / 8,
    }
    # C: the same, with the rate's scale and offset fitted.
    slope, intercept = line(fit_machines, lambda p: p["entropy1"],
                            lambda p: p["deflated"] / p["raw"])
    forms["C"] = {
        "name": "header + raw × (a + b × H1)",
        "fit": {"a": round(intercept, 4), "b": round(slope, 4)},
        "predict": lambda p, a=intercept, b=slope: floor + p["raw"] * (a + b * p["entropy1"]),
    }
    # E: order-0, to see whether the context in H1 is doing any work.
    slope, intercept = line(fit_machines, lambda p: p["entropy0"],
                            lambda p: p["deflated"] / p["raw"])
    forms["E"] = {
        "name": "header + raw × (a + b × H0)",
        "fit": {"a": round(intercept, 4), "b": round(slope, 4)},
        "predict": lambda p, a=intercept, b=slope: floor + p["raw"] * (a + b * p["entropy0"]),
    }

    report = {}
    for key, form in forms.items():
        out = errors(test_circuits, form["predict"])
        report[key] = {"fit": form["fit"], "form": form["name"],
                       "held_out": out["mean_percent"], "held_out_worst": out["worst_percent"],
                       "held_out_mape": out["mean_absolute_percent"],
                       "against_prediction_mean": out["against_prediction_mean"],
                       "against_prediction_worst": out["against_prediction_worst"],
                       "points": out["points"]}
        print(f"\n{key}: {form['name']}  fit {form['fit']}")
        print(f"   held out on {len(test_circuits)} circuits: mean {out['mean_percent']}%, "
              f"worst {out['worst_percent']}%, mean |error| {out['mean_absolute_percent']}%, "
              f"against the prediction mean {out['against_prediction_mean']}% "
              f"worst {out['against_prediction_worst']}%")
        for point in out["points"]:
            print(f"     {point['name']:<30}{point['bytes']:>6} B  predicted "
                  f"{point['predicted']:>7}  {point['percent']:>7}%")

    # Both directions over everything, for the forms that survive, so no reader has to trust one split.
    reverse = {}
    for key in ("A", "C"):
        form = forms[key]
        order = all_points
        out = errors(order, form["predict"])
        reverse[key] = {"mean_percent": out["mean_percent"], "worst_percent": out["worst_percent"],
                        "mean_absolute_percent": out["mean_absolute_percent"],
                        "points": out["points"]}
        print(f"\n{key} over all {len(order)} archives: mean {out['mean_percent']}%, "
              f"worst {out['worst_percent']}%")

    # The residual, by family, against what LZ77 can still copy: the ratio the entropy price misses.
    for point in all_points:
        point["entropy_price"] = round(floor + point["raw"] * point["entropy1"] / 8)
        point["deflate_over_floor_percent"] = round(
            100 * (point["deflated"] - (point["entropy_price"] - floor))
            / (point["entropy_price"] - floor), 2)

    # Does the gap between deflate and the order-1 floor track the matcher §5.97 measured?
    matcher = {}
    hybrid = DATA / "netlist_hybrid.json"
    if hybrid.exists():
        matcher = {circuit["name"]: circuit["match_fraction"]
                   for circuit in json.loads(hybrid.read_text(encoding="utf-8"))["circuits"]}
    pairs = [(matcher[point["name"]], point["deflate_over_floor_percent"])
             for point in tested if point["name"] in matcher]
    mean_x = sum(x for x, _y in pairs) / len(pairs)
    mean_y = sum(y for _x, y in pairs) / len(pairs)
    spread = math.sqrt(sum((x - mean_x) ** 2 for x, _y in pairs)
                       * sum((y - mean_y) ** 2 for _x, y in pairs))
    correlation = sum((x - mean_x) * (y - mean_y) for x, y in pairs) / spread
    print(f"\ngap over the order-1 floor against §5.97's match fraction: r = "
          f"{round(correlation, 3)} over {len(pairs)} circuits")
    for point in tested:
        if point["name"] in matcher:
            print(f"  {point['name']:<30}{point['deflated']:>6} B deflated, floor "
                  f"{point['entropy_price'] - floor:>6}, {point['deflate_over_floor_percent']:>7}%"
                  f"  match {matcher[point['name']]:.3f}")

    payload = {
        "task": "the price corrected for overlap, and priced from the stream's own entropy",
        "floor_bytes": floor,
        "shared_archives": shared,
        "forms": report,
        "both_directions": reverse,
        "matcher_correlation": {"r": round(correlation, 3), "points": len(pairs)},
        "archives": all_points,
        "note": "every archive written through netlist_edges.py, read back and compared to its "
                "matrix; H1 and H0 are the raw stream's order-1 and order-0 entropies in bits per "
                "byte; percent is predicted against measured, so positive means the price is high",
    }
    (DATA / "price_entropy.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    (DATA / "price_entropy.js").write_text(
        "window.BAT_PRICE_ENTROPY = " + json.dumps(payload) + ";\n", encoding="utf-8")
    print(f"\nwrote {DATA / 'price_entropy.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
