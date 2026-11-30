#!/usr/bin/env python3
"""Build the points for the paper's rate-accuracy and rate-time scatter figures.

Every point comes from a measured JSON file, never from prose: the frontier arms from
docs/data/conv_dominant{,_s1,_s2}.json (three-seed means), the codebook sweep from
docs/data/codebook_sweep_means.json, and the decode costs from docs/data/decode_speed.json.
Each arm carries two ratios — zip, which the tables are measured in, and deflate, which the
CLI ships — so the figure can show what the container choice is worth per point.

Writes docs/data/frontier.json and docs/data/frontier.js.

Usage:
    python scripts/frontier_points.py
"""
from __future__ import annotations

import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"

FAMILIES = {
    "codebook": "#1f3a5f",
    "ternary": "#a8622a",
    "sparse": "#3f7d5a",
    "trained": "#7a4b8f",
    "baseline": "#8a8a8a",
}


def three_seed_means() -> list:
    seeds = [json.loads((DATA / f"conv_dominant{tag}.json").read_text())
             for tag in ("", "_s1", "_s2")]
    rows = []
    for index, first in enumerate(seeds[0]["rows"]):
        setting = first["setting"]
        deltas = [seed["rows"][index]["delta_points"] for seed in seeds]
        zip_ratios = [seed["rows"][index]["ratio"] for seed in seeds]
        deflates = [seed["rows"][index].get("bytes_by_container", {}).get("deflate", {}).get("ratio")
                    for seed in seeds]
        deflates = [value for value in deflates if value]
        family = ("baseline" if setting == "uncompressed"
                  else "trained" if "trained" in setting
                  else "sparse" if setting.startswith("sparse")
                  else "ternary" if setting.startswith("ternary")
                  else "codebook")
        rows.append({
            "label": setting,
            "family": family,
            "model": "conv-dominant",
            "zip_ratio": round(sum(zip_ratios) / len(zip_ratios), 2),
            "deflate_ratio": round(sum(deflates) / len(deflates), 2) if deflates else None,
            "delta_points": round(sum(deltas) / len(deltas), 2),
            "color": FAMILIES[family],
        })
    return rows


def sweep_points() -> list:
    means = json.loads((DATA / "codebook_sweep_means.json").read_text())
    return [{
        "label": f"codebook {row['codebook_size']}",
        "family": "codebook",
        "model": "conv-dominant",
        "zip_ratio": row["zip_ratio"],
        "deflate_ratio": row["deflate_ratio"],
        "delta_points": row["delta_points"],
        "color": FAMILIES["codebook"],
    } for row in means["rows"]]


def time_points() -> list:
    payload = json.loads((DATA / "decode_speed.json").read_text())
    points = []
    for model in payload["models"]:
        for row in model["modes"]:
            points.append({
                "label": f"{model['model']} · {row['mode']}",
                "model": model["model"],
                "mode": row["mode"],
                "ratio": row["archive_ratio"],
                "flat_ratio": row["flat_archive_ratio"],
                "decompress_ms": row["decompress_ms"],
                "flat_decompress_ms": row["flat_decompress_ms"],
            })
    return points


OFF_CHART = -6.0


def main() -> None:
    points = three_seed_means() + sweep_points()
    seen = set()
    plotted, off_chart = [], []
    for point in points:
        key = (round(point["zip_ratio"], 2), round(point["delta_points"], 2))
        if key in seen:
            continue
        seen.add(key)
        # Arms below -6 points are real and measured, but drawing them would flatten the
        # axis the useful frontier lives on, so they go in the caption with their numbers.
        (off_chart if point["delta_points"] < OFF_CHART else plotted).append(point)
    payload = {
        "generated_by": "scripts/frontier_points.py",
        "note": "rate against accuracy for every measured arm of the conv-dominant model; "
                "zip_ratio is the container the tables use, deflate_ratio the one the CLI ships",
        "off_chart_floor": OFF_CHART,
        "rate_accuracy": plotted,
        "off_chart": off_chart,
        "rate_time": time_points(),
    }
    (DATA / "frontier.json").write_text(json.dumps(payload, indent=2) + "\n")
    (DATA / "frontier.js").write_text("window.BAT_FRONTIER = " + json.dumps(payload) + ";\n")
    print(f"wrote {len(plotted)} plotted points, {len(off_chart)} off-chart, "
          f"{len(payload['rate_time'])} time points")


if __name__ == "__main__":
    main()
