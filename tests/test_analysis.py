"""Tests for the analytic model behind the paper, and for the generated docs.

The analytic tests are the ones that keep the paper honest: they assert that the
closed-form claims made in docs/paper.html hold for the shipped codec.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from analysis import (
    bit_budget,
    channel_optimal_scale,
    cosine_similarity,
    entropy,
    entropy_bounds,
    huffman_efficiency,
    rmse,
    scale_ablation,
    ternary_rmse,
    ternary_squared_error,
)
from quantization import OneBitQuantizer
from weight_sharing import HuffmanCoder, ModelCompressor

ROOT = Path(__file__).resolve().parents[1]


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16))


# ---------------------------------------------------------------- analytics


def test_scale_is_least_squares_optimal_without_pruning():
    torch.manual_seed(0)
    weight = torch.randn(16, 64)
    ternary, scale = OneBitQuantizer(0.0).quantize_tensor(weight)

    optimal = channel_optimal_scale(weight, ternary)
    assert torch.allclose(optimal, scale, rtol=1e-5, atol=1e-7)

    ablation = scale_ablation(weight, ternary, scale)
    assert ablation["improvement_percent"] == pytest.approx(0.0, abs=1e-4)


def test_least_squares_scale_never_increases_error():
    torch.manual_seed(1)
    weight = torch.randn(16, 64)
    ternary, scale = OneBitQuantizer(0.3).quantize_tensor(weight)

    ablation = scale_ablation(weight, ternary, scale)
    assert ablation["rmse_least_squares"] <= ablation["rmse_stored"] + 1e-9


def test_squared_error_matches_dequantised_tensor():
    torch.manual_seed(2)
    weight = torch.randn(8, 32)
    quantizer = OneBitQuantizer(0.0)
    ternary, scale = quantizer.quantize_tensor(weight)

    predicted = ternary_squared_error(weight, ternary, scale)
    rebuilt = quantizer.dequantize(ternary, scale)
    measured = float((weight.to(torch.float64) - rebuilt.to(torch.float64)).pow(2).sum())

    assert predicted == pytest.approx(measured, rel=1e-9)


def test_uniform_weights_match_closed_form_corollary():
    """Corollary 2: for U(-a, a) the RMSE is a/(2*sqrt(3)) and cosine is sqrt(3)/2."""
    torch.manual_seed(3)
    weight = torch.rand(4, 20000) * 2 - 1  # U(-1, 1): a = 1, sigma = 1/sqrt(3)
    quantizer = OneBitQuantizer(0.0)
    ternary, scale = quantizer.quantize_tensor(weight)

    assert ternary_rmse(weight, ternary, scale) == pytest.approx(
        1 / (2 * math.sqrt(3)), rel=0.01
    )
    rebuilt = quantizer.dequantize(ternary, scale)
    assert cosine_similarity(weight, rebuilt) == pytest.approx(
        math.sqrt(3) / 2, rel=0.005
    )


def test_entropy_and_bounds_are_consistent():
    symbols = np.array([0] * 90 + [1] * 10)

    assert entropy(symbols, 2) == pytest.approx(-0.1 * math.log2(0.1) - 0.9 * math.log2(0.9))

    bounds = entropy_bounds(symbols, 2)
    assert bounds["symbols"] == 100
    assert bounds["lower_bound_bits"] == pytest.approx(100 * bounds["entropy_bits"])
    assert bounds["upper_bound_bits"] == pytest.approx(100 * (bounds["entropy_bits"] + 1))
    assert bounds["lower_bound_bits"] < bounds["upper_bound_bits"]


def test_ternary_entropy_formula_from_paper():
    """H(p0) = h(p0) + (1 - p0) for symmetric ternary symbols."""
    for p0 in (0.05, 0.2, 0.5, 0.9):
        count = 100_000
        zeros = int(round(p0 * count))
        rest = count - zeros
        symbols = np.concatenate(
            [
                np.zeros(zeros, dtype=np.int64),
                np.ones(rest // 2, dtype=np.int64),
                np.full(rest - rest // 2, 2, dtype=np.int64),
            ]
        )
        expected = entropy(symbols, 3)
        binary = -p0 * math.log2(p0) - (1 - p0) * math.log2(1 - p0)
        assert expected == pytest.approx(binary + (1 - p0), abs=2e-3)


def test_huffman_bounds_hold_for_archive_layers():
    model = make_model()
    artifact = ModelCompressor(mode="ternary", threshold=0.1).compress(model)["artifact"]

    checked = 0
    for layer in artifact["layers"].values():
        if layer["kind"] == "raw":
            continue
        coder = HuffmanCoder(layer["code_lengths"])
        count = int(torch.as_tensor(layer["shape"]).prod().item())
        symbols = coder.decode(layer["data"], layer["nbits"], count)
        stats = huffman_efficiency(symbols, layer["nbits"], 3)

        assert stats["lower_bound_bits"] - 1e-6 <= stats["achieved_bits"]
        assert stats["achieved_bits"] <= stats["upper_bound_bits"] + 1e-6
        assert stats["achieved_bits"] >= count  # one bit per symbol, at minimum
        checked += 1
    assert checked == 2


def test_bit_budget_components_sum_to_measured_size():
    model = make_model()
    artifact = ModelCompressor(mode="ternary", threshold=0.2).compress(model)["artifact"]
    budget = bit_budget(artifact)

    assert budget["total"] == ModelCompressor.artifact_bytes(artifact) * 8
    payload = (
        budget["codes"]
        + budget["scales"]
        + budget["codebooks"]
        + budget["code_length_tables"]
        + budget["raw_tensors"]
    )
    assert budget["container"] == max(budget["total"] - payload, 0)
    assert payload <= budget["total"]
    assert budget["raw_tensors"] > 0  # biases are stored verbatim


def test_rmse_and_cosine_helpers_on_known_vectors():
    original = torch.tensor([1.0, -2.0, 3.0])
    rebuilt = torch.tensor([1.0, -2.0, 1.0])

    assert rmse(original, rebuilt) == pytest.approx((4 / 3) ** 0.5)
    assert cosine_similarity(original, rebuilt) < 1.0
    assert cosine_similarity(original, original) == pytest.approx(1.0)
    # Identical zero tensors have no direction but are reproduced exactly.
    assert cosine_similarity(torch.zeros(3), torch.zeros(3)) == 1.0


# -------------------------------------------------------------------- docs


def test_docs_assets_exist():
    for name in (
        "index.html",
        "paper.html",
        "visualize.html",
        "style.css",
        "charts.js",
        "data/results.json",
        "data/results.js",
    ):
        path = ROOT / "docs" / name
        assert path.is_file(), f"missing docs asset: {name}"
        assert path.stat().st_size > 0


def test_pages_link_the_shared_assets():
    for name in ("index.html", "paper.html", "visualize.html"):
        html = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert 'href="style.css"' in html
    for name in ("paper.html", "visualize.html"):
        html = (ROOT / "docs" / name).read_text(encoding="utf-8")
        assert 'src="charts.js"' in html, name
    visualize = (ROOT / "docs" / "visualize.html").read_text(encoding="utf-8")
    assert 'src="data/results.js"' in visualize
    assert 'src="charts.js"' in visualize


def test_paper_is_self_contained_and_cites_sources():
    html = (ROOT / "docs" / "paper.html").read_text(encoding="utf-8")
    assert "abstract" in html.lower()
    for phrase in (
        "Proposition 1",
        "Corollary 1",
        "Corollary 2",
        "rate floor",
        "References",
    ):
        assert phrase in html
    assert "Deep Compression" in html
    # Tables must render without JavaScript.
    assert html.count("<table>") >= 6


def test_generated_results_are_complete_and_verified():
    payload = json.loads((ROOT / "docs" / "data" / "results.json").read_text())
    assert payload["runs"], "no measured runs committed"
    assert len(payload["models"]) >= 2
    assert payload["environment"]["torch"]

    for run in payload["runs"]:
        assert run["archive_bytes"] > 0
        assert run["ratio"] > 0
        assert 0.0 <= run["cosine"] <= 1.0
        assert run["bit_budget"]["total"] == run["archive_bytes"] * 8
        assert run["layers"], "per-tensor data missing"
        assert all(run["checks"].values()), run["label"] + " failed a check"

    labels = {(run["model"], run["label"]) for run in payload["runs"]}
    assert len(labels) == len(payload["runs"])


def test_results_js_matches_results_json():
    json_text = (ROOT / "docs" / "data" / "results.json").read_text()
    js_text = (ROOT / "docs" / "data" / "results.js").read_text()
    prefix = "window.BAT_RESULTS = "
    assert js_text.startswith(prefix)

    embedded = json.loads(js_text[len(prefix):].strip().rstrip(";"))
    payload = json.loads(json_text)
    assert embedded["runs"] == payload["runs"]
    assert embedded["models"] == payload["models"]
