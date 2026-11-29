"""Integrity checks on the real-model benchmark data.

The numbers in docs/data/realmodel.json come from a checkout of mandala-gnn that
this repository does not vendor, so these tests check the committed summary for
internal consistency rather than re-running the benchmark. Section 5.14 quotes
exactly the relations asserted here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "realmodel.json"
JS = ROOT / "docs" / "data" / "realmodel.js"

pytestmark = pytest.mark.skipif(not DATA.exists(), reason="no real-model data committed")


def load():
    return json.loads(DATA.read_text(encoding="utf-8"))


def rows(model):
    return model["rows"] + model["sparse_rows"]


def test_source_is_traceable():
    data = load()
    assert [model["id"] for model in data["models"]] == ["main-chart", "synth-gnn"]
    assert {model["params"] for model in data["models"]} == {405374}
    assert {model["tensors"] for model in data["models"]} == {225}
    assert data["source"]["repo"] == "BoogerCheeseOnRye/mandala-gnn"
    assert len(data["source"]["commit"]) == 40
    assert data["source"]["commit"] != "unknown"


def test_byte_accounting_adds_up():
    for model in load()["models"]:
        fp32 = 4 * model["params"]
        assert model["fp32_bytes"] == fp32
        for row in rows(model):
            assert row["payload_bytes"] + row["overhead_bytes"] == pytest.approx(
                row["archive_bytes"], abs=2
            )
            assert row["ratio_vs_fp32"] == pytest.approx(
                fp32 / row["archive_bytes"], rel=1e-3
            )
            assert 0 < row["payload_bytes"] < row["archive_bytes"]


def test_container_overhead_is_the_limit():
    """Section 5.14: framing is roughly constant while the payload follows tau."""
    for model in load()["models"]:
        for row in model["rows"]:
            share = row["overhead_bytes"] / row["archive_bytes"]
            assert share > 0.45
        overheads = [row["overhead_bytes"] for row in model["rows"]]
        assert max(overheads) - min(overheads) < 0.01 * overheads[0]
        payloads = [row["payload_bytes"] for row in model["rows"]]
        assert payloads[-1] < payloads[0]


def test_thresholds_are_monotone_in_sparsity():
    for model in load()["models"]:
        sparsities = [row["sparsity"] for row in model["rows"]]
        assert sparsities == sorted(sparsities)


def test_quantisation_hurts_more_than_matched_noise():
    """The noise control: random error of the same RMSE moves the model less."""
    for model in load()["models"]:
        for row in rows(model):
            assert 0 < row["noise_drift"] < row["output_drift"]
            assert row["output_drift"] / row["noise_drift"] <= 3.0


def test_js_twin_matches_json():
    prefix = "window.BAT_REALMODEL = "
    text = JS.read_text(encoding="utf-8")
    assert text.startswith(prefix)
    assert json.loads(text[len(prefix):].strip().rstrip(";")) == load()
