"""Integrity checks for the 2025-2026 literature probe data.

The numbers in Table 8 and Table 9 of the paper come from
``scripts/literature_probe.py``. These tests check that the committed data file
still covers every configuration the paper claims, so a stale dataset cannot
quietly contradict the text.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "literature.json"
JS = ROOT / "docs" / "data" / "literature.js"
DELTAS = [1e-4, 1e-3, 1e-2, 5e-2, 1e-1]


def load() -> dict:
    return json.loads(DATA.read_text())


def test_probe_covers_both_models() -> None:
    assert [model["id"] for model in load()["models"]] == ["mlp_random", "mlp_trained"]


def test_order_rows_are_complete() -> None:
    for model in load()["models"]:
        rows = model["order"]["rows"]
        assert len(rows) == 4
        for row in rows:
            assert row["prune_ratio"] in (0.5, 0.75)
            assert row["threshold"] in (0.1, 0.3)
            for order in ("prune_first", "quantize_first"):
                entry = row["orders"][order]
                assert 0.0 < entry["cosine"] <= 1.0
                assert entry["bits_per_weight"] > 0
            # The paper's claim is that the two orders nearly agree.
            assert abs(row["delta_cosine"]) < 0.05


def test_edit_rows_cover_every_delta() -> None:
    for model in load()["models"]:
        edit = model["edit"]
        assert edit["resolution"] > 0
        assert [row["delta"] for row in edit["rows"]] == DELTAS
        for row in edit["rows"]:
            assert 0.0 <= row["codes_changed_fraction"] <= 1.0
            assert 0.0 <= row["residual_error"]
            assert row["layer_rewrite_bytes"] > 0
            assert row["encode_ms"] > 0


def test_small_edits_are_lost_in_ternary_storage() -> None:
    """The paper's headline claim about editing: sub-scale edits vanish."""
    for model in load()["models"]:
        smallest = model["edit"]["rows"][0]
        assert smallest["codes_changed_fraction"] == 0.0
        assert smallest["relative_residual"] > 0.95


def test_js_twin_matches_json() -> None:
    prefix = "window.BAT_LITERATURE = "
    text = JS.read_text()
    assert text.startswith(prefix)
    assert json.loads(text[len(prefix) :].strip().rstrip(";")) == load()
