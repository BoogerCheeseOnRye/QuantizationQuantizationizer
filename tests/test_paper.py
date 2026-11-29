"""Structural checks on the paper page.

Table numbering drifted once when new sections were inserted ahead of section 6;
these tests make that class of error visible immediately.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper.html"


def captions() -> list:
    html = PAPER.read_text(encoding="utf-8")
    return [int(n) for n in re.findall(r"<strong>Table (\d+)\.</strong>", html)]


def test_tables_are_numbered_in_reading_order():
    numbers = captions()
    assert numbers == list(range(1, len(numbers) + 1))


def test_every_table_reference_has_a_caption():
    html = PAPER.read_text(encoding="utf-8")
    referenced = {int(n) for n in re.findall(r"Table (\d+)", html)}
    assert referenced <= set(captions())


def test_no_renumbering_placeholders_left():
    assert "TMP-" not in PAPER.read_text(encoding="utf-8")


def test_every_table_row_has_a_cell_for_every_column():
    """A row that is one cell short renders its values under the wrong headers."""
    html = PAPER.read_text(encoding="utf-8")
    for table in re.findall(r"<table>.*?</table>", html, re.S):
        caption = re.search(r"<caption>.*?<strong>(.*?)</strong>", table, re.S)
        label = caption.group(1) if caption else "untitled table"
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)
        header = len(re.findall(r"<th", rows[0]))
        occupied = []
        for row in rows[1:]:
            cells = len(re.findall(r"<td", row))
            assert cells + len(occupied) == header, (
                f"{label}: row has {cells} cells plus {len(occupied)} carried, "
                f"expected {header}"
            )
            occupied = [left - 1 for left in occupied if left - 1 > 0]
            occupied += [
                int(n) - 1 for n in re.findall(r'rowspan="(\d+)"', row)
                if int(n) - 1 > 0
            ]
