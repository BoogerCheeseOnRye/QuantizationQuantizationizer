"""The edge-list archive: it must round-trip exactly and refuse anything that is not a sign."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import netlist_edges  # noqa: E402


def matrix(rows: int, columns: int, entries: dict) -> torch.Tensor:
    tensor = torch.zeros(rows, columns)
    for (row, column), value in entries.items():
        tensor[row, column] = value
    return tensor


CASES = (
    matrix(1, 1, {}),
    matrix(1, 4, {(0, 0): 1.0}),
    matrix(3, 5, {(0, 0): 1.0, (1, 2): -1.0, (2, 4): 1.0}),
    matrix(4, 4, {(3, 0): -1.0}),          # a first non-empty row at index 3
    matrix(6, 3, {(0, 1): -1.0, (5, 2): 1.0}),
    torch.ones(8, 8) * -1.0,                # dense, every sign negative
)


@pytest.mark.parametrize("tensor", CASES)
def test_a_sign_matrix_round_trips_exactly(tensor: torch.Tensor) -> None:
    assert torch.equal(netlist_edges.decode_matrix(netlist_edges.encode_matrix(tensor)),
                       tensor)


@pytest.mark.parametrize("tensor", CASES)
def test_the_archive_round_trips_through_a_file(tensor: torch.Tensor, tmp_path: Path) -> None:
    path = tmp_path / "gates.batedges"
    written = netlist_edges.save({"gates": tensor}, path)
    assert written == path.stat().st_size
    restored = netlist_edges.load(path)["gates"]
    assert torch.equal(restored, tensor)
    assert restored.dtype == torch.float32


def test_the_header_names_each_tensor(tmp_path: Path) -> None:
    path = tmp_path / "two.batedges"
    first = matrix(2, 2, {(0, 1): 1.0})
    second = matrix(3, 1, {(2, 0): -1.0})
    netlist_edges.save({"a": first, "b": second}, path)
    state = netlist_edges.load(path)
    assert set(state) == {"a", "b"}
    assert torch.equal(state["a"], first) and torch.equal(state["b"], second)


def test_a_value_off_the_sign_grid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="signs"):
        netlist_edges.save({"gates": matrix(2, 2, {(0, 0): 0.5})}, tmp_path / "bad.batedges")


def test_an_integer_tensor_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="float"):
        netlist_edges.save({"gates": torch.ones(2, 2, dtype=torch.int64)},
                           tmp_path / "bad.batedges")


def test_a_foreign_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.batedges"
    path.write_bytes(b"NOTBATEDG" + bytes(20))
    with pytest.raises(ValueError, match="bat-edges"):
        netlist_edges.load(path)


def test_the_stream_is_smaller_than_the_dense_tensor() -> None:
    """A sparse sign matrix stores far below four bytes per entry."""
    tensor = matrix(64, 64, {(index, index): 1.0 for index in range(64)})
    stream = netlist_edges.encode_matrix(tensor)
    assert len(stream) < tensor.numel()
    assert len(stream) > 64  # and it still carries every connection


def test_a_descending_row_order_decodes() -> None:
    """§5.103: an odd row delta is −(δ >> 1) − 1, not −1, so rows may be written in any order."""
    stream = bytearray()
    for value in (12, 6, 3):
        stream += netlist_edges.varint(value)
    previous = 0
    for row, column in ((9, 5), (4, 2), (0, 1)):  # descending: deltas 9, −5, −4
        stream += netlist_edges.varint(netlist_edges.zigzag(row - previous))
        previous = row
        stream += netlist_edges.varint(1)
        stream += netlist_edges.varint(netlist_edges.zigzag(column) * 2 + 1)
    restored = netlist_edges.decode_matrix(bytes(stream))
    assert torch.equal(restored, matrix(12, 6, {(9, 5): 1.0, (4, 2): 1.0, (0, 1): 1.0}))
    assert sorted(restored.nonzero()[:, 0].tolist()) == [0, 4, 9]
    # Reading every odd delta as −1, the rule this replaces, put all three next to row 9.
    assert not restored[7].any() and not restored[8].any()
