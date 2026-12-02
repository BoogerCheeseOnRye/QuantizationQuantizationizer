#!/usr/bin/env python3
"""The machines against the bar: the arc's ratios restated on the sparse format.

§5.94–§5.97 established that the best measured sparse format is a deflated edge list, that a coded
edge list is worse, and that a hybrid is worse still. Every ratio in §5.79–§5.88 was measured against
fp32 or against the lossless archive, so none of them says how much smaller the best available
encoding of the same machine is. This probe rebuilds the nine machines of Table 99 and puts all three
numbers beside each: the ternary archive, the deflated edge list, and fp32 at four bytes per entry.

Nothing here is new work on the codec. It is the same nine circuits the arc already measured, read
three ways, so that the numbers a reader would quote are the ones that survive the comparison.

Writes docs/data/netlist_machines.json (with a .js twin).

Usage:
    python scripts/netlist_machines.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from gate_netlist import encode  # noqa: E402
from netlist_baseline import edge_list  # noqa: E402
from price_machines import circuits  # noqa: E402

DATA = ROOT / "docs" / "data"


def main() -> int:
    print(f"{'machine':<30}{'conn':>7}{'fp32 B':>11}{'archive':>9}{'edge':>9}"
          f"{'archive÷edge':>14}{'fp32÷edge':>11}")
    rows: list = []
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, section, net in circuits():
            matrix = net.matrix()
            entries = int(matrix.numel())
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            edge = len(zlib.compress(edge_list(matrix), 9))
            fp32 = entries * 4
            rows.append({
                "name": name,
                "section": section,
                "rows": len(net.rows),
                "entries": entries,
                "connections": connections,
                "fp32_bytes": fp32,
                "archive": size,
                "edge_list": edge,
                "archive_over_edge": round(size / edge, 2),
                "fp32_over_archive": round(fp32 / size, 2),
                "fp32_over_edge": round(fp32 / edge, 2),
                "edge_bytes_per_connection": round(edge / connections, 3),
            })
            row = rows[-1]
            print(f"{name:<30}{connections:>7}{fp32:>11,}{size:>9,}{edge:>9,}"
                  f"{row['archive_over_edge']:>14}{row['fp32_over_edge']:>11}")
    elapsed = time.time() - started

    totals = {key: sum(row[key] for row in rows)
              for key in ("fp32_bytes", "archive", "edge_list", "connections")}
    print(f"\ntotal: fp32 {totals['fp32_bytes']:,} B, archive {totals['archive']:,} B, "
          f"sparse {totals['edge_list']:,} B")
    print(f"archive over sparse: {round(totals['archive'] / totals['edge_list'], 2)}× "
          f"({round(totals['archive'] / totals['connections'], 3)} against "
          f"{round(totals['edge_list'] / totals['connections'], 3)} B per connection)")
    print(f"fp32 over archive: {round(totals['fp32_bytes'] / totals['archive'], 1)}×, "
          f"fp32 over sparse: {round(totals['fp32_bytes'] / totals['edge_list'], 1)}×")
    print(f"{round(elapsed, 1)} s")

    payload = {
        "task": "the nine machines of Table 99 read three ways: fp32, the archive, a deflated edge list",
        "note": "same matrices as §5.89, rebuilt here; fp32 is four bytes per entry, the other two "
                "are lossless encodings of the same sign matrix",
        "totals": totals,
        "archive_over_sparse": round(totals["archive"] / totals["edge_list"], 2),
        "fp32_over_archive": round(totals["fp32_bytes"] / totals["archive"], 1),
        "fp32_over_sparse": round(totals["fp32_bytes"] / totals["edge_list"], 1),
        "seconds": round(elapsed, 2),
        "machines": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_machines.json").write_text(json.dumps(payload, indent=2) + "\n",
                                                encoding="utf-8")
    (DATA / "netlist_machines.js").write_text(
        "window.BAT_NETLIST_MACHINES = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_machines.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
