#!/usr/bin/env python3
"""The edge writer shipped as a module, measured against the archive on the nine machines.

§5.94 measured a deflated edge list and §5.98 restated the arc against it, both without shipping the
format. ``netlist_edges.py`` is that format with a header and a decoder, so this probe runs the nine
machines of Table 99 through it and through the ternary archive, asserts every round trip, and reports
what the fix is worth.

The number differs from Table 108's sparse column by the archive's own header: §5.94's probe deflated
a bare stream, this one writes a magic, a JSON header and a length prefix per tensor, which costs
about a hundred bytes a machine.

Writes docs/data/netlist_writer.json (with a .js twin).

Usage:
    python scripts/netlist_writer.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import netlist_edges  # noqa: E402
from gate_netlist import encode  # noqa: E402
from price_machines import circuits  # noqa: E402

DATA = ROOT / "docs" / "data"


def main() -> int:
    print(f"{'machine':<30}{'conn':>7}{'archive':>9}{'module':>9}{'÷':>7}{'exact':>7}")
    rows: list = []
    started = time.time()
    with tempfile.TemporaryDirectory() as scratch:
        folder = Path(scratch)
        for name, section, net in circuits():
            matrix = net.matrix()
            connections = int((matrix != 0).sum())
            _, size = encode({"gates": matrix}, "ternary", {"threshold": 0.0}, folder)
            path = folder / "gates.batedges"
            written = netlist_edges.save({"gates": matrix}, path)
            restored = netlist_edges.load(path)["gates"]
            exact = bool(torch.equal(restored, matrix))
            assert exact, f"{name}: round trip failed"
            rows.append({
                "name": name,
                "section": section,
                "rows": len(net.rows),
                "entries": int(matrix.numel()),
                "connections": connections,
                "fp32_bytes": int(matrix.numel()) * 4,
                "archive": size,
                "module": written,
                "archive_over_module": round(size / written, 2),
                "fp32_over_module": round(int(matrix.numel()) * 4 / written, 1),
                "exact": exact,
            })
            row = rows[-1]
            print(f"{name:<30}{connections:>7}{size:>9,}{written:>9,}"
                  f"{row['archive_over_module']:>7}{'yes' if exact else 'NO':>7}")
    elapsed = time.time() - started

    totals = {key: sum(row[key] for row in rows)
              for key in ("fp32_bytes", "archive", "module", "connections")}
    saved = 100 * (1 - totals["module"] / totals["archive"])
    bare = json.loads((DATA / "netlist_machines.json").read_text(encoding="utf-8"))
    header = totals["module"] - bare["totals"]["edge_list"]
    print(f"\nnine machines: {totals['archive']:,} B archived, {totals['module']:,} B as edges "
          f"({round(saved, 1)}% less)")
    print(f"against fp32: {round(totals['fp32_bytes'] / totals['module'], 1)}×, "
          f"against the archive: {round(totals['archive'] / totals['module'], 2)}×")
    print(f"the header and length prefixes cost {header:,} B over Table 108's bare "
          f"{bare['totals']['edge_list']:,} B")
    print(f"{round(elapsed, 1)} s")

    payload = {
        "task": "the edge writer of netlist_edges.py against the ternary archive, nine machines",
        "note": "every machine saved, loaded and compared exactly; the module writes a magic, a "
                "JSON header and one deflated stream per tensor, which is what differs from "
                "Table 108's headerless probe",
        "totals": totals,
        "saved_percent": round(saved, 1),
        "archive_over_module": round(totals["archive"] / totals["module"], 2),
        "fp32_over_module": round(totals["fp32_bytes"] / totals["module"], 1),
        "header_bytes": header,
        "bare_streams": bare["totals"]["edge_list"],
        "seconds": round(elapsed, 2),
        "machines": rows,
    }
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "netlist_writer.json").write_text(json.dumps(payload, indent=2) + "\n",
                                              encoding="utf-8")
    (DATA / "netlist_writer.js").write_text(
        "window.BAT_NETLIST_WRITER = " + json.dumps(payload) + ";\n", encoding="utf-8"
    )
    print(f"\nwrote {DATA / 'netlist_writer.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
