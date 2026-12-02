#!/usr/bin/env python3
"""Rebuild the paper's "Changes in this version" list from its §5.x sections.

The list is one entry per section added since v2 (§5.18 onward), in reading order. It is
generated rather than hand-maintained: the hand-written version was still saying
"everything below is new in v3" and stopped at §5.32 while the paper ran to §5.106,
because nothing tied the list to the document. The section headings supply the text, and
docs/history.md has to mention every section, so a section cannot be added to the paper
without a record of what it measured.

Usage:
    python scripts/changelog.py           # rewrite the block in docs/paper.html
    python scripts/changelog.py --check   # exit 1 if the page is out of date
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper.html"
HISTORY = ROOT / "docs" / "history.md"

FIRST = 18  # §5.18 is the first section added after v2
START = "<!-- changelog:start -->"
END = "<!-- changelog:end -->"
RANGE_START = '<span class="changelog-range">'
RANGE_END = "</span>"


def sections(paper: str):
    """Every §5.x heading in reading order, as (number, title)."""
    found = []
    for match in re.finditer(r"<h([23])>5\.(\d+) (.*?)</h\1>", paper, re.S):
        title = re.sub(r"\s+", " ", match.group(3)).strip()
        found.append((int(match.group(2)), title))
    return found


def entries(paper: str, history: str):
    """One changelog line per section since v2, refusing any section history omits."""
    lines = []
    for number, title in sections(paper):
        if number < FIRST:
            continue
        if f"§5.{number}" not in history:
            raise ValueError(f"§5.{number} has no entry in docs/history.md")
        lines.append(f'<li><strong>§5.{number}</strong> — {title}.</li>')
    return lines


def changelog_block(paper: str, history: str) -> str:
    """The marked block the page should carry, so a test can compare it with the page."""
    body = "\n".join(f"        {line}" for line in entries(paper, history))
    return f"{START}\n      <ul>\n{body}\n      </ul>\n      {END}"


def replace_block(paper: str, block: str) -> str:
    """Swap the marked block in place, leaving the rest of the page alone."""
    start = paper.index(START)
    end = paper.index(END) + len(END)
    return paper[:start] + block + paper[end:]


def changelog_range(paper: str) -> str:
    """The endpoints the intro sentence quotes, from the sections the list covers."""
    numbers = [number for number, _ in sections(paper) if number >= FIRST]
    return f"§5.{numbers[0]} to §5.{numbers[-1]}"


def replace_range(paper: str, text: str) -> str:
    """Swap the quoted endpoints in place, so the sentence cannot outlive the list."""
    start = paper.index(RANGE_START) + len(RANGE_START)
    end = paper.index(RANGE_END, start)
    return paper[:start] + text + paper[end:]


def rewrite(paper: str, history: str) -> str:
    """The page with both the list and the endpoints in its intro brought up to date."""
    paper = replace_block(paper, changelog_block(paper, history))
    return replace_range(paper, changelog_range(paper))


def main(argv) -> int:
    paper = PAPER.read_text(encoding="utf-8")
    history = HISTORY.read_text(encoding="utf-8")
    updated = rewrite(paper, history)
    if "--check" in argv:
        if updated != paper:
            print("docs/paper.html's changelog is out of date; run scripts/changelog.py")
            return 1
        print("changelog up to date")
        return 0
    PAPER.write_text(updated, encoding="utf-8")
    print(f"wrote {len(entries(paper, history))} entries to {PAPER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
