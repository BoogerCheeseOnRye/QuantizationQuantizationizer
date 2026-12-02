"""Structural checks on the paper page.

Table numbering drifted once when new sections were inserted ahead of section 6;
these tests make that class of error visible immediately.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper.html"


def captions() -> list:
    html = PAPER.read_text(encoding="utf-8")
    return [int(n) for n in re.findall(r"<strong>Table (\d+)\.</strong>", html)]


def test_tables_are_numbered_in_reading_order():
    numbers = captions()
    assert numbers == list(range(1, len(numbers) + 1))


def test_the_real_task_section_quotes_the_probe():
    """5.31 reports a trained model's accuracy, and the inversion it found."""
    import json

    data = json.loads((PAPER.parent / "data" / "real_task.json").read_text(encoding="utf-8"))
    rows = {row["setting"]: row for row in data["rows"]}
    section = PAPER.read_text(encoding="utf-8").split(
        "5.31 The same codec on a task that is not synthetic"
    )[1].split("<h2>")[0]

    assert f"{data['baseline_accuracy'] * 100:.2f}%" in section
    assert f"{data['fp32_bytes']:,}" in section
    for label, row in rows.items():
        assert f"{row['archive_bytes']:,}" in section, label
        assert f"{row['accuracy']:.4f}" in section, label

    # The section's central claim: drift ranks these two backwards.
    sparse, ternary = rows["sparse 0.9"], rows["ternary 0.2"]
    assert sparse["drift"] < ternary["drift"]
    assert sparse["accuracy"] < ternary["accuracy"]
    quoted = re.search(r"([0-9.]+)-point inversion", section)
    assert quoted, "the section does not size the inversion"
    actual = (ternary["accuracy"] - sparse["accuracy"]) * 100
    assert abs(float(quoted.group(1)) - actual) < 0.2

    # The lossless options may not change what the codec emits.
    assert rows["sparse 0.95, full stack"]["accuracy"] == rows["sparse 0.95"]["accuracy"]
    assert rows["sparse 0.95, full stack"]["drift"] == rows["sparse 0.95"]["drift"]

    # The trained mask must beat the imposed one by a wide margin, and pass 50x with the
    # lossless stack while keeping the same accuracy.
    imposed = rows["sparse 0.95"]
    learned = rows["sparse 0.95, trained under the mask"]
    stacked = rows["sparse 0.95, trained under the mask, full stack"]
    assert learned["accuracy"] - imposed["accuracy"] > 0.7
    assert stacked["ratio"] > 50
    assert stacked["accuracy"] == learned["accuracy"]
    assert stacked["archive_bytes"] < learned["archive_bytes"]

    # Training through the codebook must beat fitting one afterwards at the same size...
    assert rows["codebook 8, trained through the codebook"]["accuracy"] > rows["codebook 8"]["accuracy"]
    # ...and reach the larger codebook's accuracy in fewer bytes.
    trained = rows["codebook 8, trained through the codebook"]
    larger = rows["codebook 16"]
    assert trained["archive_bytes"] < larger["archive_bytes"] * 0.8
    assert trained["accuracy"] >= larger["accuracy"] - 0.01


def test_the_bitplane_section_quotes_the_probe():
    """5.32 reports both halves of the Any-Rate result, including where it loses."""
    import json

    data = json.loads((PAPER.parent / "data" / "bitplanes.json").read_text(encoding="utf-8"))
    rows = {row["scheme"]: row for row in data["rows"]}
    section = PAPER.read_text(encoding="utf-8").split(
        "5.32 A coded bit-plane, and what it does not beat"
    )[1].split("<h2>")[0]

    for scheme, row in rows.items():
        assert f"{row['bits_per_weight']:.3f}" in section, scheme
        assert f"{row['cosine']:.5f}" in section, scheme

    # The half-bit construction must land above the chord between the integer rates...
    int2, int3 = rows["int2 + Huffman"], rows["int3 + Huffman"]
    half = rows["int3 + Hamming plane + Huffman"]
    chord = int2["cosine"] + (int3["cosine"] - int2["cosine"]) * 0.5
    assert half["cosine"] > chord

    # ...and must still lose to this codec's own ternary at a comparable rate.
    ternary = rows["ternary τ = 0.1 + Huffman"]
    low = rows["int2 + Hamming plane + Huffman"]
    assert low["bits_per_weight"] < ternary["bits_per_weight"]
    assert low["cosine"] < ternary["cosine"] - 0.05


def test_the_roadmap_only_lists_what_is_open():
    """Planned work gets closed in the README as soon as it is measured."""
    readme = (PAPER.parents[1] / "README.md").read_text(encoding="utf-8")
    open_section = readme.split("### Still open")[1].split("## Documentation")[0]
    items = [line for line in open_section.split("\n") if line[:2].strip().rstrip(".").isdigit()]
    assert len(items) == 2, f"open list has {len(items)} items"
    # The 1B protocol is planned, so it is open, not closed.
    assert "1B checkpoint" in open_section
    # The item closed last is in the closed table, not in the open list.
    assert "Channel thresholds" in readme.split("### Still open")[0]
    for closed in ("Quantisation-aware training", "Real task (MNIST)", "fp16 side channels"):
        assert closed in readme.split("### Still open")[0], closed


def test_the_paper_is_tag_balanced():
    """Rendered pages hide an unclosed tag; one shipped that way once.

    A section rewritten by splicing between start/end markers dropped its closing </p>, and
    every check passed because a browser repairs it silently.
    """
    from html.parser import HTMLParser

    class Balance(HTMLParser):
        void = {"br", "img", "meta", "link", "hr", "input", "source", "col"}

        def __init__(self):
            super().__init__()
            self.stack = []
            self.problems = []

        def handle_starttag(self, tag, attrs):
            if tag not in self.void:
                self.stack.append(tag)

        def handle_endtag(self, tag):
            if self.stack and self.stack[-1] == tag:
                self.stack.pop()
            elif tag in self.stack:
                self.problems.append(tag)
                while self.stack and self.stack.pop() != tag:
                    pass

    for page in (PAPER, PAPER.parent / "fidelity.html"):
        parser = Balance()
        parser.feed(page.read_text(encoding="utf-8"))
        assert not parser.stack, f"{page.name}: unclosed {parser.stack[:5]}"
        assert not parser.problems, f"{page.name}: mismatched {parser.problems[:5]}"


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


def test_the_paper_carries_a_version_stamp_and_a_changelog():
    """Revisions are added in place, so the stamp and the changelog must both exist."""
    html = PAPER.read_text(encoding="utf-8")
    assert re.search(r"Preprint · not peer reviewed · v\d+", html)
    assert "<h2>Changes in this version</h2>" in html
    section = html.split("<h2>Changes in this version</h2>")[1].split("</section>")[0]
    bullets = re.findall(r"<li>", section)
    assert len(bullets) >= 6, f"changelog only lists {len(bullets)} changes"


def test_the_history_page_documents_every_revision():
    """The revision table moved to docs/history.md; it still has to match the paper."""
    history = (PAPER.parent / "history.md").read_text(encoding="utf-8")
    assert "## Revision history" in history
    for revision in ("**v1**", "**v2**", "**v3**"):
        assert revision in history, revision
    stamp = re.search(r"Preprint · not peer reviewed · v(\d+)", PAPER.read_text(encoding="utf-8"))
    assert f"**v{stamp.group(1)}**" in history


def test_the_readme_stays_an_entry_point():
    """The README grew into a paper plus a manual; keep it an entry point.

    Everything long lives in docs/ now. This caps the page and requires the links that make
    the split navigable, so the next increment cannot quietly rebuild a 850-line README.
    """
    readme = (PAPER.parents[1] / "README.md").read_text(encoding="utf-8")
    assert len(readme.split("\n")) <= 292, "README is growing again; move detail into docs/"
    for page in ("docs/paper.html", "docs/fidelity.html", "docs/measurements.md",
                 "docs/mechanics.md", "docs/history.md"):
        assert page in readme, page
    for heading in ("## What it is", "## Quick start", "## Current numbers", "## Roadmap",
                    "### Still open", "## Known limitations"):
        assert heading in readme, heading
    # The long forms must exist where the README points.
    for page in ("measurements.md", "mechanics.md", "history.md"):
        assert (PAPER.parent / page).read_text(encoding="utf-8").strip(), page


FIDELITY = PAPER.parent / "fidelity.html"


def test_the_companion_paper_is_linked_from_both_sides():
    """Splitting a paper only works if a reader can get from either half to the other."""
    main = PAPER.read_text(encoding="utf-8")
    companion = FIDELITY.read_text(encoding="utf-8")
    assert 'href="fidelity.html"' in main
    assert 'href="paper.html"' in companion
    for page in ("index.html", "visualize.html"):
        assert 'href="fidelity.html"' in (PAPER.parent / page).read_text(encoding="utf-8"), page


def test_the_companion_paper_numbers_its_tables_in_order():
    html = FIDELITY.read_text(encoding="utf-8")
    numbers = [int(n) for n in re.findall(r"<caption>.*?<strong>Table (\d+)\.", html, re.S)]
    assert numbers == list(range(1, len(numbers) + 1)), numbers
    for table in re.findall(r"<table>.*?</table>", html, re.S):
        rows = re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)
        header = len(re.findall(r"<th", rows[0]))
        for row in rows[1:]:
            assert len(re.findall(r"<td", row)) == header, row[:80]


def test_the_companion_paper_quotes_the_generated_data():
    """Every headline number is quoted, so a regenerated dataset must change the prose."""
    import json

    data = PAPER.parent / "data"
    html = FIDELITY.read_text(encoding="utf-8")

    shape = json.loads((data / "lossy_shape.json").read_text(encoding="utf-8"))
    sparse = next(r for r in shape["rows"] if r["setting"] == "sparse 0.95")
    assert f"{sparse['W_shape']:.2f}" in html
    assert f"{sparse['shape_drift']:.4f}" in html

    steering = json.loads((data / "steering.json").read_text(encoding="utf-8"))
    for row in steering["rows"]:
        assert f"{row['steered']:.4f}" in html, row["threshold"]

    accuracy = json.loads((data / "accuracy.json").read_text(encoding="utf-8"))
    worst = accuracy["rows"][0]
    assert f"{worst['plain']['accuracy']:.3f}" in html
    assert f"{worst['steer_mse']['accuracy']:.3f}" in html
    assert f"{worst['steer_kl']['accuracy']:.3f}" in html


def test_the_codebook_section_quotes_the_probe():
    """Section 5.28 reports a probe's numbers, including the correction.

    The invariant that matters is the one the section's first version got wrong: a shared
    codebook must not be condemned by numbers produced from tensors the format never
    encodes.
    """
    import json

    data = json.loads(
        (PAPER.parent / "data" / "codebook.json").read_text(encoding="utf-8")
    )
    rows = {row["variant"]: row for row in data["rows"]}
    section = PAPER.read_text(encoding="utf-8").split(
        "5.28 A multiscale residual codebook"
    )[1].split("<h3>5.29")[0]

    for size in (16, 64, 256):
        single = rows[f"per-tensor, 1 stage K={size}"]
        shared = rows[f"global, 1 stage K={size}"]
        assert shared["total_bytes"] <= single["total_bytes"]
        assert shared["cosine"] >= single["cosine"] - 0.002
        assert f"{single['total_bytes']:,}" in section
        assert f"{shared['total_bytes']:,}" in section
    # The retraction may quote the old number in prose, but no table row may still carry it
    table = section[section.index("<table>"):section.index("</table>")]
    assert "0.818" not in table, "the retracted artefact number is still a table row"
    assert "artefact" in section, "the correction is not explained"
    assert f"{rows['global, 2 stages 16x16']['total_bytes']:,}" in section
    assert f"{rows['global scaled, 1 stage K=64']['total_bytes']:,}" in section


def test_the_external_comparison_matches_the_probe():
    """The GPTQ and RTN rows are a competitor's numbers, so they must be the probe's."""
    import json

    rows = {
        row["setting"]: row
        for row in json.loads(
            (PAPER.parent / "data" / "lossy_shape.json").read_text(encoding="utf-8")
        )["rows"]
    }
    gptq, rtn = rows["GPTQ-4bit, gzip"], rows["RTN-4bit, gzip"]
    assert gptq["family"] == rtn["family"] == "competitor"
    # same bytes, different fidelity: the premise of the comparison
    assert gptq["ratio"] == rtn["ratio"]
    assert gptq["drift"] < rtn["drift"]
    assert gptq["gain_raw"] > rtn["gain_raw"]
    assert gptq["weight_cosine"] < rtn["weight_cosine"]

    main = PAPER.read_text(encoding="utf-8")
    companion = FIDELITY.read_text(encoding="utf-8")
    for value in (
        f"{gptq['drift']:.4f}",
        f"{rtn['drift']:.4f}",
        f"{gptq['gain_raw']:.2f}",
        f"{rtn['gain_raw']:.2f}",
        f"{gptq['ratio']:.2f}×",
    ):
        assert value in main, value
    # the companion quotes the weight cosines, which decide the opposite winner
    assert f"{gptq['weight_cosine']:.5f}" in companion
    assert f"{rtn['weight_cosine']:.5f}" in companion


def test_the_counted_score_matches_the_table():
    """Section 5.29's numbers come from work_score.json, including the 1.105 factor."""
    import json

    data = json.loads(
        (PAPER.parent / "data" / "work_score.json").read_text(encoding="utf-8")
    )
    rows = {row["setting"]: row for row in data["rows"]}
    codebook = rows["codebook 16"]
    factor = codebook["W_work_raw"] / codebook["gain_raw"]
    assert abs(factor - 1.105) < 0.01, factor
    # codecs that emit one symbol per weight all do the same work
    assert codebook["decode_work"] == rows["ternary 0.1"]["decode_work"]
    assert rows["RTN-4bit, gzip"]["decode_work"] == rows["GPTQ-4bit, gzip"]["decode_work"]
    # and the sparse coder does an order of magnitude less
    assert rows["sparse 0.95"]["decode_work"] * 8 < codebook["decode_work"]

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.29 The time term is not a time term")[1].split("<h2>6.")[0]
    for setting in ("codebook 16", "sparse 0.95", "GPTQ-4bit, gzip"):
        assert f"{rows[setting]['W_work_raw']:.2f}" in section, setting


def test_the_side_channel_section_quotes_the_probe():
    """Section 5.30's archive sizes are the probe's, not hand-typed guesses."""
    import json

    data = json.loads(
        (PAPER.parent / "data" / "side_channels.json").read_text(encoding="utf-8")
    )
    rows = {row["setting"]: row["configurations"] for row in data["rows"]}
    sparse = rows["sparse 0.95"]

    def find(side, container, values):
        return next(
            c for c in sparse
            if c["side_dtype"] == side and c["container"] == container
            and c["code_values"] == values
        )

    base = find("fp32", "zip", False)
    best = find("fp16", "deflate", True)
    assert base["bytes"] == 64112, base  # the published anchor must not have moved
    assert best["bytes"] < base["bytes"] * 0.6
    assert abs(best["cosine"] - base["cosine"]) < 1e-5

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.30 Halving the only float32 payload")[1].split("<h2>6.")[0]
    assert f"{best['bytes']:,}" in section
    assert f"{best['ratio']:.2f}×" in section
    assert f"{base['bytes']:,}" in section


def test_the_transformer_section_quotes_the_probe():
    """5.33 must carry the probe, including where it contradicts 5.31."""
    import json

    probe = json.loads((PAPER.parent / "data" / "transformer.json").read_text(encoding="utf-8"))
    measured = {row["setting"]: row for row in probe["rows"]}
    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.33 A transformer, and a frontier that did not transfer")[1].split("<h2>")[0]

    assert "6.59×" in section
    assert f"{measured['codebook 16']['bits_per_char']:.4f}" in section
    assert measured["codebook 16"]["delta_bits"] < 0.15, (
        "the section calls the codebook the surviving mode; if the probe disagrees, rewrite it"
    )

    # The inversion: training under the quantiser must be worse than rounding on this task,
    # because that is the claim the section makes and the reason it exists.
    trained = measured["ternary, trained through the quantiser"]
    rounded = measured["ternary 0.2"]
    assert trained["delta_bits"] > rounded["delta_bits"]
    assert f"{trained['bits_per_char']:.4f}" in section and f"{rounded['bits_per_char']:.4f}" in section

    stack = measured["sparse 0.95, full stack"]
    assert stack["ratio"] > 30 and stack["delta_bits"] > 3.5


def test_the_kernel_section_quotes_the_probe():
    """5.34 must not claim a speedup, and must quote what it measured."""
    import json

    probe = json.loads((PAPER.parent / "data" / "kernel.json").read_text(encoding="utf-8"))
    rows = {row["variant"]: row for row in probe["rows"]}
    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.34 What a kernel would have to beat")[1].split("<h3>5.35")[0]

    base = rows["fp32 BLAS"]["ms"]
    packed = rows["2-bit packed, unpack each"]["ms"]
    assert f"{packed:.3f}" in section and f"{base:.3f}" in section
    assert f"{probe['storage_factor']:.0f}×" in section
    # The section's whole point: packing is not a speedup on hardware without the instruction.
    assert packed > base, "if packing ever gets faster than BLAS here, 5.34's argument changes"
    assert rows["fp16 BLAS"]["ms"] > base


def test_the_larger_transformer_section_quotes_the_probe():
    """5.35 claims the codebook penalty falls with size; the data has to keep saying so."""
    import json

    small = json.loads((PAPER.parent / "data" / "transformer.json").read_text(encoding="utf-8"))
    large = json.loads((PAPER.parent / "data" / "transformer_large.json").read_text(encoding="utf-8"))
    pick = lambda probe, name: {  # noqa: E731
        row["setting"]: row for row in probe["rows"]
    }[name]

    codebook_small = pick(small, "codebook 16")["delta_bits"]
    codebook_large = pick(large, "codebook 16")["delta_bits"]
    assert codebook_large < codebook_small, (
        "5.35 claims the codebook penalty shrinks with size; if it stops doing that, rewrite it"
    )

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.35 A transformer at 7.5× the size")[1].split("<h2>")[0]
    assert f"{codebook_large:.4f}" in section
    assert f"{large['parameters']:,}" in section
    # Everything sparsity-based must still be far worse than the dense baseline.
    for name in ("ternary 0.2", "sparse 0.95"):
        assert pick(large, name)["delta_bits"] > 1.0, name


def test_the_seed_section_quotes_the_probe():
    """5.36 says the ordering survives three seeds; the probe has to keep showing it."""
    import json

    probe = json.loads((PAPER.parent / "data" / "seeds.json").read_text(encoding="utf-8"))
    rows = {row["setting"]: row for row in probe["rows"]}
    assert len(probe["seeds"]) >= 3

    trained = rows["ternary 0.2, trained"]["seeds"]
    rounded = rows["ternary 0.2"]["seeds"]
    for a, b in zip(trained, rounded):
        assert a["delta"] > b["delta"], "trained ternary must beat rounding on every seed"

    assert abs(rows["codebook 16"]["mean_delta"]) < 0.01, "the codebook barely moves"
    assert (rows["ternary 0.2"]["worst_delta"]
            < 2 * rows["ternary 0.2"]["best_delta"]), (
        "5.36 says the single-seed ternary cost was the worst draw and the spread is large; "
        "if the seeds stop spreading, rewrite that sentence"
    )

    stack = rows["sparse 0.95, trained + stack"]
    assert stack["mean_ratio"] > 50 and stack["worst_delta"] > -0.04

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.36 Three seeds, and which claims survived")[1].split("<h2>")[0]
    assert f"{rows['codebook 16']['mean_delta'] * 100:+.2f}" in section
    assert "51.88×" in section


def test_the_groupwise_section_quotes_the_probe():
    """5.37 concedes four bits to int4 and claims the 3.49x INT8 speedup; both must be real."""
    import json

    probe = json.loads((PAPER.parent / "data" / "groupwise.json").read_text(encoding="utf-8"))
    rows = {row["scheme"]: row for row in probe["quality"]}
    codebook = rows["k-means codebook, 16 entries (this paper)"]
    int4 = rows["per-tensor int4"]
    int8 = rows["per-channel int8 (what INT8 kernels eat)"]

    # The concession: at 4 bits the stock format must actually beat the codebook.
    assert int4["archive_bytes"] < codebook["archive_bytes"]
    assert int4["accuracy"] > codebook["accuracy"]
    # And the speedup must be a speedup.
    assert probe["speed"]["speedup"] > 2.0
    assert probe["speed"]["int8_ms"] < probe["speed"]["fp32_ms"]
    # int8 costs more bytes than the codebook; the section says so by quoting the ratio.
    assert int8["ratio"] < codebook["ratio"]

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.37 The industry format, at the same four bits")[1].split("<h2>")[0]
    assert f"{probe['speed']['speedup']}×" in section
    assert f"{int4['archive_bytes']:,}" in section


def test_the_three_bit_section_quotes_the_probe():
    """5.38 splits the claim: codebook wins bytes, int3 wins accuracy, both feed int8."""
    import json
    import sys

    probe = json.loads((PAPER.parent / "data" / "three_bit.json").read_text(encoding="utf-8"))
    rows = {row["scheme"]: row for row in probe["quality"]}
    codebook = rows["k-means codebook, 8 entries (this paper)"]
    int3 = rows["groupwise int3, group 32 (8 levels)"]
    packing = probe["packing"]

    # The split claim, both halves.
    assert codebook["archive_bytes"] < int3["archive_bytes"]
    assert codebook["accuracy"] < int3["accuracy"]
    assert packing["packed_bytes"] * packing["storage_factor"] >= packing["int8_bytes"] * 0.99
    assert packing["int8_speedup"] > 3.0

    # The packing itself must be lossless, not merely small.
    sys.path.insert(0, str(PAPER.parents[1] / "scripts"))
    import numpy as np

    from three_bit_probe import pack_3bit, unpack_3bit
    codes = np.random.default_rng(0).integers(-4, 4, size=5000).astype(np.int16)
    assert np.array_equal(unpack_3bit(pack_3bit(codes), codes.size), codes)

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.38 Three bits, where the codebook was supposed to win")[1].split("<h2>")[0]
    assert f"{codebook['archive_bytes']:,}" in section
    assert f"{packing['unpack_ms']:.2f}" in section


def test_the_finetune_section_quotes_the_probes():
    """5.39 depends on fine-tuning beating scratch for the mask and not for the level."""
    import json

    def load(name):
        return json.loads((PAPER.parent / "data" / name).read_text(encoding="utf-8"))

    scratch = {row["setting"]: row for row in load("transformer.json")["rows"]}
    ft = {row["setting"]: row for row in load("transformer_ft.json")["rows"]}
    ft4 = {row["setting"]: row for row in load("transformer_ft4k.json")["rows"]}

    sparse_ft = ft["sparse, fine-tuned from dense"]["bits_per_char"]
    assert sparse_ft < scratch["sparse 0.95"]["bits_per_char"], "fine-tuning must beat rounding"
    assert sparse_ft < scratch["sparse, trained through the quantiser"]["bits_per_char"], (
        "fine-tuning must beat training from scratch, which is the claim 5.39 makes"
    )
    assert ft4["sparse, fine-tuned from dense"]["bits_per_char"] > sparse_ft, (
        "5.39 says 4,000 fine-tune steps make the sparse arm worse; if not, rewrite it"
    )
    # The level arm: fine-tuning must NOT beat rounding, or 5.39's contrast collapses.
    assert (ft["ternary, fine-tuned from dense"]["bits_per_char"]
            > scratch["ternary 0.2"]["bits_per_char"])

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.39 Fine-tuning from a dense checkpoint")[1].split("<h2>")[0]
    assert f"{sparse_ft}" in section
    assert f"{ft['ternary, fine-tuned from dense']['bits_per_char']}" in section


def test_the_1996_probe_is_quoted_correctly():
    """5.40 makes two claims: the triples cost more bytes, and the archive loads slower."""
    import json

    payload = json.loads((PAPER.parent / "data" / "nineties.json").read_text(encoding="utf-8"))
    layouts = {row["format"]: row for row in payload["layouts"]}
    triples = layouts["coordinate triples, 5% density"]
    deflated = layouts["same, deflate on top"]
    assert triples["bytes"] > deflated["bytes"], "the mask+deflate row must be the smaller one"

    dense, packed = payload["first_prediction"]["dense"], payload["first_prediction"]["packed"]
    assert packed["total_ms"] > dense["total_ms"], (
        "5.40 reports the smaller archive as slower end to end; if that flips, rewrite the section"
    )
    assert packed["load_ms"] > dense["load_ms"]

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.40 Two 1996 layouts")[1].split("<h2>")[0]
    assert f"{triples['bytes']:,}" in section
    assert f"{deflated['bytes']:,}" in section
    assert f"{packed['load_ms']:.1f} ms packed" in section


def test_the_norn_section_quotes_the_probe():
    """5.41 claims three things: Norn scale scores near dense, migration helps, the index dominates."""
    import json

    payload = json.loads((PAPER.parent / "data" / "norn.json").read_text(encoding="utf-8"))
    budgets = {row["synapses"]: row for row in payload["budgets"]}
    norn = budgets[5000]
    dense = payload["dense"]

    assert norn["accuracy"] < dense["accuracy"], "the sparse learner must not beat the dense one at 5k"
    assert budgets[20000]["accuracy"] > dense["accuracy"], (
        "5.41 says 20,000 synapses passes the dense perceptron; if not, rewrite it"
    )
    # 5.41's migration claim was withdrawn in 5.43; the paired probe is the surviving evidence.
    migration = json.loads((PAPER.parent / "data" / "norn_migration.json").read_text(encoding="utf-8"))
    assert abs(migration["mean_delta"]) < 0.01, (
        "5.43 reports migration as a null result; if it becomes positive, rewrite both sections"
    )
    assert norn["bits_per_synapse"] < payload["untrained_control"]["bits_per_synapse"], (
        "5.41 says trained strengths code smaller than untrained ones"
    )
    # Two thirds of the coded archive is the index, by the section's own arithmetic.
    strength_bytes = norn["snapshots"][-1]["huffman_bytes"]
    index_bytes = norn["coded_bytes"] - strength_bytes
    assert index_bytes > strength_bytes, "the index must dominate the archive, as 5.41 states"

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.41 A Norn-sized learner")[1].split("<h2>")[0]
    assert f"{norn['coded_bytes']:,}" in section
    assert f"{norn['accuracy'] * 100:.2f}%" in section


def test_the_sorted_support_correction_holds():
    """5.42 corrects 5.41: sorting the support must shrink the archive and the index."""
    import json

    payload = json.loads((PAPER.parent / "data" / "norn.json").read_text(encoding="utf-8"))
    for row in payload["budgets"]:
        assert row["index"]["index_delta_bits_per_synapse"] < row["index"]["index_bits_per_synapse"], (
            "delta coding must beat the unsorted index, or 5.42's table is wrong"
        )
        assert row["coded_bytes_sorted"] < row["coded_bytes"]

    html = PAPER.read_text(encoding="utf-8")
    # 5.41 must point forward to the correction rather than still claiming incompressibility.
    section41 = html.split("5.41 A Norn-sized learner")[1].split("5.42 Sorting the support")[0]
    assert "cannot be compressed at all" not in section41
    assert "§5.42 shows" in section41
    section42 = html.split("5.42 Sorting the support")[1].split("<h2>")[0]
    norn = [row for row in payload["budgets"] if row["synapses"] == 5000][0]
    assert f"{norn['coded_bytes_sorted']:,}" in section42


def test_the_seed_and_migration_sections_quote_their_probes():
    """5.43 withdraws two of 5.41's claims; 5.44 reads the accounting out of the artifact."""
    import json

    def load(name):
        return json.loads((PAPER.parent / "data" / name).read_text(encoding="utf-8"))

    norn = load("norn.json")
    budgets = {row["synapses"]: row for row in norn["budgets"]}
    for row in budgets.values():
        assert len(row["accuracies"]) == 3
        spread = max(row["accuracies"]) - min(row["accuracies"])
        assert abs(spread - row["seed_spread"]) < 1e-6
    # The means, not the best draws, are what 5.43 reports.
    for row in budgets.values():
        assert sum(row["accuracies"]) / 3 < norn["dense"]["accuracy"], (
            "5.43 says every mean sits below dense; if a mean passes it, rewrite the section"
        )

    migration = load("norn_migration.json")
    assert migration["wins"] < len(migration["pairs"]), "a null result survives only if it stays null"
    deltas = [row["delta"] for row in migration["pairs"]]
    assert abs(sum(deltas) / len(deltas) - migration["mean_delta"]) < 1e-4

    split = load("sparse_split.json")
    assert split["bits"]["positions"] < split["bits"]["values"], (
        "5.44 says values are the larger half of the payload"
    )
    assert split["bits_per_position_sorted"] < split["bits_per_position_unsorted_bound"]

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.43 Three seeds")[1].split("5.44 What the sparse archive")[0]
    assert f"{migration['mean_delta'] * 100:+.2f}" in section
    assert f"{budgets[5000]['seed_spread'] * 100:.2f}" in section
    accounting = html.split("5.44 What the sparse archive")[1].split("<h2>")[0]
    assert f"{split['bits']['positions']:,}" in accounting


def test_the_channel_threshold_section_quotes_its_runs():
    """5.45 claims a gain over the per-layer cut on every seed, and that it is not a rescue."""
    import json

    def load(name):
        return json.loads((PAPER.parent / "data" / name).read_text(encoding="utf-8"))

    # Seed 0 is the run the section was written on; 1 and 2 are the replication runs.
    seeds = {0: ("transformer_layer.json", "transformer_chan.json")}
    for seed in (1, 2):
        seeds[seed] = (f"transformer_layer_s{seed}.json", f"transformer_chan_s{seed}.json")

    gaps = []
    for seed, (layer_name, channel_name) in seeds.items():
        layer_payload, channel_payload = load(layer_name), load(channel_name)
        assert layer_payload.get("seed", 0) == seed, f"{layer_name} was not trained at its seed"
        assert layer_payload["baseline_bits_per_char"] == channel_payload["baseline_bits_per_char"], (
            "a paired comparison needs the same dense run on both arms"
        )
        layer = [r for r in layer_payload["rows"]
                 if r["setting"] == "ternary, trained through the quantiser"][0]
        channel = [r for r in channel_payload["rows"] if "channel threshold" in r["setting"]][0]
        gap = layer["bits_per_char"] - channel["bits_per_char"]
        assert gap > 0, f"per-channel must beat per-layer on seed {seed}"
        assert gap < 0.75, (
            "5.45 reports the gain as 0.13–0.65 bits; a jump this large means it understates it"
        )
        # Still worse than rounding the dense model, which is the point of the section.
        rounded = [r for r in layer_payload["rows"] if r["setting"] == "ternary 0.2"][0]
        assert channel["bits_per_char"] > rounded["bits_per_char"], (
            "the section's claim is that the threshold scope does not rescue the level"
        )
        gaps.append(gap)

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.45 Per-channel thresholds")[1].split("<h2>")[0]
    assert "three seeds" in section
    assert f"{sum(gaps) / len(gaps):.2f}" in section, "the section must quote the mean gain"
    for seed, (layer_name, channel_name) in seeds.items():
        assert f"{load(layer_name)['rows'][-1]['bits_per_char']:.4f}" in section
        assert f"{load(channel_name)['rows'][-1]['bits_per_char']:.4f}" in section


def test_the_float_free_section_quotes_its_probe():
    """5.46 claims exact decisions at Q20, no speedup, and a measured int8 output cost."""
    import json

    payload = json.loads((PAPER.parent / "data" / "int_infer.json").read_text(encoding="utf-8"))
    wide = [row for row in payload["paths"] if "Q16 logits" in row["path"]][0]
    assert wide["disagreements_vs_int8_float"] == 0, (
        "5.46 reports zero changed decisions for the integer path with wide logits"
    )
    assert payload["parity"]["integer_vs_int8_float"] == payload["parity"]["images"]

    sweep = {row["q_bits"]: row for row in payload["sweep_wide_logits"]}
    assert sweep[12]["disagreements_vs_reference"] > 0, (
        "5.46 says a narrow multiplier changes decisions; if it stops, rewrite the section"
    )
    assert sweep[30]["max_logit_lsb"] == 0

    # The section explicitly refuses a speed claim; if the integer path ever wins, rewrite it.
    assert payload["timing"]["integer_ms_10k"] > payload["timing"]["float_ms_10k"]
    assert payload["python_reference"]["matches"] == payload["python_reference"]["images"]
    assert payload["int8_logit_rounding_changes"] > 0

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.46 A float-free forward pass")[1].split("<h2>")[0]
    assert f"{payload['archive_bytes']:,}" in section
    assert f"{payload['deployed_bytes']:,}" in section
    assert f"{payload['int8_logit_rounding_changes']}" in section
    assert "Table 45" in section


def test_the_entropy_section_quotes_its_probe():
    """5.47 prices the Huffman stage against a real rANS coder on the same streams."""
    import json

    payload = json.loads((PAPER.parent / "data" / "entropy.json").read_text(encoding="utf-8"))
    rows = {row["setting"]: row for row in payload["rows"]}
    assert all(row["round_trip"] for row in rows.values()), "every rANS payload was decoded back"

    for row in rows.values():
        # rANS is priced against the entropy of the stream it was given, not the Huffman rate.
        assert abs(row["rans_bits_per_weight"] - row["order0_bits_per_weight"]) < 0.01
        # The negative result: context must not be worth anything, or the section is wrong.
        assert row["order1_gain_bits"] <= 0.001, "context would invalidate the section's finding"

    shallow = rows["ternary τ = 0.1"]
    assert shallow["archive_packed_bytes_rans"] < shallow["archive_packed_bytes"]
    deep = rows["ternary τ = 0.95"]
    assert deep["rans_bits_per_weight"] < 1.0, "5.47 says the one-bit bound is a Huffman bound"
    assert deep["cosine"] < 0.7, "the sub-bit archive must be the one where the model is gone"

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.47 What the prefix code costs")[1].split("<h2>")[0]
    assert f"{deep['ratio_rans']:.2f}×" in section
    assert f"{shallow['ratio_rans']:.2f}×" in section
    assert "Table 46" in section

    # The section's timings are now the E200HA baseline, so they must come from that file.
    assert payload["machine"]["cpu"].startswith("Intel(R) Atom")
    assert "Atom x5-Z8350" in section
    assert "1.67–2.40 s" in section
    assert "0.51–0.53 s" in section
    assert "3.3–3.8×" in section
    assert f"{rows['ternary τ = 0']['decode_ms_huffman']}" in section
    assert f"{rows['codebook K = 16']['decode_ms_huffman']}" in section

    # Section 6 has to carry the correction, not just the new section.
    floor = html.split("<h2>6. The rate floor")[1].split("<h2>7.")[0]
    assert "Huffman payload rate" in floor
    assert "§5.47" in floor

    # The coder shipped in the format, so the probe's substitution must match it.
    check = payload["format_check"]
    assert check["archive_version"] == 3
    assert check["coder_recorded"] == "rans"
    assert check["codes_identical"]
    assert abs(check["header_delta_bytes"]) <= 64
    assert check["format_packed_bytes"] < check["huffman_packed_bytes"]


def test_the_scatter_points_come_from_the_measurements():
    """§5.50 Figures 2 and 3: every plotted point traces back to a measured arm."""
    import json

    data = PAPER.parent / "data"
    payload = json.loads((data / "frontier.json").read_text(encoding="utf-8"))
    html = PAPER.read_text(encoding="utf-8")
    assert "figure-frontier" in html and "figure-time" in html
    assert "data/frontier.js" in html, "the figure script has to be loaded by the paper"

    plotted = payload["rate_accuracy"]
    assert len(plotted) >= 8
    for point in plotted:
        assert point["delta_points"] >= payload["off_chart_floor"], point["label"]
        assert point["deflate_ratio"] is None or point["deflate_ratio"] >= point["zip_ratio"], (
            "deflate cannot be larger than zip on the same arm by this much")
        assert point["color"].startswith("#")
    sizes = {p["label"]: p["zip_ratio"] for p in plotted}
    means = json.loads((data / "codebook_sweep_means.json").read_text(encoding="utf-8"))
    for row in means["rows"]:
        assert abs(sizes[f"codebook {row['codebook_size']}"] - row["zip_ratio"]) < 0.01

    off_chart = payload["off_chart"]
    assert len(off_chart) >= 4
    for point in off_chart:
        assert point["delta_points"] < payload["off_chart_floor"]
    caption = html.split("Figure 2.</strong>")[1].split("</figcaption>")[0]
    for point in off_chart:
        assert f"{point['zip_ratio']}×" in caption, "off-chart arms are named in the caption"
    assert "upper left" in caption and "upper right" not in caption

    # Figure 1 is drawn from results.json, so its orientation has to match the axes.
    results = json.loads((data / "results.json").read_text(encoding="utf-8"))
    model = results["models"][0]["id"]
    runs = [run for run in results["runs"] if run["model"] == model]
    best_rate = max(runs, key=lambda run: run["ratio"])
    best_cosine = max(runs, key=lambda run: run["cosine"])
    assert best_cosine["mode"] == "codebook", "the high-cosine corner is k-means sharing"
    first = html.split("Figure 1.</strong>")[1].split("</figcaption>")[0]
    assert f"{best_rate['ratio']:.2f}×" in first
    assert "upper-left" in first and "upper-right" not in first

    times = payload["rate_time"]
    assert len(times) == 8
    faster = [p for p in times if p["flat_decompress_ms"] < 0.9 * p["decompress_ms"]]
    assert len(faster) >= 4, "the flat figure has to show a real decoding win"
    for point in times:
        # Sparse is untouched by --flat, so the invariant is "never much worse", not "faster".
        assert point["flat_decompress_ms"] < 1.05 * point["decompress_ms"], point["mode"]


def test_the_codebook_sweep_matches_its_seeds():
    """§5.50: the means are the means, the knee is where the section says, and 5.49 reproduces."""
    import json

    parent = PAPER.parent
    means = json.loads((parent / "data" / "codebook_sweep_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((parent / "data" / f"codebook_sweep{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [0, 1, 2]

    for row in means["rows"]:
        index = [r["codebook_size"] for r in seeds[0]["rows"]].index(row["codebook_size"])
        deltas = [seed["rows"][index]["delta_points"] for seed in seeds]
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02, row["codebook_size"]
        assert abs((max(deltas) - min(deltas)) - row["delta_span"]) < 0.02

    by_size = {row["codebook_size"]: row for row in means["rows"]}
    assert by_size[4]["delta_points"] < -1.0, "the knee is where the curve turns vertical"
    assert by_size[8]["delta_points"] > by_size[4]["delta_points"]
    assert abs(by_size[16]["delta_points"] - (-0.02)) < 0.02, "the E200HA mean at K = 16"
    assert abs(by_size[8]["delta_points"] - (-0.18)) < 0.02, "the E200HA mean at K = 8"

    section = PAPER.read_text(encoding="utf-8").split("5.50 The payload knee")[1].split("<h2>")[0]
    assert "Table 52" in section
    assert "arXiv:2609.37693" in section, "the framing is cited and nothing else is borrowed"

    # Figure 3 summarises the decode probe, so its caption has to follow the file too.
    decode = json.loads((parent / "data" / "decode_speed.json").read_text(encoding="utf-8"))
    modes = [mode for model in decode["models"] for mode in model["modes"]]
    costliest = max(mode["flat_archive_extra_percent"] for mode in modes)
    fastest = max(mode["decompress_speedup"] for mode in modes)
    slowest = min(mode["decompress_speedup"] for mode in modes)
    caption = section.split("Figure 3.")[1].split("</figcaption>")[0]
    assert f"{costliest:.0f}%" in caption, "the caption quotes the flat byte cost"
    assert f"{fastest:.1f}×" in caption and f"{slowest:.1f}×" in caption
    assert "sparse" in caption and "ternary" in caption


def test_the_codebook_sweep_survives_a_second_cpu():
    """5.50: three seeds on the Atom keep the knee, the ranking's low end and the mean."""
    import json

    data = PAPER.parent / "data"
    reference = json.loads((data / "codebook_sweep_means.json").read_text(encoding="utf-8"))
    means = json.loads((data / "codebook_sweep_xeon_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"codebook_sweep{tag}_xeon.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert reference["seeds"] == [0, 1, 2]
    assert [seed["seed"] for seed in seeds] == [0, 1, 2]
    assert "Atom" in reference["device"]
    assert reference["runtime_seconds"] == [713, 714, 502]

    for row in means["rows"]:
        index = [r["codebook_size"] for r in seeds[0]["rows"]].index(row["codebook_size"])
        deltas = [seed["rows"][index]["delta_points"] for seed in seeds]
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02, row["codebook_size"]
        assert abs((max(deltas) - min(deltas)) - row["delta_span"]) < 0.02

    ref = {row["codebook_size"]: row for row in reference["rows"]}
    alt = {row["codebook_size"]: row for row in means["rows"]}
    moves = {size: abs(ref[size]["delta_points"] - alt[size]["delta_points"]) for size in ref}
    assert max(moves.values()) <= 0.3, moves
    assert abs(moves[4] - 0.27) < 0.02, "the paragraph quotes this move"
    assert alt[4]["delta_points"] < -1.0, "the knee stays the knee"
    order_ref = sorted(ref, key=lambda size: ref[size]["delta_points"])
    order_alt = sorted(alt, key=lambda size: alt[size]["delta_points"])
    assert order_ref[:2] == order_alt[:2] == [4, 8], "the ranking's low end has to travel"
    flat = [alt[size]["delta_points"] for size in (16, 32, 64)]
    assert max(flat) - min(flat) < 0.1, "the flat arms stay flat"

    reference_seed = json.loads((data / "codebook_sweep.json").read_text(encoding="utf-8"))
    for seed in seeds:
        for theirs, ours in zip(reference_seed["rows"], seed["rows"]):
            assert abs(theirs["archive_bytes"] - ours["archive_bytes"]) <= 130, (
                theirs["codebook_size"])
            assert abs(theirs["deflate_bytes"] - ours["deflate_bytes"]) <= 55, (
                theirs["codebook_size"])

    section = PAPER.read_text(encoding="utf-8").split("5.50 The payload knee")[1].split("<h2>")[0]
    for quote in ("Xeon", "0.27", "1.64", "713", "codebook_sweep_xeon_means.json"):
        assert quote in section, quote


def test_the_dashboard_shows_the_hardware_check():
    """The E200HA means are on the measurements page, and the reference means are means."""
    import json

    docs = PAPER.parent
    html = (docs / "visualize.html").read_text(encoding="utf-8")
    assert 'id="hardware-table"' in html and 'id="hardware-toggle"' in html
    for name in ("conv_task_means.js", "conv_task_xeon_means.js",
                 "codebook_sweep_means.js", "codebook_sweep_xeon_means.js"):
        assert f'src="data/{name}"' in html, name

    data = docs / "data"
    means = json.loads((data / "conv_task_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"conv_task{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [0, 1, 2]
    assert "Atom" in means["device"]
    for row in means["rows"]:
        index = [r["setting"] for r in seeds[0]["rows"]].index(row["setting"])
        deltas = [seed["rows"][index]["delta_points"] for seed in seeds]
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02, row["setting"]


def test_the_dashboard_shows_the_tagged_probe_comparisons():
    """Decode and layout are machine-sensitive, so the page compares tagged runs directly."""
    import json

    docs = PAPER.parent
    html = (docs / "visualize.html").read_text(encoding="utf-8")
    assert 'id="probe-table"' in html and 'id="probe-toggle"' in html
    for name in ("decode_speed.js", "entropy.js", "layout_cost.js",
                 "decode_speed_xeon.js", "layout_cost_xeon.js"):
        assert f'src="data/{name}"' in html, name

    data = docs / "data"
    reference = json.loads((data / "decode_speed.json").read_text(encoding="utf-8"))
    device = json.loads((data / "decode_speed_xeon.json").read_text(encoding="utf-8"))
    assert "Atom" in reference["machine"]["cpu"]
    assert "Xeon" in device["machine"]["cpu"]
    for ref_model, dev_model in zip(reference["models"], device["models"]):
        assert ref_model["model"] == dev_model["model"]
        assert len(ref_model["modes"]) == len(dev_model["modes"])
        for ref_row, dev_row in zip(ref_model["modes"], dev_model["modes"]):
            assert ref_row["mode"] == dev_row["mode"]
            # Sparse symbol counts move by a handful: different CPUs train slightly
            # different weights, so a few near-threshold entries flip.
            assert abs(ref_row["symbols"] - dev_row["symbols"]) <= 0.02 * ref_row["symbols"]
            assert dev_row["walk_ms"] > 0 and dev_row["decompress_ms"] > 0

    # The entropy timings are a single-machine baseline now, not a cross-machine delta.
    entropy = json.loads((data / "entropy.json").read_text(encoding="utf-8"))
    assert entropy["machine"]["cpu"].startswith("Intel(R) Atom")
    assert 'src="data/entropy_e200ha.js"' not in html

    # The raw layout is deterministic; deflated sizes move because zlib builds differ, so
    # the cross-machine claim is about layout_raw, not about the compressed byte counts.
    layout = json.loads((data / "layout_cost.json").read_text(encoding="utf-8"))
    layout_device = json.loads((data / "layout_cost_xeon.json").read_text(encoding="utf-8"))
    assert "Atom" in layout["machine"]["cpu"] and "Xeon" in layout_device["machine"]["cpu"]
    for ref_model, dev_model in zip(layout["models"], layout_device["models"]):
        for ref_row, dev_row in zip(ref_model["modes"], dev_model["modes"]):
            assert ref_row["mode"] == dev_row["mode"]
            assert ref_row["layout_raw"] == dev_row["layout_raw"]
            assert abs(ref_row["layout_deflated"] - dev_row["layout_deflated"]) <= 2
            assert abs(ref_row["archive_bytes"] - dev_row["archive_bytes"]) <= 64


def test_the_readme_counts_the_tables_it_has():
    """The header said 52 while the paper had 54; the count has to come from the file."""
    count = len(re.findall(r"<table[\s>]", PAPER.read_text(encoding="utf-8")))
    readme = (PAPER.parents[1] / "README.md").read_text(encoding="utf-8")
    assert f"{count} measured tables" in readme
    # Tables with a class attribute are still tables; the count must not depend on markup.
    assert count >= PAPER.read_text(encoding="utf-8").count("<table>")


def test_the_readme_counts_the_tests_it_has():
    """The README said 252 while the suite collected 342; the count has to come from pytest.

    A parametrised case is one definition and several collected items (the suite has six such
    decorators), so counting ``def test_`` undercounts. Collecting in a subprocess is what the
    number in the README means, and it does not execute anything.
    """
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(r"runs the (\d+) tests", readme)
    assert match, "the README no longer says how many tests the suite runs"
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-o", "addopts=", "tests"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout
    collected = re.search(r"(\d+) tests? collected", out)
    assert collected, out[-400:]
    assert int(match.group(1)) == int(collected.group(1))


def test_the_docs_state_both_archive_versions():
    """History claimed every archive was version 2; the rANS option writes version 3 (§5.47)."""
    history = (ROOT / "docs" / "history.md").read_text(encoding="utf-8")
    mechanics = (ROOT / "docs" / "mechanics.md").read_text(encoding="utf-8")
    paper = PAPER.read_text(encoding="utf-8")
    assert "`version: 2`" in history and "version: 3" in history
    assert "in every `.thebat`" not in history
    assert "2 for Huffman archives" in paper and "3 for the optional rANS" in paper
    assert "version 2 is the Huffman format, 3 adds the" in mechanics
    # Neither the version nor its history is called constant any more.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for text in (history, mechanics, paper, readme):
        assert "version number that has never changed" not in text
        assert "a version that has never" not in text
        assert "a version that never changed" not in text


def test_the_pages_count_the_archives_the_data_has():
    """The survey's size belongs to the dataset; every page quotes it and nothing checked it."""
    data = json.loads((PAPER.parent / "data" / "results.json").read_text(encoding="utf-8"))
    runs, models = len(data["runs"]), len(data["models"])
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    index = (PAPER.parent / "index.html").read_text(encoding="utf-8")
    assert f"{runs} archives" in readme
    assert f"{runs} archives" in measurements
    assert f"{runs} archives" in index
    assert f"all {runs} archives" in PAPER.read_text(encoding="utf-8")
    assert f"{runs} archives ({models} models × {runs // models} configurations)" in PAPER.read_text(
        encoding="utf-8")
    assert ("two models" if models == 2 else f"{models} models") in readme


def test_the_index_names_the_torch_version_the_data_ran_on():
    """A version stamp on the dashboard page comes from the environment that produced the data."""
    data = json.loads((PAPER.parent / "data" / "results.json").read_text(encoding="utf-8"))
    short = ".".join(data["environment"]["torch"].split("+")[0].split(".")[:2])
    assert f"Torch {short}" in (PAPER.parent / "index.html").read_text(encoding="utf-8")


def test_the_layout_cost_matches_what_a_header_change_would_buy():
    """§5.49: the layout is a real share of a small archive, and the redundant fields are not."""
    import json

    payload = json.loads((PAPER.parent / "data" / "layout_cost.json").read_text(encoding="utf-8"))

    def row(model, mode):
        entry = next(m for m in payload["models"] if m["model"] == model)
        return next(m for m in entry["modes"] if m["mode"] == mode)

    sparse = row("conv-dominant", "sparse 0.95")
    codebook = row("conv-dominant", "codebook 16")
    big_codebook = row("§5.48 conv net", "codebook 16")

    assert sparse["layout_deflated"] < sparse["layout_raw"] / 2, "the layout has to compress"
    assert 10.0 < sparse["layout_share_percent"] < 15.0
    assert big_codebook["layout_share_percent"] < 2.0
    for mode in (sparse, codebook):
        assert mode["lean_archive_bytes"] < mode["archive_bytes"]
        assert 0.0 < mode["lean_saving_percent"] < 3.0, (
            "the section says the redundant fields are under 3%, not a redesign")

    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "What the next archive version would be worth" in section
    assert "layout_cost.json" in section
    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    assert "layout_cost_xeon.json" in measurements, "the earlier run has to be linked"


def test_the_overhead_decomposition_and_declined_table():
    """§5.49: the field arithmetic, and the shared table that is not worth a version."""
    import json

    payload = json.loads((PAPER.parent / "data" / "archive_overhead.json").read_text(encoding="utf-8"))

    def row(model, mode):
        entry = next(m for m in payload["models"] if m["model"] == model)
        return next(m for m in entry["modes"] if m["mode"] == mode)

    sparse = row("conv-dominant", "sparse 0.95")
    codebook = row("conv-dominant", "codebook 16")
    ternary = row("conv-dominant", "ternary 0.2")

    assert sparse["code_lengths"] == 4 * 256 and sparse["shared_table_saving"] == 3 * 256
    assert codebook["code_lengths"] == 4 * 16 and codebook["shared_table_saving"] == 3 * 16
    assert ternary["code_lengths"] == 4 * 3
    assert sparse["layout_json"] < 1400, "the layout is counted the way it is stored, not loose JSON"
    assert sparse["shared_deflate_bytes"] < sparse["deflate_bytes"], "sparse is the arm that helps"
    saving = 1 - sparse["shared_deflate_bytes"] / sparse["deflate_bytes"]
    assert 0.01 < saving < 0.05, "the section says 2.8%, not more"
    for other in (codebook, ternary):
        assert abs(1 - other["shared_deflate_bytes"] / other["deflate_bytes"]) < 0.01

    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "The fixed cost, taken apart" in section
    assert "measured, priced and declined" in section


def test_the_position_walk_matches_its_reference():
    """§5.49: the cumsum must be bit-exact, and it is honest about not speeding the decoder."""
    import json

    import numpy as np
    from weight_sharing import _positions_from_symbols

    def walk(symbols):
        positions, position, pending = [], 0, 0
        for symbol in np.asarray(symbols, dtype=np.int64).reshape(-1).tolist():
            if symbol == 255:
                pending += 255
                continue
            position += pending + int(symbol)
            pending = 0
            positions.append(position)
        return np.asarray(positions, dtype=np.int64)

    rng = np.random.default_rng(1)
    for size in (0, 1, 2, 7, 256):
        symbols = rng.integers(0, 256, size=size).astype(np.uint8)
        if size:
            symbols[rng.random(size) < 0.7] = 255
        assert np.array_equal(walk(symbols), _positions_from_symbols(symbols)), size
    assert np.array_equal(walk([255, 255, 3]), _positions_from_symbols([255, 255, 3]))
    assert _positions_from_symbols([255]).size == 0

    payload = json.loads((PAPER.parent / "data" / "sparse_positions.json").read_text(encoding="utf-8"))
    speeds = []
    for model in payload["models"]:
        for mode in model["modes"]:
            speeds.append(mode["positions_speedup"])
            assert 0.5 < mode["decompress_speedup"] < 1.5, (
                "the section says this step is not the bottleneck; a bigger number needs prose")
    assert min(speeds) < 1.0 < max(speeds), (
        "the E200HA reference has to show both the win and the small-stream loss")
    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "The loop that was not the bottleneck" in section
    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    assert "sparse_positions_xeon.json" in measurements, "the earlier run has to be linked"
    speeds = [mode["positions_speedup"] for model in payload["models"] for mode in model["modes"]]
    assert min(speeds) < 1.0 < max(speeds), "the smaller streams invert the cumsum win"
    old = json.loads((PAPER.parent / "data" / "sparse_positions_xeon.json").read_text(encoding="utf-8"))
    assert "Xeon" in old["machine"]["cpu"]

    def mode(model, name):
        entry = next(m for m in payload["models"] if m["model"] == model)
        return next(m for m in entry["modes"] if m["mode"] == name)

    conv = mode("conv-dominant", "sparse 0.9")
    wide = mode("conv-dominant", "sparse 0.95")
    big = mode("§5.48 conv net", "sparse 0.9")
    for quote in (f"{conv['positions_speedup']:.2f}×", f"{big['positions_speedup']:.2f}×",
                  f"{conv['vector_ms']:.2f} ms", f"{conv['decompress_vector_ms']:.2f} ms",
                  f"{conv['decompress_speedup']:.2f}×", f"{wide['decompress_speedup']:.2f}×"):
        assert quote in section, quote


def test_the_flat_code_price_matches_the_probe():
    """§5.49: a flat code is nearly free in codebook mode and a real cost in ternary."""
    import json

    payload = json.loads((PAPER.parent / "data" / "decode_speed.json").read_text(encoding="utf-8"))

    def row(model, mode):
        entry = next(m for m in payload["models"] if m["model"] == model)
        return next(m for m in entry["modes"] if m["mode"] == mode)

    codebook16 = row("conv-dominant", "codebook 16")
    assert codebook16["huffman_bits_per_symbol"] < codebook16["flat_bits_per_symbol"], (
        "the reason the vectorised walk fires on nothing: the widths are not uniform")
    assert codebook16["flat_archive_extra_percent"] < 1.0
    assert codebook16["decompress_speedup"] > 4.0
    assert row("conv-dominant", "ternary 0.2")["flat_archive_extra_percent"] > 10.0
    assert row("conv-dominant", "sparse 0.95")["flat_archive_extra_percent"] == 0.0, (
        "sparse never consults a code width, so flat must not move its bytes")

    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "A fixed-width code, priced" in section
    assert "--flat" in section
    assert f"{codebook16['decompress_speedup']:.2f}\u00d7" in section

    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    assert "decode_speed_xeon.json" in measurements, "the earlier run has to be linked"


def test_the_container_load_cost_matches_the_probe():
    """§5.49: deflate inflates faster than zip unpickles, and the prose quotes the probe."""
    import json

    payload = json.loads((PAPER.parent / "data" / "container_decode.json").read_text(encoding="utf-8"))
    assert payload["models"], "the probe has to have run"
    for model in payload["models"]:
        for mode in model["modes"]:
            rows = {row["container"]: row for row in mode["rows"]}
            assert set(rows) == {"zip", "packed", "deflate"}, mode["mode"]
            assert rows["deflate"]["bytes"] < rows["zip"]["bytes"]
            assert rows["deflate"]["load_ms"] < rows["zip"]["load_ms"], (
                "the claim the default rests on: inflate is cheaper than unpickling")
            assert rows["deflate"]["load_share_percent"] < 30.0

    small = next(m for m in payload["models"] if m["model"] == "conv-dominant")
    rows = {row["container"]: row for row
            in {mode["mode"]: mode for mode in small["modes"]}["codebook 16"]["rows"]}
    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert f"{rows['deflate']['load_ms']:.2f} ms" in section
    assert f"{rows['zip']['load_ms']:.2f} ms" in section
    net = next(m for m in payload["models"] if m["model"] == "§5.48 conv net")
    net_rows = {row["container"]: row for row
                in next(mode for mode in net["modes"] if mode["mode"] == "codebook 16")["rows"]}
    # Both decode times have to be deflate times, not one from each container.
    assert f"{rows['deflate']['decode_ms']:.2f} ms" in section
    assert f"{net_rows['deflate']['decode_ms']:.2f} ms" in section
    assert "11.64 ms" not in section
    assert "a fifth better" not in section
    assert "a third better" in section
    assert "container_decode.json" in section
    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    assert "container_decode_xeon.json" in measurements, "the earlier run has to be linked"
    tagged = json.loads((PAPER.parent / "data" / "container_decode_xeon.json").read_text(encoding="utf-8"))
    assert "Xeon" in tagged["machine"]["cpu"]
    tagged_model = next(m for m in tagged["models"] if m["model"] == "conv-dominant")
    tagged_rows = {row["container"]: row for row
                   in {mode["mode"]: mode for mode in tagged_model["modes"]}["codebook 16"]["rows"]}
    assert tagged_rows["deflate"]["load_ms"] < tagged_rows["zip"]["load_ms"], (
        "the section says the ordering is machine-independent")


def test_the_container_table_comes_from_the_runs():
    """5.49: the frontier in three containers, and the 26-byte counterexample that corrects 5.15."""
    import json

    data = PAPER.parent / "data"
    seeds = [
        json.loads((data / name).read_text(encoding="utf-8"))
        for name in ("conv_dominant.json", "conv_dominant_s1.json", "conv_dominant_s2.json")
    ]

    def mean_ratio(index, container):
        values = [p["rows"][index].get("bytes_by_container", {}).get(container, {}).get("ratio")
                  for p in seeds]
        values = [v for v in values if v is not None]
        return sum(values) / len(values)

    # codebook 16 is row 1: the row the section quotes in its prose
    assert round(mean_ratio(1, "zip"), 2) == 5.19
    assert round(mean_ratio(1, "deflate"), 2) == 7.28
    assert round(mean_ratio(1, "packed"), 2) == 7.30

    containers = json.loads((data / "conv_containers.json").read_text(encoding="utf-8"))
    small = containers["models"][1]
    assert small["parameters"] < containers["models"][0]["parameters"]
    codebook16 = small["schemes"][0]
    assert codebook16["deflate_bytes"] - codebook16["packed_bytes"] == 26, (
        "the counterexample to 'deflate is never larger than packed'"
    )
    ternary = {s["scheme"]: s for s in small["schemes"]}["ternary 0.2"]
    assert ternary["deflate_bytes"] < ternary["packed_bytes"], "where redundancy exists, deflate wins"

    section = PAPER.read_text(encoding="utf-8").split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "Table 51" in section
    assert "26 bytes larger" in section
    assert "29% of the archive" in section
    measurements = (PAPER.parent / "measurements.md").read_text(encoding="utf-8")
    assert "conv_containers_xeon.json" in measurements, "the earlier run has to be linked"
    tagged = json.loads((data / "conv_containers_xeon.json").read_text(encoding="utf-8"))
    assert "Xeon" in tagged["machine"]["cpu"]
    for ref_model, tag_model in zip(containers["models"], tagged["models"]):
        for ref_scheme, tag_scheme in zip(ref_model["schemes"], tag_model["schemes"]):
            assert abs(ref_scheme["zip_bytes"] - tag_scheme["zip_bytes"]) <= 64
            assert abs(ref_scheme["deflate_bytes"] - tag_scheme["deflate_bytes"]) <= 70
    mechanics = (PAPER.parent / "mechanics.md").read_text(encoding="utf-8")
    assert "too strong a claim" in mechanics, "5.15's summary has to carry the counterexample"


def test_the_conv_dominant_section_quotes_its_runs():
    """5.49: kernels at 81% of the weights, and a container that dominates a small archive."""
    import json

    data = PAPER.parent / "data"
    seeds = [
        json.loads((data / name).read_text(encoding="utf-8"))
        for name in ("conv_dominant.json", "conv_dominant_s1.json", "conv_dominant_s2.json")
    ]
    assert [p["seed"] for p in seeds] == [0, 1, 2]
    assert seeds[0]["conv_share_percent"] > 80.0, "the point of the model"
    assert seeds[0]["parameters"] < 30_000

    def delta(payload, arm):
        return {r["setting"]: r for r in payload["rows"]}[arm]["delta_points"]

    codebook = [delta(p, "codebook 16") for p in seeds]
    assert max(codebook) < 0.5 and min(codebook) > -0.5, "5.49 says the codebook transfers"
    trained = [delta(p, "ternary, trained through the quantiser") for p in seeds]
    assert sum(trained) / 3 > -2.5, "the trained arm still holds on kernels"
    sparse = [delta(p, "sparse 0.95, full stack") for p in seeds]
    assert all(s < -80.0 for s in sparse), "post-training sparse is still chance"

    containers = json.loads((data / "conv_containers.json").read_text(encoding="utf-8"))
    overhead = [s["overhead_bytes"] for m in containers["models"] for s in m["schemes"]]
    assert max(overhead) - min(overhead) < 200.0, (
        "the whole argument is that the overhead is per tensor, not per weight"
    )
    assert len(containers["models"]) == 2
    big, small = containers["models"]
    assert small["parameters"] < big["parameters"]
    for model in containers["models"]:
        for scheme in model["schemes"]:
            assert scheme["zip_bytes"] >= scheme["packed_bytes"]
            assert scheme["overhead_percent"] > 15.0

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.49 A conv-dominant model")[1].split("<h2>")[0]
    assert "Table 49" in section and "Table 50" in section
    assert "81.18%" in section
    assert "5,996" in section and "6,140" in section, "the fixed overhead is quoted"
    assert f"\u2212{abs(sum(codebook) / 3):.2f}" in section

    readme = (PAPER.parent.parent / "README.md").read_text(encoding="utf-8")
    assert "paper \u00a75.49, Tables 49\u201351" in readme


def test_the_conv_section_reports_its_cross_machine_run():
    """5.48: three seeds on a second CPU keep the ranking and the sparse negative."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "conv_task_means.json").read_text(encoding="utf-8"))
    other = [json.loads((data / f"conv_task{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    seeds = [json.loads((data / f"conv_task{tag}_xeon.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [0, 1, 2]
    assert [p["seed"] for p in other] == [0, 1, 2]
    assert all("Atom" in p["machine"]["cpu"] for p in other)
    assert "Atom" in means["device"]
    assert means["runtime_seconds"] == [2168, 712, 703], "the runtime correction is recorded"

    for row in means["rows"]:
        index = [r["setting"] for r in other[0]["rows"]].index(row["setting"])
        deltas = [p["rows"][index]["delta_points"] for p in other]
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02, row["setting"]
        assert abs((max(deltas) - min(deltas)) - row["delta_span"]) < 0.02

    def mean_delta(payloads, arm):
        return sum({r["setting"]: r for r in p["rows"]}[arm]["delta_points"]
                   for p in payloads) / 3

    arms = [row["setting"] for row in means["rows"]]
    moves = {arm: abs(mean_delta(other, arm) - mean_delta(seeds, arm)) for arm in arms}
    assert max(moves.values()) <= 2.5, moves
    assert abs(moves["ternary 0.1"] - 2.40) < 0.02, "the paragraph quotes this move"
    assert moves["codebook 16"] < 0.1 and moves["ternary, trained through the quantiser"] < 0.5

    for row in means["rows"]:
        reference_bytes = sum({r["setting"]: r for r in p["rows"]}[row["setting"]]["archive_bytes"]
                              for p in seeds) / 3
        assert abs(reference_bytes - row["archive_bytes"]) <= 100, row["setting"]

    for payloads in (other, seeds):
        base = sum(p["baseline_accuracy"] for p in payloads) / 3
        kept = base + mean_delta(payloads, "sparse 0.95, full stack")
        assert kept < 15.0, "the sparse negative has to stay a negative on both machines"

    ranked = sorted(arms[1:], key=lambda name: mean_delta(other, name), reverse=True)
    ranked_ref = sorted(arms[1:], key=lambda name: mean_delta(seeds, name), reverse=True)
    assert ranked[:2] == ranked_ref[:2] == [
        "codebook 16, trained through the quantiser", "codebook 16"], ranked

    section = PAPER.read_text(encoding="utf-8").split("5.48 A conv net")[1].split("<h2>")[0]
    assert "Atom x5-Z8350" in section
    for quote in ("Xeon", "2.40", "0.07", "8.54", "38.51", "2,168", "conv_task_means.json"):
        assert quote in section, quote
    assert "\u201c212 s\u201d" in section, "the correction is told, not silently dropped"
    assert "conv_hardware.json" not in section


def test_the_conv_script_records_which_machine_ran_it():
    """A hardware difference has to be attributable, so every run says where it came from."""
    import sys

    sys.path.insert(0, str(PAPER.parent.parent / "scripts"))
    from conv_task import provenance

    info = provenance()
    assert set(info) == {"cpu", "threads", "torch"}
    assert isinstance(info["threads"], int) and info["threads"] >= 1
    assert info["cpu"]


def test_the_conv_section_quotes_its_runs():
    """5.48 claims the frontier transfers to 4-D kernels and the sparse headline does not."""
    import json

    def load(name):
        return json.loads((PAPER.parent / "data" / name).read_text(encoding="utf-8"))

    payloads = [load("conv_task.json"), load("conv_task_s1.json"), load("conv_task_s2.json")]
    assert [payloads[0]["seed"], payloads[1]["seed"], payloads[2]["seed"]] == [0, 1, 2]
    assert payloads[0]["conv_share_percent"] < 5.0, "the section says the archive is mostly linear"

    def delta(payload, setting):
        return {row["setting"]: row for row in payload["rows"]}[setting]["delta_points"]

    codebook = [delta(p, "codebook 16") for p in payloads]
    assert max(codebook) < 0.0, "the codebook must cost accuracy on every seed"
    assert min(codebook) > -1.0, "5.48 says the codebook transfers"

    trained = [delta(p, "ternary, trained through the quantiser") for p in payloads]
    post = [delta(p, "ternary 0.2") for p in payloads]
    assert all(t - p > 8.0 for t, p in zip(trained, post)), (
        "the section's point is that the trained arm is the one that works; seed 2's post-training "
        "arm was 14 points better than the other two, so the bound is the mean, not the worst seed"
    )
    assert min(trained) > -2.1, "the conv net's trained ternary is the paper's best arm"

    sparse = [delta(p, "sparse 0.95, trained through the quantiser") for p in payloads]
    mean_sparse = sum(sparse) / len(sparse)
    assert mean_sparse < -4.0, "5.48 says the sparse result does not transfer"
    assert max(sparse) - min(sparse) > 2.0, (
        "the correction: one draw overstated the loss, so the section quotes a mean and a span"
    )
    assert min(sparse) > -10.5, "the worst seed is the tail the section's span has to cover"

    layers = payloads[0]["per_layer_codebook"]
    assert layers["conv1.weight"]["bits_per_weight"] > 3 * layers["fc1.weight"]["bits_per_weight"]

    def minus(value):
        return f"\u2212{abs(value):.2f}"

    html = PAPER.read_text(encoding="utf-8")
    section = html.split("5.48 A conv net")[1].split("<h2>")[0]
    assert minus(mean_sparse) in section
    mean_post = sum(post) / len(post)
    assert minus(mean_post) in section, "the post-training arm is quoted as a mean too"
    assert minus(sum(codebook) / len(codebook)) in section
    assert minus(sum(trained) / len(trained)) in section
    assert "worst one" in section, "the section must carry the single-seed correction"
    assert "Table 47" in section and "Table 48" in section


def test_the_codebook_sweep_reproduces_on_the_earlier_xeon():
    """§5.50: seed 0 on the earlier Xeon reproduces the ratios and the knee."""
    import json

    data = PAPER.parent / "data"
    reference = json.loads((data / "codebook_sweep.json").read_text(encoding="utf-8"))
    other = json.loads((data / "codebook_sweep_xeon.json").read_text(encoding="utf-8"))
    assert other["seed"] == reference["seed"] == 0
    assert other["epochs"] == reference["epochs"]
    assert other["parameters"] == reference["parameters"]
    assert "Atom" in reference["machine"]["cpu"]
    assert "Xeon" in other["machine"]["cpu"], "the check file has to name the earlier machine"

    ref = {row["codebook_size"]: row for row in reference["rows"]}
    alt = {row["codebook_size"]: row for row in other["rows"]}
    assert ref.keys() == alt.keys()
    for size in ref:
        assert abs(alt[size]["accuracy"] - other["baseline_accuracy"]
                   - alt[size]["delta_points"]) < 0.02, "deltas are against this machine's baseline"
        assert round(abs(ref[size]["ratio"] - alt[size]["ratio"]), 2) <= 0.06, size
        assert round(abs(ref[size]["deflate_ratio"] - alt[size]["deflate_ratio"]), 2) <= 0.06, size

    means = json.loads((data / "codebook_sweep_means.json").read_text(encoding="utf-8"))
    spans = {row["codebook_size"]: row["delta_span"] for row in means["rows"]}
    moves = {size: abs(ref[size]["delta_points"] - alt[size]["delta_points"]) for size in ref}
    assert max(moves.values()) <= 0.75, moves
    for size, move in moves.items():
        assert move <= spans[size], (size, move, spans[size])
    assert moves[4] > max(v for k, v in moves.items() if k != 4), "the knee is the row that moves most"
    assert alt[4]["accuracy"] < 96.8
    assert alt[8]["accuracy"] > alt[4]["accuracy"] + 1.5, "the cliff between K = 4 and K = 8 is the claim"

    section = PAPER.read_text(encoding="utf-8").split("5.50 The payload knee")[1].split("<h2>")[0]
    assert "codebook_sweep_xeon_means.json" in section
    assert "Xeon" in section
    assert "0.27" in section and "1.91" in section and "1.64" in section


def test_the_per_layer_choice_is_measured_and_priced():
    """§5.51: the classifier is where K = 4 breaks, and mixing sits above the uniform chord."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "layer_choice_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"layer_choice{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]

    def seed_row(payload, layer, size):
        return next(r for r in payload["single_layer"]
                    if r["layer"] == layer and r["codebook_size"] == size)

    single = {(row["layer"], row["codebook_size"]): row for row in means["single_layer"]}
    for (layer, size), row in single.items():
        deltas = [seed_row(payload, layer, size)["delta_points"] for payload in seeds]
        assert row["delta_by_seed"] == deltas
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02, (layer, size)

    # Every tensor is indifferent at K = 16, and at K = 4 the classifier is the one that breaks.
    for layer in means["layers"]:
        assert abs(single[(layer, 16)]["delta_points"]) <= 0.05, layer
    k4 = {layer: single[(layer, 4)]["delta_points"] for layer in means["layers"]}
    assert k4["fc.weight"] < min(k4["conv1.weight"], k4["conv2.weight"], k4["conv3.weight"])
    assert k4["fc.weight"] < -0.5 and k4["conv3.weight"] > -0.2
    assert single[("conv3.weight", 4)]["payload_bytes"] < single[("conv3.weight", 16)]["payload_bytes"] / 2

    uniform = {row["codebook_size"]: row for row in means["uniform"]}
    assert abs(uniform[4]["delta_points"] - (-1.91)) < 0.02, "5.50 recorded -1.91 for K = 4"
    assert abs(uniform[8]["delta_points"] - (-0.21)) < 0.02, "5.50 recorded -0.21 for K = 8"

    kernels = means["kernels_at_k4_classifier_at_k16"]
    assert kernels["payload_bytes"] < uniform[8]["payload_bytes"]
    endpoint = set(means["layers"]) - {"fc.weight"}
    for payload, recorded in zip(seeds, kernels["delta_by_seed"]):
        step = next(r for r in payload["path"] if r["step"] == 3)
        assert step["delta_points"] == recorded
        assert {r["layer"] for r in payload["path"] if 0 < r["step"] <= 3} == endpoint, (
            "the same endpoint on every seed: kernels at K = 4, classifier at K = 16")
        assert payload["path"][-1]["layer"] == "fc.weight", "the classifier is downgraded last"
        assert payload["path"][-1]["codebook_size"] == 4
        # and the mixture beats the uniform curve interpolated at its own payload
        span = uniform[8]["payload_bytes"] - uniform[4]["payload_bytes"]
        fraction = (step["payload_bytes"] - uniform[4]["payload_bytes"]) / span
        chord = uniform[4]["delta_points"] + fraction * (uniform[8]["delta_points"] - uniform[4]["delta_points"])
        assert step["delta_points"] > chord + 0.1, (payload["seed"], step["delta_points"], chord)

    assert kernels["gain_vs_chord"] > 0.5
    for payload, gain in zip(seeds, kernels["gain_vs_chord_by_seed"]):
        assert gain > 0.1, "every seed has to sit above the chord, not just the mean"

    # What it buys is payload, not accuracy: at the K = 8 payload the mean is inside the spread.
    at8 = means["at_k8_payload"]
    assert at8["payload_bytes"] < uniform[8]["payload_bytes"]
    assert at8["delta_span"] > uniform[8]["delta_span"]

    section = PAPER.read_text(encoding="utf-8").split("5.51 Which tensor")[1].split("<h2>")[0]
    assert "Table 53" in section
    for text in ("docs/data/layer_choice_means.json", "6,706", "1,718", "0.80",
                 "\u22121.91", "\u22120.42", "20.4%"):
        assert text in section, text


def test_the_per_tensor_field_is_a_real_archive():
    """§5.52: the mixture ships, saves 18% of deflate, and needs no new version."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "mixed_archive_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"mixed_archive{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    choices = [json.loads((data / f"layer_choice{tag}.json").read_text(encoding="utf-8"))
               for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [row["seed"] for row in seeds] == [0, 1, 2]
    assert means["decodes_to_stitched_tensors"]
    assert means["format_version"] == 2, "a mixture needs no new archive version"

    mixed, uniform = means["mixed"], means["uniform_k8"]
    assert mixed["zip_bytes"] < uniform["zip_bytes"]
    assert mixed["deflate_bytes"] < uniform["deflate_bytes"]
    assert mixed["payload_bytes"] < uniform["payload_bytes"]
    saved = uniform["deflate_bytes"] - mixed["deflate_bytes"]
    assert saved == means["deflate_saved_bytes"]
    assert saved > 50 * means["header_bytes"]["deflate"], "the field has to pay for itself"
    assert means["header_bytes"]["deflate"] < means["header_bytes"]["packed"]

    for row in seeds:
        expected = (row["uniform_k8"]["bytes"]["zip"]
                    - (row["uniform_k8"]["payload_bytes"] - row["mixed"]["payload_bytes"]))
        assert abs(expected - row["estimate_zip_bytes"]) < 2
        assert abs(row["mixed"]["bytes"]["zip"] - row["estimate_zip_bytes"]) < 400
        assert row["format_version"] == 2
        assert row["decodes_to_stitched_tensors"]

    # The real archive is the stitched mixture §5.51 scored, seed by seed.
    for row, choice in zip(seeds, choices):
        step = next(r for r in choice["path"] if r["step"] == 3)
        assert row["mixed"]["delta_points"] == step["delta_points"], row["seed"]
        assert abs(row["mixed"]["payload_bytes"] - step["payload_bytes"]) < 0.01
    assert abs(mixed["delta_points"] - (-0.42)) < 0.01
    assert abs(uniform["delta_points"] - (-0.21)) < 0.01

    section = PAPER.read_text(encoding="utf-8").split("5.52 The per-tensor field")[1].split("<h2>")[0]
    assert "Table 54" in section
    for text in ("13,043", "7,727", "1,723", "182", "82 times", "version 2",
                 "docs/data/mixed_archive_means.json"):
        assert text in section, text


def test_the_per_layer_search_is_exhaustive_and_beats_the_walk():
    """§5.53: the grid, the assignment it picks, and the non-additivity it exposes."""
    import itertools
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "layer_search_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"layer_search{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [row["seed"] for row in seeds] == [0, 1, 2]

    rows = {row["assignment"]: row for row in means["rows"]}
    expected = {"/".join(str(level) for level in combo)
                for combo in itertools.product(means["levels"], repeat=4)}
    assert set(rows) == expected and len(rows) == 16, "every assignment of two levels to four tensors"
    for key, row in rows.items():
        deltas = [next(r for r in payload["rows"] if r["assignment"] == key)["delta_points"]
                  for payload in seeds]
        assert row["delta_by_seed"] == deltas
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02
        assert row["delta_span"] == round(max(deltas) - min(deltas), 2)

    # The all-16 row is the archive §5.50 measured, seed by seed.
    sweep = {row["codebook_size"]: row
             for row in json.loads((data / "codebook_sweep.json").read_text(encoding="utf-8"))["rows"]}
    seed0 = {row["assignment"]: row for row in seeds[0]["rows"]}
    assert seed0["16/16/16/16"]["zip_bytes"] == sweep[16]["archive_bytes"]
    # Same weights and same format; the two runs used different zlib builds, so the
    # deflate stream can move by a few bytes. zip is the container the identity is on.
    assert abs(seed0["16/16/16/16"]["deflate_bytes"] - sweep[16]["deflate_bytes"]) <= 4

    best = means["best_under_k8_bytes"]
    k8 = means["uniform_k8"]
    assert best["assignment"] == "16/16/4/16", "best mean under the K = 8 size"
    assert best["deflate_bytes"] < k8["deflate_bytes"]
    assert best["delta_span"] > k8["delta_span"], "and its mean rests on a wider spread"
    # The byte claim is a different row: same mean accuracy, 17% fewer bytes.
    equal = rows["16/4/4/16"]
    assert abs(equal["delta_points"] - k8["delta_points"]) < 0.01
    assert equal["deflate_bytes"] < 0.9 * k8["deflate_bytes"]
    assert abs(k8["deflate_bytes"] - 9450) <= 25, "naming all four at 8 costs about 20 B"

    # The walk's endpoint is cheaper and worse: a frontier point, not a dominated one.
    greedy = rows["4/4/4/16"]
    assert greedy["deflate_bytes"] < equal["deflate_bytes"]
    assert greedy["delta_points"] < equal["delta_points"]
    assert means["greedy_dominated_by"] == [], "nothing dominates the walk's answer"

    # Losses are not addends: the worst assignment costs more bytes than all-K = 4.
    worst = min(rows.values(), key=lambda row: row["delta_points"])
    assert worst["assignment"] == "4/16/4/4"
    assert worst["deflate_bytes"] > rows["4/4/4/4"]["deflate_bytes"]
    assert worst["delta_span"] > 4.0
    assert abs(rows["4/4/4/4"]["delta_points"] - (-1.91)) < 0.02, "5.50 recorded -1.91"

    section = PAPER.read_text(encoding="utf-8").split("5.53 Enumerate the choice")[1].split("<h2>")[0]
    assert "Table 55" in section
    for text in ("16/16/4/16", "9,063", "16/4/4/16", "7,818", "1,632", "17.3%", "95 B", "4.82"):
        assert text in section, text


def test_the_three_level_grid_retires_the_two_level_frontier():
    """§5.54: K = 8 per tensor halves the price of near-zero loss and dominates §5.52."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "layer_frontier_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"layer_frontier{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]
    assert means["levels"] == [4, 8, 16]
    assert len(means["rows"]) == 81, "three levels on four tensors"

    rows = {row["assignment"]: row for row in means["rows"]}
    kept = means["frontier"]
    assert {row["assignment"] for row in means["frontier_rows"]} == set(kept)
    assert len(kept) == 13
    # no frontier row is beaten on both axes
    for key in kept:
        row = rows[key]
        for other in means["rows"]:
            assert not (other["deflate_bytes"] <= row["deflate_bytes"]
                        and other["delta_points"] > row["delta_points"] + 0.005
                        and other["assignment"] != key), (key, other["assignment"])

    for key in ("8/8/8/16", "16/4/4/8", "16/4/4/16"):
        row = rows[key]
        deltas = [next(r for r in payload["rows"] if r["assignment"] == key)["delta_points"]
                  for payload in seeds]
        assert row["delta_by_seed"] == deltas
        assert abs(sum(deltas) / 3 - row["delta_points"]) < 0.02

    # The middle level retires §5.52's assignment: same mean, 513 B fewer bytes.
    shipped = rows["4/4/4/16"]
    better = rows["16/4/4/8"]
    assert better["deflate_bytes"] < shipped["deflate_bytes"]
    assert better["delta_points"] >= shipped["delta_points"] - 0.01
    assert "4/4/4/16" not in kept, "the two-level frontier point is dominated once 8 is allowed"
    assert better["delta_span"] < shipped["delta_span"]

    # And near-zero loss halves its price.
    kernels8 = rows["8/8/8/16"]
    uniform16 = rows["16/16/16/16"]
    assert kernels8["deflate_bytes"] < 0.85 * uniform16["deflate_bytes"]
    assert abs(kernels8["delta_points"] - uniform16["delta_points"]) < 0.02
    assert kernels8["delta_span"] < uniform16["delta_span"]
    assert kernels8["delta_span"] < means["uniform_k8"]["delta_span"], (
        "narrower than either uniform setting, which is what the section quotes")

    # The budget answer §5.53 gave does not move.
    assert means["cheapest_as_good_as_k8"]["assignment"] == "16/4/4/16"

    section = PAPER.read_text(encoding="utf-8").split("5.54 The middle level")[1].split("<h2>")[0]
    assert "Table 56" in section
    for text in ("8/8/8/16", "10,090", "2,534", "20.1%", "16/4/4/8", "7,210", "513 B", "13 points"):
        assert text in section, text


def test_the_field_is_worth_little_when_one_matrix_dominates():
    """§5.55: on the 52k conv net, fc1 is 96.4% of the weights and the field buys almost nothing."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "conv_grid_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"conv_grid{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["model"] == "conv"
    assert means["weights"] == ["conv1.weight", "conv2.weight", "fc1.weight", "fc2.weight"]
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]
    assert len(means["rows"]) == 81, "three levels on four tensors"
    assert len(means["frontier"]) == 21
    rows = {row["assignment"]: row for row in means["rows"]}

    # The plain archives are measured, not derived: the all-default row is the plain K = 16 one.
    assert means["plain_k16"]["deflate_bytes"] == rows["16/16/16/16"]["deflate_bytes"]
    assert means["plain_k8"]["deflate_bytes"] < rows["8/8/8/8"]["deflate_bytes"]

    # fc1 holds 96.4% of the weights, so the frontier steps with its K and nowhere else:
    # inside the fc1 = 8 step the other three tensors move 690 B, across it 5,866 B.
    inside = rows["8/16/8/16"]["deflate_bytes"] - rows["4/4/8/4"]["deflate_bytes"]
    across = rows["4/4/8/4"]["deflate_bytes"] - rows["16/16/4/16"]["deflate_bytes"]
    assert inside == 598 and across == 5866
    assert across > 8 * inside

    # At the K = 8 archive's size the field saves nothing in bytes ...
    best8 = means["best_under_k8_bytes"]
    assert best8["assignment"] == "8/4/8/16"
    assert best8["deflate_bytes"] == means["plain_k8"]["deflate_bytes"]
    # ... and at the K = 16 size it saves 39 B, smaller than its own header.
    best16 = means["best_under_k16_bytes"]
    assert best16["assignment"] == "8/16/16/16"
    saving = means["plain_k16"]["deflate_bytes"] - best16["deflate_bytes"]
    assert saving == 39

    # Which is why §5.54's 20% does not transfer: 1,632 B there against 39 B here.
    small = json.loads((data / "layer_frontier_means.json").read_text(encoding="utf-8"))
    small_saving = small["uniform_k16"]["deflate_bytes"] \
        - small["rows"][[row["assignment"] for row in small["rows"]].index("8/8/8/16")]["deflate_bytes"]
    assert small_saving == 2534 and small_saving > 40 * saving

    section = PAPER.read_text(encoding="utf-8").split("5.55 The field on a model with one big matrix")[1]
    section = section.split("<h2>")[0]
    assert "Table 57" in section
    for text in ("50,176", "52,040", "96.4%", "18,560", "26,485", "39 B", "5,866", "690 B", "1,632 B"):
        assert text in section, text


def test_the_row_codebooks_are_priced_on_the_archived_basis():
    """§5.56: rows cost 5,451 B more at K = 16, and the 75% walk gives 2,037 B back."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "row_codebook_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"row_codebook{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["target"] == "fc1.weight"
    assert means["rows"] == 64 and means["row_weights"] == 784
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]
    assert means["walk_steps"] == 129, "64 rows, two moves each, plus the start"
    for row in means["per_row"]:
        assert sum(row["rows_at"].values()) == 64

    whole = {row["level"]: row for row in means["whole"]}
    assert whole[4]["payload_bytes"] < whole[8]["payload_bytes"] < whole[16]["payload_bytes"]
    assert whole[4]["delta_points"] < whole[8]["delta_points"] < whole[16]["delta_points"]

    # Both arms are scored on the archived basis: rows at 16 sit within 0.1 points of the
    # single codebook, not 0.3 above it as they did when the kernels were left in FP32.
    for payload in seeds:
        rows16 = payload["per_row"]["checkpoints"][0]["accuracy"]
        single16 = payload["whole"][2]["accuracy"]
        assert abs(rows16 - single16) < 0.2, "the rows are not credited with the kernels' bits"

    rows16 = means["per_row"][0]
    assert rows16["rows_at"] == {"16": 64}
    assert round(rows16["payload_bytes"] - whole[16]["payload_bytes"]) == 5451
    assert rows16["delta_points"] == -0.29 and whole[16]["delta_points"] == -0.28

    # The 75% walk is 2,037 B below the single codebook for the same mean accuracy.
    walked = means["per_row"][5]
    assert walked["budget_share"] == 0.75
    assert walked["rows_at"] == {"4": 22, "8": 13, "16": 29}
    assert walked["payload_bytes"] < whole[16]["payload_bytes"]
    assert walked["delta_points"] >= whole[16]["delta_points"] - 0.01
    assert round(whole[16]["payload_bytes"] - walked["payload_bytes"]) == 2037

    section = PAPER.read_text(encoding="utf-8").split("5.56 The row, inside the one big matrix")[1]
    section = section.split("<h2>")[0]
    assert "Table 58" in section
    for text in ("A correction", "0.42", "5,451", "2,037", "7.8%", "23,949"):
        assert text in section, text


def test_the_row_layer_ships_as_an_archive():
    """§5.57: the row layer is a format, 13.1% smaller than K = 16 at the 70% budget."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "row_archive_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"row_archive{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]
    assert len(means["archives"]) == 7
    assert all(row["container_round_trip"] for row in means["archives"]), (
        "every archive must decode through packed and zlib to the same weights")
    assert [row["label"] for row in seeds[0]["archives"]] == [row["label"] for row in means["archives"]]

    by = {row["label"]: row for row in means["archives"]}
    single8, single16 = by["one codebook, K = 8"], by["one codebook, K = 16"]
    rows100, rows80, rows70 = by["rows at 100%"], by["rows at 80%"], by["rows at 70%"]
    assert rows100["kind"] == rows80["kind"] == "codebook-rows"
    assert single8["deflate_bytes"] < single16["deflate_bytes"]
    # Paying for 64 codebooks costs 5,014 B and buys nothing in accuracy ...
    assert rows100["deflate_bytes"] - single16["deflate_bytes"] == 5014
    assert rows100["delta_points"] <= single16["delta_points"] + 0.01
    # ... the budget walk pays it back: 703 B at 80%, 3,482 B at 70%.
    assert single16["deflate_bytes"] - rows80["deflate_bytes"] == 703
    assert single16["deflate_bytes"] - rows70["deflate_bytes"] == 3482
    assert rows70["delta_points"] >= single16["delta_points"] - 0.05
    assert sum(rows70["rows_at"].values()) == 64

    section = PAPER.read_text(encoding="utf-8").split("5.57 The row layer, in the archive")[1]
    section = section.split("<h2>")[0]
    assert "Table 59" in section
    for text in ("5,014", "13.1%", "703 B", "3.67", "0.21 points", "1,024 codebooks"):
        assert text in section, text


def test_the_row_layer_is_priced_by_row_width():
    """§5.58: 2.6% of deflate at 432 weights a row, 3.6% at 288, nothing at 144."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "row_small_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"row_small{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["model"] == "conv-dominant"
    assert means["targets"] == ["fc.weight", "conv3.weight", "conv2.weight"]
    assert means["seeds"] == [payload["seed"] for payload in seeds] == [0, 1, 2]
    assert len(means["archives"]) == 17, "two single-codebook references and three targets"
    assert all(row["container_round_trip"] for row in means["archives"])
    by_label = {row["label"]: row for row in means["archives"]}
    assert len(by_label) == 17

    single16 = by_label["one codebook, K = 16"]
    assert by_label["rows fc.weight at 100%"]["rows_at"] == {"16": 10}
    assert by_label["rows conv3.weight at 100%"]["rows_at"] == {"16": 48}
    assert by_label["rows conv2.weight at 100%"]["rows_at"] == {"16": 32}

    # The saving falls with the row's width: 323 B at 432 weights, 458 B at 288, nothing at 144.
    assert single16["deflate_bytes"] - by_label["rows fc.weight at 60%"]["deflate_bytes"] == 323
    assert single16["deflate_bytes"] - by_label["rows fc.weight at 70%"]["deflate_bytes"] == 128
    assert single16["deflate_bytes"] - by_label["rows conv3.weight at 60%"]["deflate_bytes"] == 458
    narrow = by_label["rows conv2.weight at 60%"]
    assert narrow["deflate_bytes"] > single16["deflate_bytes"], "a 144-weight row never pays"
    assert narrow["delta_points"] <= single16["delta_points"] - 0.05

    section = PAPER.read_text(encoding="utf-8").split("5.58 Where the row stops paying")[1]
    section = section.split("<h2>")[0]
    assert "Table 60" in section
    for text in ("13.1%", "2.6%", "3.6%", "614 B", "0.65 bits", "3.56"):
        assert text in section, text


def test_the_auto_policy_declines_without_a_cost():
    """§5.59: auto takes the rows on the wide matrix and costs 0 B where it declines."""
    import json

    data = PAPER.parent / "data"
    big = json.loads((data / "row_auto_means.json").read_text(encoding="utf-8"))
    small = json.loads((data / "row_auto_small_means.json").read_text(encoding="utf-8"))
    big_seeds = [json.loads((data / f"row_auto{tag}.json").read_text(encoding="utf-8"))
                 for tag in ("", "_s1", "_s2")]
    small_seeds = [json.loads((data / f"row_auto_small{tag}.json").read_text(encoding="utf-8"))
                   for tag in ("", "_s1", "_s2")]
    assert big["shares"] == small["shares"] == ["auto"]
    assert big_seeds[0]["seed"] == small_seeds[0]["seed"] == 0
    assert all(row["container_round_trip"] for row in big["archives"] + small["archives"])

    big_plain = next(row for row in big["archives"] if row["label"] == "one codebook, K = 16")
    big_auto = next(row for row in big["archives"] if row["label"] == "rows fc1.weight auto")
    assert big_auto["kind"] == "codebook-rows"
    assert big_plain["deflate_bytes"] - big_auto["deflate_bytes"] == 488
    assert big_auto["delta_points"] >= big_plain["delta_points"] - 0.01

    # The guard: never larger than the archive it would have written, on any seed.
    for payload in big_seeds + small_seeds:
        plain = payload["archives"][1]
        for row in payload["archives"][2:]:
            assert row["deflate_bytes"] <= plain["deflate_bytes"], (payload["model"], row["label"])

    # Where the row does not pay the policy declines, and the archive is the plain one.
    assert small["archives"][1]["kind"] == "codebook"
    for row in small["archives"][2:]:
        assert row["kind"] == "codebook"
        assert row["deflate_bytes"] == small["archives"][1]["deflate_bytes"] == 12_624
        assert row["delta_points"] == small["archives"][1]["delta_points"]

    section = PAPER.read_text(encoding="utf-8").split("5.59 Letting the archive choose")[1]
    section = section.split("<h2>")[0]
    assert "Table 61" in section
    for text in ("488 B", "1.8%", "two of the three", "byte-identical"):
        assert text in section, text


def test_the_bare_auto_policy_costs_nothing_where_it_declines():
    """§5.60: '--row-codebook auto' on three models, and the MLP win the guard declines."""
    import json

    data = PAPER.parent / "data"
    means = {name: json.loads((data / f"{name}_means.json").read_text(encoding="utf-8"))
             for name in ("row_bare", "row_bare_small", "row_bare_mlp", "row_mlp")}
    assert all(row["container_round_trip"]
               for name in means for row in means[name]["archives"])

    conv = means["row_bare"]["archives"]
    plain_conv = next(row for row in conv if row["label"] == "one codebook, K = 16")
    auto_conv = next(row for row in conv if row["label"] == "rows auto, every tensor")
    assert plain_conv["deflate_bytes"] - auto_conv["deflate_bytes"] == 487
    assert auto_conv["kinds"]["fc1.weight"] == "codebook-rows"
    assert auto_conv["delta_points"] >= plain_conv["delta_points"] - 0.01

    # A decline is the plain archive to the byte, on both models the policy says no to.
    for name in ("row_bare_small", "row_bare_mlp"):
        plain = next(row for row in means[name]["archives"]
                     if row["label"] == "one codebook, K = 16")
        auto = next(row for row in means[name]["archives"]
                    if row["label"] == "rows auto, every tensor")
        assert auto["deflate_bytes"] == plain["deflate_bytes"], name
        assert "codebook-rows" not in set((auto["kinds"] or {}).values()), name

    # The MLP's rows are the biggest win in the run, and auto declines it: 15.7% for 0.09.
    mlp = means["row_mlp"]["archives"]
    plain_mlp = next(row for row in mlp if row["label"] == "one codebook, K = 16")
    rows_70 = next(row for row in mlp if row["label"] == "rows fc1.weight at 70%")
    assert plain_mlp["deflate_bytes"] - rows_70["deflate_bytes"] == 7878
    assert rows_70["delta_points"] > plain_mlp["delta_points"]

    # Width and row spread are recorded because neither predicts which tensor pays.
    conv_rows = means["row_bare"]["rows"]["fc1.weight"]
    mlp_rows = means["row_bare_mlp"]["rows"]["fc1.weight"]
    assert conv_rows["width"] == mlp_rows["width"] == 784
    assert mlp_rows["ratio"] > conv_rows["ratio"]


def test_the_loosened_guard_buys_the_mlp_trade():
    """§5.61: auto:0.10:1.00 takes the MLP win, a fifth of the conv net, and no narrow net."""
    import json

    data = PAPER.parent / "data"
    names = ("row_guard", "row_guard_small", "row_guard_mlp")
    means = {name: json.loads((data / f"{name}_means.json").read_text(encoding="utf-8"))
             for name in names}
    seeds = {name: [json.loads((data / f"{name}{tag}.json").read_text(encoding="utf-8"))
                    for tag in ("", "_s1", "_s2")] for name in names}
    bands = ("0.25", "0.5", "0.75", "1")
    for name, payload in means.items():
        assert payload["policies"] == ["auto"] + [f"auto:0.1:{band}" for band in bands]
        assert all(row["container_round_trip"] for row in payload["archives"])
        assert len(payload["archives"]) == 2 + 1 + len(bands) + 1

    def row(payload, label):
        return next(entry for entry in payload["archives"] if entry["label"] == label)

    def accepted(payload, band):
        return row(payload, f"rows auto, save 10%, band {band}")["accepted"]

    conv, narrow, mlp = (means[name] for name in names)
    plain = row(conv, "one codebook, K = 16")
    guard = row(conv, "rows auto, save 10%, band 1")
    assert (plain["deflate_bytes"], guard["deflate_bytes"]) == (26524, 20555)
    assert guard["delta_points"] == -0.49 and guard["accepted"] == 3
    assert guard["kinds"]["fc1.weight"] == "codebook-rows"
    assert guard["layer_payload_bytes"] < plain["layer_payload_bytes"], "payload, not just zip"
    # 24 rows at K = 4 and 40 at K = 8: the band is spent on the small books, not on 16.
    assert guard["rows_at"] == {"4": 24, "8": 40}

    mlp_plain = row(mlp, "one codebook, K = 16")
    mlp_guard = row(mlp, "rows auto, save 10%, band 1")
    assert (mlp_plain["deflate_bytes"], mlp_guard["deflate_bytes"]) == (50334, 42461)
    assert mlp_guard["delta_points"] > mlp_plain["delta_points"]
    assert mlp_guard["accepted"] == 3

    narrow_plain = row(narrow, "one codebook, K = 16")
    for band in bands:
        entry = row(narrow, f"rows auto, save 10%, band {band}")
        assert entry["row_policy"] is None, band
        assert entry["deflate_bytes"] == narrow_plain["deflate_bytes"], band
        assert entry["accepted"] == 0, band

    # The seed split is the finding: the same net needs 0.25–0.75, the MLP needs 1.00.
    assert [accepted(conv, band) for band in bands] == [1, 2, 3, 3]
    assert [accepted(mlp, band) for band in bands] == [0, 0, 2, 3]

    # A decline is the plain archive to the byte, on every seed of the model it refuses.
    for payload in seeds["row_guard_mlp"] + seeds["row_guard_small"]:
        plain_seed = payload["archives"][1]
        for entry in payload["archives"][2:]:
            if entry["row_policy"] is None:
                assert entry["deflate_bytes"] == plain_seed["deflate_bytes"]

    section = PAPER.read_text(encoding="utf-8").split("5.61 A looser guard, and who sets it")[1]
    section = section.split("<h2>")[0]
    assert "Table 64" in section and "Table 65" in section
    for text in ("22.5%", "15.6%", "5,969 B", "7,873 B", "0.09 points", "auto:0.10:1.00"):
        assert text in section, text


def test_the_row_layer_pays_by_direction_not_family():
    """§5.62: on a transformer, 384-wide rows are a wash and 96-wide rows cost 6.8%."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "transformer_rows_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"transformer_rows{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [0, 1, 2] == [payload["seed"] for payload in seeds]
    assert means["baselines"] == [2.7724, 2.811, 2.8033]
    assert means["rows"]["encoder.layers.1.linear1.weight"]["width"] == 96
    assert means["rows"]["encoder.layers.1.linear2.weight"]["width"] == 384
    assert all(row["container_round_trip"] for row in means["archives"])

    by = {row["label"]: row for row in means["archives"]}
    plain = by["one codebook, K = 16"]
    assert (plain["deflate_bytes"], plain["delta_bits"]) == (131472, 0.0475)

    wide = by["rows linear2 at 70%"]
    assert wide["deflate_bytes"] == 131043
    assert wide["delta_bits"] < plain["delta_bits"], "0.3% smaller and 0.0008 bits better"
    assert by["rows linear2 at 60%"]["deflate_bytes"] == 128640
    assert by["rows linear2 at 60%"]["delta_bits"] > plain["delta_bits"]

    assert by["rows linear1 at 100%"]["deflate_bytes"] == 156713
    assert by["rows linear1 at 60%"]["deflate_bytes"] > plain["deflate_bytes"]

    for label in ("rows auto, every tensor", "rows auto, save 10%, band 1"):
        declined = by[label]
        assert declined["row_policy"] is None
        assert declined["deflate_bytes"] == plain["deflate_bytes"]
        assert declined["accepted"] == 0

    # A decline is the plain archive to the byte on every training run.
    for payload in seeds:
        plain_seed = payload["archives"][1]
        for entry in payload["archives"][2:]:
            if entry["row_policy"] is None:
                assert entry["deflate_bytes"] == plain_seed["deflate_bytes"]

    section = PAPER.read_text(encoding="utf-8").split("5.62 The row layer on a transformer")[1]
    section = section.split("<h2>")[0]
    assert "Table 66" in section
    for text in ("19.2%", "6.8%", "2.2%", "0.0008", "36,864", "1.51"):
        assert text in section, text


def test_the_row_layer_stops_paying_at_64_weights_a_row():
    """§5.63: a 1,024×64 tensor makes every row archive 1.7–2.6× the plain one."""
    import json

    data = PAPER.parent / "data"
    means = json.loads((data / "narrow_rows_means.json").read_text(encoding="utf-8"))
    seeds = [json.loads((data / f"narrow_rows{tag}.json").read_text(encoding="utf-8"))
             for tag in ("", "_s1", "_s2")]
    assert means["seeds"] == [0, 1, 2] == [payload["seed"] for payload in seeds]
    assert means["baselines"] == [94.98, 94.78, 94.9]
    assert means["rows"]["fc1.weight"]["width"] == 64
    assert all(row["container_round_trip"] for row in means["archives"])

    by = {row["label"]: row for row in means["archives"]}
    plain = by["one codebook, K = 16"]
    assert (plain["deflate_bytes"], plain["delta_points"]) == (41980, -0.25)
    declined = by["rows auto, every tensor"]
    assert declined["accepted"] == 0 and declined["row_policy"] is None
    assert declined["deflate_bytes"] == plain["deflate_bytes"]

    # Every budget is a loss, and by a widening margin as the row budget grows.
    for share, size in ((100, 107978), (90, 99867), (80, 90787), (70, 81456), (60, 71496)):
        entry = by[f"rows fc1.weight at {share}%"]
        assert entry["deflate_bytes"] == size, share
        assert entry["deflate_bytes"] > plain["deflate_bytes"], share
        assert entry["kind"] == "codebook-rows", share
    assert by["rows fc1.weight at 60%"]["rows_at"] == {"4": 29, "8": 910, "16": 85}

    # The guard's own decision: two seeds say no, and the one that says yes takes fc2.
    assert [payload["archives"][3]["row_policy"] for payload in seeds] == [
        None, None, {"*": "auto:0.1:1"}]
    accepted = seeds[2]["archives"][3]
    assert accepted["kinds"]["fc1.weight"] == "codebook"
    assert accepted["kinds"]["fc2.weight"] == "codebook-rows"
    assert seeds[2]["archives"][1]["deflate_bytes"] - accepted["deflate_bytes"] == 735

    section = PAPER.read_text(encoding="utf-8").split("5.63 The shape §5.57 predicted")[1]
    section = section.split("<h2>")[0]
    assert "Table 67" in section
    for text in ("2.57×", "1.70×", "995", "735 B", "0.18 points", "85.3%"):
        assert text in section, text


def test_the_shared_table_layer_buys_accuracy_but_not_bytes():
    """§5.64: grouping rows into blocks costs bytes at both shapes, at every count."""
    import json

    data = PAPER.parent / "data"
    conv = json.loads((data / "block_conv_means.json").read_text(encoding="utf-8"))
    narrow = json.loads((data / "block_narrow_means.json").read_text(encoding="utf-8"))
    assert conv["seeds"] == [0, 1, 2] == narrow["seeds"]
    assert conv["blocks"] == narrow["blocks"] == [2, 4, 8, 16, 32, 64]
    assert all(row["container_round_trip"] for row in conv["archives"] + narrow["archives"])

    for payload in (conv, narrow):
        by = {row["label"]: row for row in payload["archives"]}
        plain = by["one codebook, K = 16"]
        for groups in payload["blocks"]:
            entry = by[f"blocks, {groups} of rows, K = 16"]
            assert entry["kind"] == "codebook-blocks", groups
            assert entry["deflate_bytes"] > plain["deflate_bytes"], groups
        assert "rows fc1.weight at 70%" in by

    by = {row["label"]: row for row in conv["archives"]}
    assert by["one codebook, K = 16"]["deflate_bytes"] == 26524
    assert by["blocks, 2 of rows, K = 16"]["deflate_bytes"] == 27005
    assert by["blocks, 2 of rows, K = 16"]["block_rows"] == [32, 32]
    assert by["rows fc1.weight at 70%"]["deflate_bytes"] == 23042
    assert by["rows fc1.weight at 70%"]["deflate_bytes"] < by[
        "blocks, 2 of rows, K = 16"]["deflate_bytes"]
    assert by["rows fc1.weight at 70%"]["rows_at"] == {"4": 23, "8": 21, "16": 20}

    section = PAPER.read_text(encoding="utf-8").split("5.64 The shared table")[1].split("<h2>")[0]
    assert "Table 68" in section and "Table 69" in section
    for text in ("27,005", "23,042", "42,240", "13.1%", "per weight"):
        assert text in section, text


def test_the_budgeted_block_layer_beats_both_references_at_784():
    """§5.65: per-block K turns the block layer into the smallest archive at 784."""
    import json

    data = PAPER.parent / "data"
    conv = json.loads((data / "block_budget_conv_means.json").read_text(encoding="utf-8"))
    narrow = json.loads((data / "block_budget_narrow_means.json").read_text(encoding="utf-8"))
    assert conv["budgets"] == narrow["budgets"] == [1.0, 0.9, 0.8, 0.7, 0.6]
    assert conv["blocks"] == narrow["blocks"] == [8, 16, 32]
    assert all(row["container_round_trip"] for row in conv["archives"] + narrow["archives"])

    by = {row["label"]: row for row in conv["archives"]}
    plain = by["one codebook, K = 16"]
    assert (plain["deflate_bytes"], plain["delta_points"]) == (26524, -0.28)
    smaller = by["blocks 16, budget 0.8"]
    assert (smaller["deflate_bytes"], smaller["delta_points"]) == (24141, -0.27)
    assert smaller["deflate_bytes"] < plain["deflate_bytes"]
    assert smaller["delta_points"] >= plain["delta_points"]
    rows = by["rows fc1.weight at 70%"]
    assert (rows["deflate_bytes"], rows["delta_points"]) == (23042, -0.31)
    beat_rows = by["blocks 16, budget 0.7"]
    assert beat_rows["deflate_bytes"] < rows["deflate_bytes"]
    assert beat_rows["delta_points"] >= rows["delta_points"] - 0.02
    low = by["blocks 8, budget 0.6"]
    assert low["deflate_bytes"] < by["one codebook, K = 8"]["deflate_bytes"]
    assert low["delta_points"] > by["one codebook, K = 8"]["delta_points"]
    assert all(by[label]["kind"] == "codebook-blocks" for label in by if label.startswith("blocks"))

    narrow_by = {row["label"]: row for row in narrow["archives"]}
    assert narrow_by["blocks 8, budget 0.7"]["deflate_bytes"] == 30665
    assert (narrow_by["blocks 8, budget 0.7"]["deflate_bytes"]
            < narrow_by["one codebook, K = 8"]["deflate_bytes"])

    section = PAPER.read_text(encoding="utf-8").split("5.65 The block layer with a budget")[1]
    section = section.split("<h2>")[0]
    assert "Table 70" in section and "Table 71" in section
    for text in ("24,141", "21,341", "17,196", "30,665", "3,072"):
        assert text in section, text


def test_the_budgeted_block_layer_is_a_wide_tensor_win():
    """§5.66: it replicates at 784 and loses where a book outgrows its payload."""
    import json

    data = PAPER.parent / "data"
    digit = json.loads((data / "block_digit_means.json").read_text(encoding="utf-8"))
    widths = json.loads((data / "block_widths_means.json").read_text(encoding="utf-8"))
    single = json.loads((data / "block_single_means.json").read_text(encoding="utf-8"))

    by = {row["label"]: row for row in digit["archives"]}
    assert (by["plain, K = 16"]["deflate_bytes"], by["plain, K = 16"]["delta_points"]) == (
        50334, -0.18)
    better = by["blocks 16, budget 0.9"]
    assert (better["deflate_bytes"], better["delta_points"]) == (47230, -0.11)
    assert better["deflate_bytes"] < 50334 and better["delta_points"] >= -0.18
    assert by["blocks 16, budget 0.8"]["deflate_bytes"] == 41437

    wide = {row["label"]: row for row in widths["archives"]}
    assert wide["plain, K = 16"]["deflate_bytes"] == 131472
    assert wide["blocks 16, budget 0.8"]["deflate_bytes"] == 117349
    assert (wide["blocks 16, budget 0.8"]["delta_bpc"]
            > wide["plain, K = 16"]["delta_bpc"])

    isolated = {(row["target"].split(".")[-2], row["label"]): row
                for row in single["archives"]}
    token = isolated[("token", "blocks 16, budget 0.8")]
    assert token["payload_bytes"] > isolated[("token", "plain, K = 16")]["payload_bytes"]
    assert token["delta_bpc"] > 0
    linear2 = isolated[("linear2", "blocks 16, budget 0.8")]
    assert linear2["payload_bytes"] < isolated[("linear2", "plain, K = 16")]["payload_bytes"]
    assert 0 < linear2["delta_bpc"] < 0.005

    section = PAPER.read_text(encoding="utf-8").split("5.66 Where it pays")[1].split("<h2>")[0]
    for text in ("Table 72", "Table 73", "Table 74", "6,240", "1,024", "3,166"):
        assert text in section, text


def test_the_per_tensor_block_policy_keeps_only_what_pays():
    """§5.67: auto picks the digit win, declines the narrow net, and its conv split."""
    import json

    data = PAPER.parent / "data"

    def means(name):
        return json.loads((data / name).read_text(encoding="utf-8"))

    conv = means("block_auto_conv_means.json")
    digit = means("block_auto_digit_means.json")
    narrow = means("block_auto_narrow_means.json")
    transformer = means("block_auto_transformer_means.json")

    def blocked(row):
        return [name for name, kind in (row.get("kinds") or {}).items()
                if kind == "codebook-blocks"]

    assert blocked(conv["archives"][0]) == []
    assert blocked(conv["archives"][1]) == ["fc1.weight"]
    assert all(row["container_round_trip"] for row in conv["archives"] + digit["archives"]
               + transformer["archives"])

    digit_by = {row["label"]: row for row in digit["archives"]}
    assert digit_by["block auto"]["deflate_bytes"] == 41015
    assert digit_by["block auto"]["deflate_bytes"] < digit_by["plain, K = 16"]["deflate_bytes"]

    narrow_by = {row["label"]: row for row in narrow["archives"]}
    assert (narrow_by["block auto"]["deflate_bytes"]
            == narrow_by["plain, K = 16"]["deflate_bytes"])
    assert blocked(narrow_by["block auto"]) == []

    transformer_by = {row["label"]: row for row in transformer["archives"]}
    assert transformer_by["block auto"]["deflate_bytes"] == 130334
    assert len(blocked(transformer_by["block auto"])) == 1

    parts = means("block_parts_means.json")
    by = {row["label"]: row for row in parts["archives"]}
    global_bytes = by["global blocks 16 @ 0.8"]["deflate_bytes"]
    every_bytes = by["policy every tensor @ 0.8"]["deflate_bytes"]
    assert abs(global_bytes - every_bytes) <= 16, "the per-tensor path reproduces the global one"
    assert by["policy fc1 only @ 0.8"]["deflate_bytes"] == 22427
    assert by["policy auto"]["deflate_bytes"] == 22426
    assert by["policy fc1 only @ 0.8"]["delta_points"] < by["policy every tensor @ 0.8"]["delta_points"]

    section = PAPER.read_text(encoding="utf-8").split("5.67 The per-tensor policy")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 75", "Table 76", "41,015", "22,426", "1,714"):
        assert text in section, text


def test_the_auto_band_is_swept_and_the_default_stays():
    """§5.68: widening the band buys bytes and spends accuracy, differently per model."""
    import json

    data = PAPER.parent / "data"

    def means(model):
        return json.loads((data / f"block_bands_{model}_means.json").read_text(encoding="utf-8"))

    conv = {row["label"]: row for row in means("conv")["archives"]}
    digit = {row["label"]: row for row in means("digit")["archives"]}
    narrow = {row["label"]: row for row in means("narrow")["archives"]}
    transformer = {row["label"]: row for row in means("transformer")["archives"]}

    plain = conv["plain, K = 16"]
    assert conv["auto band 0.5"]["deflate_bytes"] == plain["deflate_bytes"]
    assert conv["auto band 0.5"]["delta"] == plain["delta"]
    assert conv["auto band 1.0"]["deflate_bytes"] == 22427
    assert conv["auto band 4.0"]["deflate_bytes"] == 22402
    assert conv["auto band 4.0"]["delta"] < conv["auto band 1.0"]["delta"]

    plain_bytes = narrow["plain, K = 16"]["deflate_bytes"]
    assert narrow["auto band 1.0"]["deflate_bytes"] == plain_bytes
    assert narrow["auto band 2.0"]["deflate_bytes"] == 35065
    assert narrow["auto band 2.0"]["delta"] < narrow["plain, K = 16"]["delta"]

    assert transformer["auto band 1.0"]["deflate_bytes"] == 130330
    assert transformer["auto band 2.0"]["deflate_bytes"] == 116508
    assert digit["auto band 2.0"]["delta"] > digit["plain, K = 16"]["delta"]

    section = PAPER.read_text(encoding="utf-8").split("5.68 The band is a model choice")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 77", "22,427", "35,065", "116,508", "0.35"):
        assert text in section, text


def test_the_block_layer_saves_more_as_the_784_tensor_grows():
    """§5.69: four row counts, monotone byte saving, guard declines only the smallest."""
    import json

    data = json.loads((PAPER.parent / "data" / "block_rows784_means.json")
                      .read_text(encoding="utf-8"))
    by = {(row["hidden"], row["label"]): row for row in data["archives"]}
    assert sorted({row["hidden"] for row in data["archives"]}) == [32, 64, 96, 256]
    assert [row["parameters"] for row in data["archives"] if row["label"] == "plain, K = 16"] \
        == [25450, 50890, 76330, 203530]

    plain = {r: by[(r, "plain, K = 16")]["deflate_bytes"] for r in (32, 64, 96, 256)}
    band2 = {r: by[(r, "block auto:2")]["deflate_bytes"] for r in (32, 64, 96, 256)}
    saved = [1 - band2[r] / plain[r] for r in (32, 64, 96, 256)]
    assert all(saved[i] < saved[i + 1] for i in range(3)), saved
    assert round(saved[0] * 100, 1) == 16.1 and round(saved[-1] * 100, 1) == 19.9

    assert by[(32, "block auto")]["deflate_bytes"] == plain[32], "declines the smallest"
    for rows in (64, 96, 256):
        assert by[(rows, "block auto")]["deflate_bytes"] < plain[rows], rows
    assert by[(256, "block auto:2")]["deflate_bytes"] == 80303
    assert by[(256, "block auto:2")]["accuracy"] == by[(256, "plain, K = 16")]["accuracy"]

    section = PAPER.read_text(encoding="utf-8").split("5.69 The 784 rule")[1].split("<h2>")[0]
    for text in ("Table 78", "80,303", "19.9%", "96.67%"):
        assert text in section, text


def test_the_block_layer_needs_width_and_rows_together():
    """§5.70: the 784 row trend does not carry to 384 or 96 wide."""
    import json

    def means(width):
        return json.loads((PAPER.parent / "data" / f"block_widths_rows_{width}_means.json")
                          .read_text(encoding="utf-8"))

    wide, narrow = means(384), means(96)
    assert [row["width"] for row in wide["archives"]] == [384] * 12
    assert narrow["target"] == "fc2.weight" and wide["target"] == "fc2.weight"

    def payloads(data):
        plain, rows = {}, set()
        for row in data["archives"]:
            rows.add(row["hidden"])
            if row["label"] == "plain, K = 16":
                plain[row["hidden"]] = row["layer_payload_bytes"]
        return plain, sorted(rows)

    wide_plain, rows = payloads(wide)
    assert rows == [32, 64, 96, 256]
    wide_saved = [1 - next(r["layer_payload_bytes"] for r in wide["archives"]
                           if r["hidden"] == h and r["label"] == "block auto:2")
                  / wide_plain[h] for h in rows]
    assert not all(wide_saved[i] < wide_saved[i + 1] for i in range(3)), wide_saved
    assert round(wide_saved[0] * 100, 1) == 13.7 and round(wide_saved[-1] * 100, 1) == 18.7
    plain_256 = next(r for r in wide["archives"]
                     if r["hidden"] == 256 and r["label"] == "plain, K = 16")
    auto_256 = next(r for r in wide["archives"]
                    if r["hidden"] == 256 and r["label"] == "block auto")
    assert auto_256["layer_payload_bytes"] == plain_256["layer_payload_bytes"], "declined"
    assert auto_256["deflate_bytes"] == plain_256["deflate_bytes"]

    narrow_plain, _ = payloads(narrow)
    accepted = [r["hidden"] for r in narrow["archives"]
                if r["label"] == "block auto:2"
                and r["layer_payload_bytes"] < narrow_plain[r["hidden"]]]
    assert accepted == [256], accepted
    saved = 1 - next(r["layer_payload_bytes"] for r in narrow["archives"]
                     if r["hidden"] == 256 and r["label"] == "block auto:2") / narrow_plain[256]
    assert round(saved * 100, 1) == 11.4

    section = PAPER.read_text(encoding="utf-8").split("5.70 Width and rows together")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 79", "13.7%", "11.4%", "25,088", "12,288"):
        assert text in section, text


def test_the_block_saving_flattens_past_784_and_the_guard_declines():
    """§5.71: 1024 and 2048 wide save ~a fifth at band 2, and band 1 refuses both."""
    import json

    def means(width):
        return json.loads((PAPER.parent / "data" / f"block_wide_{width}_means.json")
                          .read_text(encoding="utf-8"))

    saved = {}
    for width in (1024, 2048):
        data = means(width)
        assert data["target"] == "fc1.weight"
        by = {row["label"]: row for row in data["archives"]}
        plain, band1, band2 = (by["plain, K = 16"], by["block auto"], by["block auto:2"])
        assert band1["deflate_bytes"] == plain["deflate_bytes"], "band 1 declines"
        assert band1["layer_payload_bytes"] == plain["layer_payload_bytes"]
        saved[width] = 1 - band2["layer_payload_bytes"] / plain["layer_payload_bytes"]
        assert band2["delta_points"] < plain["delta_points"]
    assert round(saved[1024] * 100, 1) == 19.8 and round(saved[2048] * 100, 1) == 21.4
    assert means(1024)["archives"][0]["parameters"] == 814090
    assert means(2048)["archives"][0]["parameters"] == 1628170

    section = PAPER.read_text(encoding="utf-8").split("5.71 Past 784")[1].split("<h2>")[0]
    for text in ("Table 80", "19.8%", "21.4%", "316,500", "621,061"):
        assert text in section, text


def test_neither_block_error_statistic_predicts_the_accuracy_cost():
    """§5.72: nrmse and error-over-plain both fail to rank the measured cost."""
    import json

    rows = json.loads((PAPER.parent / "data" / "block_absolute.json")
                      .read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 14
    assert min(row["weights"] for row in rows) == 3072
    assert max(row["weights"] for row in rows) == 4194304

    def ranks(values):
        order = sorted(range(len(values)), key=lambda i: values[i])
        out = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                out[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return out

    def spearman(a, b):
        ra, rb, n = ranks(a), ranks(b), len(a)
        ma, mb = sum(ra) / n, sum(rb) / n
        cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
        return cov / ((sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5)

    nrmse = [row["nrmse"] for row in rows]
    ratio = [row["block_over_plain"] for row in rows]
    delta = [row["delta_points"] for row in rows]
    assert round(spearman(nrmse, delta), 2) == 0.18
    assert round(spearman(ratio, delta), 2) == 0.25
    assert round(sum(delta) / len(delta), 2) == -0.29
    assert min(delta) == -0.44 and max(delta) == -0.16
    spans = [row["delta_span"] for row in rows]
    assert round(sum(spans) / len(spans), 2) == 0.29 and max(spans) == 0.61
    assert min(row["saved"] for row in rows) == -0.5622, "forcing inflates the smallest payload"

    section = PAPER.read_text(encoding="utf-8").split("5.72 Neither error statistic")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 81", "0.18", "0.25", "56.2%", "0.29 points"):
        assert text in section, text


def test_the_lossless_mode_is_measured_and_exact():
    """The one ratio in the paper that needs no fidelity qualifier is the exact one."""
    payload = json.loads((PAPER.parent / "data" / "lossless.json").read_text(encoding="utf-8"))
    rows = payload["models"]
    assert len(rows) == 4
    for row in rows:
        lossless = row["lossless"]
        assert lossless["exact"] is True
        assert row["lossy"]["exact"] is False
        # The planes are coded inside the layer, so the container is a wrapper: all three
        # land within a fraction of a percent of each other.
        sizes = (lossless["zip"], lossless["packed"], lossless["deflate"])
        assert max(sizes) / min(sizes) < 1.03
        assert lossless["planes_deflate"] < lossless["interleaved_deflate"]
        assert lossless["planes_xz"] <= lossless["planes_deflate"]
        assert abs(lossless["ratio"] - row["fp32_bytes"] / lossless["deflate"]) < 0.001
        assert abs(row["lossy"]["ratio"] - row["fp32_bytes"] / row["lossy"]["deflate"]) < 0.001
        assert row["lossy"]["max_abs_error"] > 0
    assert 1.1 < min(row["lossless"]["ratio"] for row in rows)
    assert max(row["lossless"]["ratio"] for row in rows) < 1.25
    assert all(row["lossless"]["ratio"] < row["lossy"]["ratio"] for row in rows)

    section = PAPER.read_text(encoding="utf-8").split("5.73 Lossless")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 82", "1.221", "1.186", "7.85", "8.08", "0.0", "6.4"):
        assert text in section, text


def test_the_lossless_floor_is_measured_and_below_the_shipped_size():
    """The ceiling the paper quotes has to be the bound the bytes actually carry."""
    payload = json.loads((PAPER.parent / "data" / "lossless_floor.json").read_text(encoding="utf-8"))
    rows = payload["models"]
    assert len(rows) == 5
    assert any("transformer" in row["name"] for row in rows)
    for row in rows:
        bound = sum(row["plane_bits"])
        assert abs(row["entropy_bits_per_weight"] - bound) < 0.002
        assert abs(row["ideal_ratio"] - 32 / bound) < 0.002
        # The shipped archive is exact, so it cannot be below the entropy bound.
        assert row["shipped_bits_per_weight"] > bound
        assert row["shipped_bits_per_weight"] < row["single_stream_bits_per_weight"]
        assert 0.0 < row["gap_percent"] < 10.0
        # The mantissa bytes are where a lossless coder has nothing to find.
        assert min(row["plane_bits"][:3]) > 7.5
        assert row["plane_bits"][3] < 3.0
    assert 26.0 < min(row["entropy_bits_per_weight"] for row in rows) < 27.0
    assert 1.19 < min(row["ideal_ratio"] for row in rows)
    assert max(row["ideal_ratio"] for row in rows) < 1.24

    section = PAPER.read_text(encoding="utf-8").split("5.74 The lossless floor")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 83", "26.11", "1.225", "1.145", "5.07%", "1.23×"):
        assert text in section, text


def test_the_per_plane_back_end_is_measured_and_smaller():
    """Splitting the streams and the rANS choice have to be paid for by the data."""
    payload = json.loads((PAPER.parent / "data" / "lossless_floor.json").read_text(encoding="utf-8"))
    rows = payload["models"]
    for row in rows:
        assert row["single_stream_bytes"] > row["shipped_bytes"]
        assert 0.0 < row["coding_gain_percent"] < 10.0
        assert row["gap_percent"] < row["single_stream_gap_percent"]
        assert abs(row["shipped_bytes"] * 8 / row["parameters"] - row["shipped_bits_per_weight"]) < 0.002
        assert row["rans_planes"] <= row["plane_count"]
        assert row["plane_count"] == row["tensors"] * 4
        # The arithmetic coder is offered only where it pays, and it pays on big layers.
        assert row["rans_planes"] < row["plane_count"]

    section = PAPER.read_text(encoding="utf-8").split("5.75 The last percent")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 84", "1,724,103", "2.28%", "3.91%", "0.40%"):
        assert text in section, text


def test_the_router_in_the_weights_is_measured_and_exact():
    """A tensor that is a program: exact under the lossless mode, rewritten by every other."""
    payload = json.loads((PAPER.parent / "data" / "toolrx_weights.json").read_text(encoding="utf-8"))
    assert payload["matrix"]["shape"] == [27, 4096]
    assert payload["source"]["queries"] == 35
    assert 0.0 < payload["matrix"]["zero_fraction"] < 1.0
    assert payload["reference"]["routes_matching_a_layer"] == 35
    rows = {row["mode"]: row for row in payload["encoders"]}
    exact = rows["lossless"]
    assert exact["exact"] is True
    assert exact["routes_preserved"] == exact["routes_total"] == 35
    assert exact["labels_preserved"] == exact["labels_total"] == 21
    assert 1.0 < exact["ratio"] < 5.0
    for row in payload["encoders"]:
        if row is exact:
            continue
        # Nothing lossy keeps the router, and everything lossy is smaller.
        assert row["exact"] is False
        assert row["routes_preserved"] < 35
        assert row["ratio"] > exact["ratio"]
    # The non-monotonicity the section reports has to be in the data.
    assert rows["ternary"]["routes_preserved"] < 35
    taus = {row["options"].get("threshold"): row["routes_preserved"]
            for row in payload["encoders"] if row["mode"] == "ternary"}
    assert taus[0.0] < taus[0.05]

    section = PAPER.read_text(encoding="utf-8").split("5.76 A tool router in the weights")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 85", "161,121", "2.75×", "31/35", "259.76×"):
        assert text in section, text


def test_the_calculator_in_the_weights_is_measured_and_exact():
    """Arithmetic as tensors: exact under lossless, and nobody else computes."""
    payload = json.loads((PAPER.parent / "data" / "calculator_weights.json").read_text(encoding="utf-8"))
    assert payload["domain"]["pairs_per_table"] == 65536
    tables = {table["name"]: table for table in payload["tables"]}
    assert tables["addition"]["shape"] == [1, 512]
    assert tables["multiplication"]["shape"] == [256, 256]
    for table in payload["tables"]:
        lossless = next(row for row in table["encoders"] if row["mode"] == "lossless")
        assert lossless["exact_weights"] is True
        assert lossless["pairs_correct"] == lossless["pairs_total"] == 65536
        assert 2.0 < lossless["ratio"] < 8.0
        # An encoder can be exact by accident (a codebook big enough to hold the table).
        accidents = [row for row in table["encoders"]
                     if row is not lossless and row["pairs_correct"] == row["pairs_total"]]
        for row in accidents:
            assert row["exact_weights"] is True
            assert row["bytes"] > lossless["bytes"]
        for row in table["encoders"]:
            if row is lossless or any(row is other for other in accidents):
                continue
            # No lossy archive computes the function, however small it is.
            assert row["pairs_correct"] < row["pairs_total"] / 10, row
            assert row["ratio"] > lossless["ratio"]
    # The accident the section reports: the times table has none.
    exact_rows = [row for row in tables["addition"]["encoders"]
                  if row["pairs_correct"] == row["pairs_total"]]
    assert len(exact_rows) == 2
    assert all(row["pairs_correct"] < row["pairs_total"]
               for row in tables["multiplication"]["encoders"] if row["mode"] != "lossless")

    section = PAPER.read_text(encoding="utf-8").split("5.77 The calculator is the weights")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 86", "2.98×", "6.81×", "65,536/65,536", "211.75×"):
        assert text in section, text


def test_the_tool_call_runs_from_the_archive():
    """Routing plus arithmetic from one decoded state dict, and nothing lossy survives it."""
    payload = json.loads((PAPER.parent / "data" / "tool_agent.json").read_text(encoding="utf-8"))
    assert payload["parts"]["router"]["shape"] == [27, 4096]
    assert payload["parts"]["addition"]["shape"] == [1, 512]
    assert payload["reference"]["sums"] == 129
    rows = {row["mode"]: row for row in payload["encoders"]}
    exact = rows["lossless"]
    assert exact["exact"] is True
    assert exact["routes_preserved"] == exact["routes_total"] == 163
    assert exact["sums_correct"] == exact["sums_total"] == 129
    assert 2.0 < exact["ratio"] < 6.0
    # Every lossy archive is smaller and loses part of the call.
    for row in payload["encoders"]:
        if row is exact:
            continue
        assert row["exact"] is False
        assert row["ratio"] > exact["ratio"]
        assert row["routes_preserved"] < 163
    assert rows["ternary"]["sums_correct"] == 0
    assert rows["ternary"]["routes_preserved"] < rows["codebook"]["routes_preserved"]

    section = PAPER.read_text(encoding="utf-8").split("5.78 One archive that routes and adds")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 87", "199,677", "3.54×", "163/163", "129/129", "51.02×"):
        assert text in section, text


def test_the_netlist_runs_from_a_ternary_archive():
    """A program in the codec's alphabet: lossy weights, exact behaviour."""
    payload = json.loads((PAPER.parent / "data" / "gate_netlist.json").read_text(encoding="utf-8"))
    assert payload["rule"]["alphabet"] == [-1, 0, 1]
    circuits = {(row["name"], row["bits"]): row for row in payload["circuits"]}
    expected = {("addition", 4), ("addition", 8), ("addition", 16),
                ("addition", 32), ("multiplication", 4)}
    assert set(circuits) == expected
    for row in payload["circuits"]:
        assert row["exact_weights"] is True
        assert row["correct"] == row["cases"]
        assert row["weights"] < row["entries"]
        assert 0.9 < row["zero_fraction"] < 1.0
    # The adder is a repeated seven-gate stage, and the widths are verified by the method
    # the table states: every pair to 8 bits, a 65,536-case sample above it.
    for bits in (4, 8, 16, 32):
        assert circuits[("addition", bits)]["gates"] == 7 * bits - 3
    assert circuits[("addition", 4)]["basis"] == "exhaustive"
    assert circuits[("addition", 8)]["cases"] == 65536
    assert circuits[("addition", 32)]["basis"] == "sampled"

    def find(circuit, mode, **options):
        for row in payload["encoders"]:
            if row["circuit"] != circuit or row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {circuit} {options}")

    adder = "addition 8-bit"
    lossless = find(adder, "lossless")
    assert lossless["weights_exact"] is True
    assert lossless["cases_correct"] == lossless["cases"] == 65536
    assert lossless["bytes"] == 822
    # The three values of the alphabet fit three centroids, and that beats lossless.
    three = find(adder, "codebook", layer_codebook_sizes={"gates": 3})
    assert three["weights_exact"] is True
    assert three["cases_correct"] == three["cases"]
    assert three["bytes"] < lossless["bytes"]
    exact_rows = [row for row in payload["encoders"]
                  if row["weights_exact"] and row["circuit"] == adder]
    assert min(row["bytes"] for row in exact_rows) < lossless["bytes"]
    # Two centroids cannot hold three values.
    two = find(adder, "codebook", layer_codebook_sizes={"gates": 2})
    assert two["weights_exact"] is False
    assert two["cases_correct"] == 321
    # The point of the section: the weights move and the circuit does not.
    ternary = find(adder, "ternary", threshold=0.0)
    assert ternary["weights_exact"] is False
    assert ternary["cases_correct"] == ternary["cases"] == 65536
    assert ternary["bytes"] == 620
    # Pruning at 50% removes nothing (the matrix is already 96% zeros); at 99% it removes
    # connections, and that is the only thing that breaks a gate.
    half = find(adder, "sparse", sparsity=0.5)
    assert half["weights_exact"] is True and half["cases_correct"] == half["cases"]
    pruned = find(adder, "sparse", sparsity=0.99)
    assert pruned["weights_exact"] is False and pruned["cases_correct"] == 6
    # The multiplier repeats it on a circuit with no adder rows reused.
    multiply = "multiplication 4-bit"
    for name, ok in (("lossless", True), ("ternary", False)):
        row = find(multiply, name, **({} if name == "lossless" else {"threshold": 0.0}))
        assert row["weights_exact"] is ok
        assert row["cases_correct"] == row["cases"] == 256
    assert find(multiply, "sparse", sparsity=0.99)["cases_correct"] == 0

    section = PAPER.read_text(encoding="utf-8").split("5.79 A program the codec")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 88", "Table 89", "3,816", "822 B", "620 B", "615 B", "470 B",
                 "321 of 65,536", "±1/24"):
        assert text in section, text


def test_the_machine_runs_from_the_archive_and_error_compounds():
    """A loop in the weights: exact under ternary, and a decay curve for what is not."""
    payload = json.loads((PAPER.parent / "data" / "gate_machine.json").read_text(encoding="utf-8"))
    machine = payload["machine"]
    assert machine["registers"] == {"P": 8, "A": 8, "B": 4}
    assert machine["state_bits"] == 20
    assert machine["clocks"] == 4
    assert machine["gates"] == 81
    reference = payload["reference"]
    assert reference["products_correct"] == reference["pairs"] == 256
    assert reference["states_per_clock"] == [256, 256, 256, 256]

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    lossless = find("lossless")
    assert lossless["weights_exact"] is True
    assert lossless["bytes"] == 1027
    assert lossless["states_correct"] == [256] * 4
    assert lossless["products_correct"] == 256
    three = find("codebook", layer_codebook_sizes={"gates": 3})
    assert three["weights_exact"] is True and three["products_correct"] == 256
    assert three["bytes"] < lossless["bytes"]
    # The loop survives the ternary codec for the same reason the gate does.
    ternary = find("ternary", threshold=0.0)
    assert ternary["weights_exact"] is False
    assert ternary["states_correct"] == [256] * 4
    assert ternary["products_correct"] == 256
    # Two centroids cannot hold three values, and in a loop the error compounds.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["states_correct"] == [8, 4, 2, 1]
    assert two["products_correct"] == 1
    assert find("sparse", sparsity=0.99)["states_correct"] == [0, 0, 0, 0]
    # A broken state cannot recover: the curve never goes back up, for any encoder.
    for row in payload["encoders"]:
        steps = row["states_correct"]
        assert len(steps) == machine["clocks"]
        assert all(a >= b for a, b in zip(steps, steps[1:])), row["mode"]
        assert row["products_correct"] <= steps[-1]
    # Space for time: fewer rows than the combinational multiplier it replaces.
    sibling = json.loads((PAPER.parent / "data" / "gate_netlist.json").read_text(encoding="utf-8"))
    multiply = next(row for row in sibling["circuits"] if row["name"] == "multiplication")
    assert machine["gates"] < multiply["gates"]
    assert machine["entries"] < multiply["entries"]

    section = PAPER.read_text(encoding="utf-8").split("5.80 A machine with a clock")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 90", "1,027", "770", "760", "8/4/2/1", "81 rows", "33,696"):
        assert text in section, text


def test_the_instruction_decode_survives_the_ternary_archive():
    """Code in the weights: a program counter, a branch, and a halt clock to break."""
    payload = json.loads((PAPER.parent / "data" / "gate_program.json").read_text(encoding="utf-8"))
    machine = payload["machine"]
    assert machine["registers"] == {"P": 4, "A": 8, "PC": 2}
    assert machine["state_bits"] == 14
    assert machine["gates"] == 69
    assert machine["control_gates"] + machine["datapath_gates"] + machine["latch_gates"] == 69
    reference = payload["reference"]
    assert reference["counts_correct"] == reference["inputs"] == 256
    assert reference["all_halted"] is True
    assert (reference["halt_clock_min"], reference["halt_clock_max"]) == (1, 17)
    assert reference["halt_clock_max"] <= machine["clocks_run"]

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    lossless = find("lossless")
    assert lossless["bytes"] == 878 and lossless["trace_exact"] is True
    assert find("codebook", layer_codebook_sizes={"gates": 3})["trace_exact"] is True
    # The headline: a stored opcode decode is a sign test like any other gate.
    ternary = find("ternary", threshold=0.0)
    assert ternary["weights_exact"] is False
    assert ternary["bytes"] == 688
    assert ternary["trace_exact"] is True
    assert (ternary["counts_correct"], ternary["halted"]) == (256, 256)
    # A lossy archive can break control flow: the answer never arrives.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["trace_exact"] is False and two["halted"] == 0
    assert two["counts_correct"] <= 1
    assert find("sparse", sparsity=0.99)["halted"] == 0
    for row in payload["encoders"]:
        assert 0 <= row["halted"] <= row["inputs"]
        if row["trace_exact"]:
            assert row["counts_correct"] == row["halted"] == row["inputs"], row["mode"]

    section = PAPER.read_text(encoding="utf-8").split("5.81 Code and datapath")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 91", "688", "878", "69 rows", "23,736", "never halts"):
        assert text in section, text


def test_the_program_is_data_and_one_tensor_runs_three_of_them():
    """One interpreter, three loaded programs, and a failure that depends on the load."""
    payload = json.loads((PAPER.parent / "data" / "gate_alu.json").read_text(encoding="utf-8"))
    machine = payload["machine"]
    assert machine["registers"] == {"P": 8, "A": 8, "PC": 2, "program": 8}
    assert machine["state_bits"] == 26
    assert machine["gates"] == 263
    assert (machine["fetch_gates"] + machine["execute_gates"] + machine["sequencing_gates"]
            + machine["latch_gates"]) == machine["gates"]
    assert machine["clocks"] == 4
    names = [row["name"] for row in payload["programs"]]
    assert names == ["3A", "-3A", "2A"]
    opcodes = [row["opcodes"] for row in payload["programs"]]
    assert opcodes == [[1, 1, 1, 0], [2, 2, 2, 0], [3, 1, 0, 0]]
    reference = payload["reference"]
    assert reference["basis"].startswith("every 8-bit")
    assert set(reference["counts"].values()) == {256}

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    lossless = find("lossless")
    assert lossless["bytes"] == 2494 and lossless["weights_exact"] is True
    # The program is data, so the codec cannot touch it: all three loads survive ternary.
    ternary = find("ternary", threshold=0.0)
    assert ternary["weights_exact"] is False and ternary["bytes"] == 1572
    assert ternary["counts"] == {"3A": 256, "-3A": 256, "2A": 256}
    # At 99.08% zeros a 99% budget prunes nothing, so the sparse row is exact, not lossy.
    sparse = find("sparse", sparsity=0.99)
    assert sparse["weights_exact"] is True and sparse["counts"] == ternary["counts"]
    assert sparse["bytes"] < lossless["bytes"]
    # One damaged tensor, three different results: the failure belongs to the program too.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["counts"] == {"3A": 1, "-3A": 1, "2A": 0}
    assert len({two["counts"][name] for name in names}) > 1

    section = PAPER.read_text(encoding="utf-8").split("5.82 The program as data")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 92", "1,572", "2,494", "263 rows", "705 connections", "3A", "−3A"):
        assert text in section, text


def test_the_lossless_mode_prices_the_grid_the_caller_chose():
    """Exact on six grids, and the bytes are a property of the grid, not of the fidelity."""
    payload = json.loads((PAPER.parent / "data" / "lossless_grids.json").read_text(
        encoding="utf-8"))
    model = payload["model"]
    assert model["parameters"] == 526080
    assert model["fp32_bytes"] == 2104320
    rows = {row["variant"]: row for row in payload["variants"]}
    assert list(rows) == ["fp32 as trained", "fp16 grid", "int8 grid", "ternary grid",
                          "90% zeros", "97% zeros"]
    # Exactness is the point: every variant decodes back to itself.
    for row in rows.values():
        assert row["exact"] is True, row["variant"]
        assert row["bytes"] < model["fp32_bytes"]
        assert 0.0 <= row["zeros_percent"] <= 100.0
    # The ternary grid beats the three-symbol alphabet, which is only a floor for i.i.d. symbols.
    ternary = rows["ternary grid"]
    assert ternary["bits_per_weight"] < 1.585
    assert ternary["bits_per_weight"] > 0.9
    assert ternary["ratio"] > 30.0
    # A grid the coder is not told about buys almost nothing.
    assert rows["int8 grid"]["ratio"] < 1.6
    assert rows["fp16 grid"]["ratio"] > rows["int8 grid"]["ratio"]
    # Sparsity at comparable cost loses to a coarse alphabet.
    assert rows["97% zeros"]["bits_per_weight"] > ternary["bits_per_weight"]
    assert rows["90% zeros"]["zeros_percent"] > 85.0
    # The fidelity column is the grid's cost and must stay ordered with the grid's coarseness.
    assert rows["fp32 as trained"]["max_error"] == 0.0
    assert rows["fp16 grid"]["max_error"] < rows["int8 grid"]["max_error"]
    assert rows["int8 grid"]["max_error"] < rows["ternary grid"]["max_error"]
    # The alphabet cost is not a bound in either direction: the coder beats it when whole byte
    # planes collapse (fp16, ternary) and misses it when the grid is invisible to deflate (int8).
    alphabet = payload["alphabet_bits"]
    assert alphabet["ternary grid"] == 1.585
    for name in ("fp16 grid", "ternary grid"):
        assert rows[name]["bits_per_weight"] < alphabet[name], name
    assert rows["int8 grid"]["bits_per_weight"] > alphabet["int8 grid"]

    section = PAPER.read_text(encoding="utf-8").split("5.83 Lossless on grids")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 93", "67,079", "1.020", "20.789", "1.585", "526,080"):
        assert text in section, text


def test_the_grid_ordering_holds_on_four_checkpoints():
    """§5.83's ordering was one model; this is the four-model answer, and the spread claim."""
    payload = json.loads((PAPER.parent / "data" / "lossless_grids_models.json").read_text(
        encoding="utf-8"))
    order = ["ternary grid", "97% zeros", "90% zeros", "fp16 grid", "int8 grid",
             "fp32 as trained"]
    assert payload["grids"] == ["fp32 as trained", "fp16 grid", "int8 grid",
                                "ternary grid", "90% zeros", "97% zeros"]
    models = {entry["model"]: entry for entry in payload["models"]}
    assert sorted(entry["parameters"] for entry in models.values()) == [52138, 76330, 526080, 814090]
    for name, entry in models.items():
        grids = entry["grids"]
        assert list(grids) == payload["grids"]
        for label, row in grids.items():
            assert row["exact"] is True, (name, label)
            assert row["bytes"] < entry["fp32_bytes"]
        # The ordering is the result: identical down every column.
        values = [grids[label]["bits_per_weight"] for label in order]
        assert values == sorted(values), (name, values)
        assert 26.0 < values[-1] < 27.1, name
        assert 1.0 < values[0] < 1.5, name
        assert grids["int8 grid"]["bits_per_weight"] > grids["fp16 grid"]["bits_per_weight"]
        assert grids["97% zeros"]["bits_per_weight"] > grids["ternary grid"]["bits_per_weight"]

    def spread(label):
        values = [entry["grids"][label]["bits_per_weight"] for entry in models.values()]
        return (max(values) - min(values)) / min(values)

    # The deeper the assumption, the more the model decides the size.
    assert spread("ternary grid") > 10 * spread("fp32 as trained")
    assert spread("ternary grid") > 0.3
    assert spread("fp32 as trained") < 0.05

    section = PAPER.read_text(encoding="utf-8").split("5.84 The same six grids")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 94", "1.014", "1.441", "26.980", "814,090", "52,138"):
        assert text in section, text


def test_the_machine_keeps_its_program_and_its_data_in_one_memory():
    """A store the next instruction reads back, and a failure with two surfaces."""
    payload = json.loads((PAPER.parent / "data" / "gate_memory.json").read_text(
        encoding="utf-8"))
    machine = payload["machine"]
    assert machine["registers"] == {"A": 5, "PC": 3, "memory": 40}
    assert machine["cells"] * machine["cell_bits"] == machine["registers"]["memory"]
    assert machine["state_bits"] == 48 and machine["gates"] == 530
    assert (machine["fetch_gates"] + machine["execute_gates"] + machine["latch_gates"]) \
        == machine["gates"]
    # The program sits in cells 0..3 and its constant in cell 5 of the same array.
    cells = payload["program"]["cells"]
    assert len(cells) == machine["cells"]
    assert [cells[index] >> 3 for index in range(4)] == [0, 2, 0, 3]
    assert [cells[index] & 0b111 for index in range(4)] == [5, 6, 6, 0]
    assert cells[5] == 3
    reference = payload["reference"]
    assert (reference["answers"], reference["stores"], reference["halted"]) == (32, 32, 32)
    assert reference["inputs"] == 32

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    lossless = find("lossless")
    assert lossless["bytes"] == 4307 and lossless["weights_exact"] is True
    ternary = find("ternary", threshold=0.0)
    assert ternary["weights_exact"] is False and ternary["bytes"] == 2739
    assert (ternary["answers"], ternary["stores"], ternary["halted"]) == (32, 32, 32)
    # 99.52% structural zeros: a 99% budget prunes nothing, so this row is exact, not lossy.
    assert machine["connections"] < 0.01 * machine["entries"]
    sparse = find("sparse", sparsity=0.99)
    assert sparse["weights_exact"] is True and sparse["halted"] == 32
    # One damaged tensor, two surfaces: the store fails and the answer follows it.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["halted"] == 0
    assert two["answers"] <= 2 and two["stores"] <= 1
    assert two["stores"] <= two["answers"]

    section = PAPER.read_text(encoding="utf-8").split("5.85 One tensor, one memory")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 95", "2,739", "4,307", "530 rows", "1,478 connections", "99.52%"):
        assert text in section, text


def test_the_clock_can_be_unrolled_into_the_tensor():
    """§5.86: five cycles, one evaluation — and a codec that can corrupt the program itself."""
    payload = json.loads((PAPER.parent / "data" / "gate_clock.json").read_text(
        encoding="utf-8"))
    machine = payload["machine"]
    assert machine["clocks"] == 5 and machine["evaluations"] == 1
    assert machine["rows_per_clock"] == 482
    assert machine["rows"] == machine["constant_rows"] + machine["clocks"] * machine["rows_per_clock"]
    # A row spans its own wire and every wire before it: the shape is rows x (8 + rows).
    assert machine["entries"] == machine["rows"] * (8 + machine["rows"])
    assert machine["connections"] == 6914
    assert machine["zero_fraction"] > 0.99
    reference = payload["reference"]
    assert reference["answers_per_clock"] == [32, 32, 32, 32, 32]
    assert (reference["stores"], reference["halted"]) == (32, 32)

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    ternary = find("ternary", threshold=0.0)
    assert ternary["bytes"] == 15131 and ternary["weights_exact"] is False
    assert ternary["answers"] == [32] * 5
    assert (ternary["stores"], ternary["halted"]) == (32, 32)
    # Time is the expensive axis: one clock alone is cheaper than the archive for five.
    assert 0 < ternary["bytes_one_clock"] < ternary["bytes"]
    assert ternary["bytes_per_clock"] > ternary["bytes_one_clock"]
    # 99% of 5,851,545 entries is far more than 6,914 connections, so nothing is pruned.
    assert find("sparse", sparsity=0.99)["weights_exact"] is True
    # The program image is weights here, so two centroids break it before the first instruction.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["answers"][0] == 0 and two["answers"][-1] < 32
    assert two["halted"] == 0
    assert two["gates_lit"] > 2 * ternary["gates_lit"]
    comparison = payload["comparison"]
    assert comparison["interpreter_rows"] == 530
    assert comparison["interpreter_bytes"] == 2739
    assert comparison["unrolled_bytes"] == ternary["bytes"]

    section = PAPER.read_text(encoding="utf-8").split("5.86 The clock goes into the weights")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 96", "15,131", "1,546.90×", "2,415 rows", "6,914", "99.88%"):
        assert text in section, text


def test_one_program_can_run_four_instructions():
    """§5.87: the operand writes the instruction a jump lands on, and two centroids erase it."""
    payload = json.loads((PAPER.parent / "data" / "gate_jump.json").read_text(
        encoding="utf-8"))
    machine = payload["machine"]
    assert machine["cell_bits"] == 6 and machine["cells"] == 8
    assert machine["state_bits"] == 5 + 8 * 6 + 3
    assert (machine["fetch_gates"], machine["execute_gates"], machine["latch_gates"]) \
        == (253, 320, 56)
    assert machine["gates"] == machine["constant_rows"] + 253 + 320 + 56
    assert machine["connections"] == 1748
    assert machine["skipped_cells"] == [3, 4, 5]
    cells = payload["program"]["cells"]
    assert [cells[index] >> 3 for index in (0, 1, 2)] == [0, 2, 3]  # ADD, ST, JMP
    assert cells[6] == 5 and len(cells) == 8
    reference = payload["reference"]
    # Eight inputs each: the operand picks which of the four reachable opcodes runs.
    assert reference["classes"] == {"ADD": 8, "XOR": 8, "ST": 8, "JMP": 8, "HLT": 0}
    assert (reference["instructions"], reference["state"], reference["program"]) == (32, 32, 32)

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    ternary = find("ternary", threshold=0.0)
    assert ternary["bytes"] == 3314 and ternary["weights_exact"] is False
    assert (ternary["instructions"], ternary["state"], ternary["program"]) == (32, 32, 32)
    # Here the plane coder loses to the ternary one, because the tensor is 99.597% zeros.
    assert find("lossless")["bytes"] > ternary["bytes"]
    assert find("sparse", sparsity=0.99)["weights_exact"] is True
    # The store is on the fetch's critical path, so two centroids run the wrong instruction.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["instructions"] == 0 and two["program"] == 0
    assert two["state"] <= 1

    section = PAPER.read_text(encoding="utf-8").split("5.87 One program, four behaviours")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 97", "3,314", "523.92×", "630 rows", "1,748", "99.597%"):
        assert text in section, text


def test_a_loop_stops_when_its_state_stops_changing():
    """§5.88: the trip count is the operand, and two centroids never reach the exit."""
    payload = json.loads((PAPER.parent / "data" / "gate_loop.json").read_text(
        encoding="utf-8"))
    machine = payload["machine"]
    assert machine["instruction_set"]["101"] == "JZ k"
    assert (machine["fetch_gates"], machine["execute_gates"], machine["latch_gates"]) \
        == (257, 344, 56)
    assert machine["gates"] == machine["constant_rows"] + 257 + 344 + 56
    assert machine["connections"] == 1820
    assert machine["halt_rule"] == "the state stops changing"
    cells = payload["program"]["cells"]
    assert [cells[index] >> 3 for index in (0, 1, 2, 4)] == [0, 5, 3, 4]  # ADD, JZ, JMP, HLT
    assert cells[6] == 31  # −1 mod 32, so the countdown adds
    reference = payload["reference"]
    assert (reference["halts"], reference["clocks"]) == (32, 32)
    assert (reference["clock_min"], reference["clock_max"]) == (3, 96)
    assert reference["total"] == 1584
    clocks = reference["clocks_per_input"]
    assert clocks[0] == 96, "v = 0 wraps to 31 and takes a full lap"
    assert all(clocks[value] == 3 * value for value in range(1, 32))

    def find(mode, **options):
        for row in payload["encoders"]:
            if row["mode"] != mode:
                continue
            if all(row["options"].get(key) == value for key, value in options.items()):
                return row
        raise AssertionError(f"no {mode} row for {options}")

    ternary = find("ternary", threshold=0.0)
    assert ternary["bytes"] == 3346 and ternary["weights_exact"] is False
    assert (ternary["halts"], ternary["clocks"], ternary["total"]) == (32, 32, 1584)
    assert find("sparse", sparsity=0.99)["weights_exact"] is True
    # The smallest archive is the one that never stops: every input spends the cap.
    two = find("codebook", layer_codebook_sizes={"gates": 2})
    assert two["bytes"] == 2008 and two["halts"] == 0 and two["clocks"] == 0
    assert two["total"] == machine["cap"] * 32

    section = PAPER.read_text(encoding="utf-8").split("5.88 The loop the data decides")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 98", "3,346", "564.00×", "658 rows", "1,820", "99.614%"):
        assert text in section, text


def test_connections_price_a_machine_only_to_a_factor():
    """§5.89: the line through nine circuits looks like a law until each is held out."""
    payload = json.loads((PAPER.parent / "data" / "price_machines.json").read_text(
        encoding="utf-8"))
    rows = {row["name"]: row for row in payload["circuits"]}
    assert len(rows) == 9
    fit = payload["fit"]
    assert abs(fit["slope"] - 2.1493) < 1e-4 and abs(fit["intercept"] + 25.0) < 0.1
    assert fit["r2"] > 0.99
    # Every circuit's own count is reproduced from its builder, so the table is not stale.
    assert rows["8-bit adder"]["connections"] == 166
    assert rows["countdown loop"]["connections"] == 1820
    assert rows["clock unrolled five times"]["ternary"] == 15131
    assert rows["countdown loop"]["ternary"] == 3346
    # The spread is the finding: a constant B/conn is falsified by the small machines.
    assert min(row["bytes_per_connection"] for row in rows.values()) > 1.8
    assert max(row["bytes_per_connection"] for row in rows.values()) > 3.5
    assert payload["large_worst_percent"] > 25
    assert payload["small_worst_percent"] > 100
    for row in rows.values():
        assert abs(row["error"] - (row["ternary"] - row["predicted"])) < 0.2
        assert row["predicted"] > 0
    # Rows are the rival explanation and they cannot order these two.
    assert rows["clock unrolled five times"]["rows"] > 3 * rows["countdown loop"]["rows"]
    assert rows["clock unrolled five times"]["ternary"] < 5 * rows["countdown loop"]["ternary"]

    section = PAPER.read_text(encoding="utf-8").split("5.89 What a machine costs")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 99", "0.9939", "2.15", "+125%", "3.76", "1.84", "2,423"):
        assert text in section, text


def test_the_price_rule_survives_circuits_it_never_saw():
    """§5.90: a ceiling on four held-out circuits, where the fitted line misses by 76%."""
    payload = json.loads((PAPER.parent / "data" / "price_check.json").read_text(
        encoding="utf-8"))
    assert payload["rule"]["fixed"] == 350 and payload["rule"]["slope"] == 2.0
    rows = {row["name"]: row for row in payload["circuits"]}
    assert len(rows) == 4
    for row in rows.values():
        # The budget column is recomputed from the connection count, not trusted as stored.
        assert row["budget"] == round(350 + 2.0 * row["connections"])
        assert row["budget_error_percent"] < 0, "a budget must never under-predict"
        assert abs(row["budget_error_percent"]) < 20
    summary = payload["summary"]
    assert summary["budget_wins"] == 3 and summary["circuits"] == 4
    assert summary["line_worst_percent"] > 70
    assert rows["6-bit multiplier"]["measured"] == 2605
    assert rows["8-bit barrel shifter"]["measured"] == 763
    # The width story reproduces in circuits that were not in the fit.
    assert rows["6-bit multiplier"]["bytes_per_connection"] < 1.9
    assert rows["16-bit incrementer"]["bytes_per_connection"] > 3.4

    section = PAPER.read_text(encoding="utf-8").split("5.90 A price that survives")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 100", "1,034", "−13.3%", "+76.1%", "12.4%", "18.0%"):
        assert text in section, text


def test_the_bias_transfers_to_a_second_held_out_set():
    """§5.91: the same over-prediction on a disjoint sample, and where the correction belongs."""
    payload = json.loads((PAPER.parent / "data" / "price_centre.json").read_text(
        encoding="utf-8"))
    rows = {row["name"]: row for row in payload["circuits"]}
    assert len(rows) == 4
    factor = payload["scale_from_first_set"]
    assert abs(factor - 0.8761) < 1e-4
    for row in rows.values():
        # All three columns are recomputed from the connection count, not trusted as stored.
        ceiling = 350 + 2.0 * row["connections"]
        assert row["ceiling"] == round(ceiling)
        assert row["centre"] == round(350 + 1.75 * row["connections"])
        assert row["scaled"] == round(factor * ceiling)
        assert row["ceiling_error_percent"] < 0, "the published rule is still a ceiling"
    summary = payload["summary"]
    # The bias reproduces: the second set is as far over as the first, not nearer zero.
    assert abs(summary["ceiling_mean_percent"] - payload["first_set_bias_percent"]) < 1.0
    assert summary["ceiling_worst_percent"] > 16
    # Correcting the whole prediction beats correcting the slope alone.
    assert abs(summary["scaled_mean_percent"]) < abs(summary["centre_mean_percent"]) < 12
    assert summary["scaled_worst_percent"] < 5
    assert summary["scaled_closer"] == 4
    assert rows["4-to-16 decoder"]["connections"] == 84
    assert rows["4-to-16 decoder"]["bytes_per_connection"] > 5.4
    assert rows["5-bit multiplier"]["bytes_per_connection"] < 2.0

    section = PAPER.read_text(encoding="utf-8").split("5.91 The bias belongs")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 101", "−12.98%", "−6.11%", "−0.67%", "0.8761", "5.476"):
        assert text in section, text


def test_the_layout_term_is_measured_with_a_width_sweep():
    """§5.92: unused columns cost something, and the entry term is what the machines pay for."""
    payload = json.loads((PAPER.parent / "data" / "price_width.json").read_text(
        encoding="utf-8"))
    sweep = payload["sweep"]
    assert [row["width"] for row in sweep] == [72, 136, 328, 1096, 2008]
    assert {row["connections"] for row in sweep} == {166}
    assert {row["rows"] for row in sweep} == {53}
    assert [row["bytes"] for row in sweep] == [620, 638, 661, 702, 718]
    assert abs(payload["sweep_slope_bytes_per_1000_columns"] - 50.62) < 0.01
    # Marginal cost per column falls as the sweep widens, so no single per-column rate fits it.
    marginal = [(sweep[index]["bytes"] - sweep[index - 1]["bytes"])
                / (sweep[index]["width"] - sweep[index - 1]["width"]) for index in range(1, 5)]
    assert marginal == sorted(marginal, reverse=True)
    # Coefficients fitted on the nine machines alone price a sweep they never saw.
    machines = payload["machines_only_fit"]
    assert (round(machines["fixed"]), round(machines["per_connection"], 2),
            round(machines["per_thousand_entries"], 3)) == (433, 1.41, 0.846)
    assert machines["worst_sweep_percent"] < 8
    assert machines["per_thousand_entries"] > 0
    model = payload["model"]
    assert (round(model["layout"]["fixed"]), round(model["layout"]["per_connection"], 2),
            round(model["layout"]["per_thousand_entries"], 3)) == (398, 1.44, 0.816)
    assert model["layout"]["worst_percent"] < 12
    assert model["layout"]["held_out_worst_percent"] < 14
    assert model["simple"]["worst_percent"] > 90
    assert len(payload["circuits"]) == 17 and payload["within_seven_percent"] == 16
    clock = [row for row in payload["circuits"] if row["name"] == "clock unrolled five times"][0]
    assert abs(clock["layout_error_percent"]) < 0.1

    section = PAPER.read_text(encoding="utf-8").split("5.92 The layout term")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 102", "2,008", "98 B", "0.816", "11.5%", "13.0%"):
        assert text in section, text


def test_the_archive_floor_is_measured_and_the_rows_term_is_rejected():
    """§5.93: the fixed term is a container plus per-row metadata, and rows do not hold out."""
    payload = json.loads((PAPER.parent / "data" / "price_floor.json").read_text(
        encoding="utf-8"))
    archives = payload["archives"]
    assert [archive["bytes"] for archive in archives] == [289, 289, 371, 373, 404, 385, 376, 492]
    assert payload["floor_bytes"] == 289
    # Ternary returns each row rescaled, so signs survive and values do not.
    assert all(archive["signs_exact"] for archive in archives)
    assert [archive["exact"] for archive in archives] == [True, True, False, False,
                                                          False, False, True, False]
    assert [archive["decoded_scale"] for archive in archives] == [
        1.0, 1.0, 0.125, 0.125, 0.015625, 0.015625, 0.0, 0.00390625]
    # One weight and four weights in a one-row tensor cost the same bytes: the floor is metadata.
    assert archives[0]["bytes"] == archives[1]["bytes"]
    # Empty rows are charged anyway.
    assert archives[6]["bytes"] > archives[0]["bytes"]

    floor = payload["floor_bytes"]
    model = payload["floor_model"]
    circuits = payload["circuits"]
    assert len(circuits) == 17
    errors = []
    for circuit in circuits:
        predicted = (floor + model["per_connection"] * circuit["connections"]
                     + model["per_thousand_entries"] * circuit["entries"] / 1000)
        errors.append(100 * (circuit["measured"] - predicted) / predicted)
        assert abs(round(predicted) - circuit["floor_predicted"]) <= 1
    assert abs(max(abs(error) for error in errors) - model["worst_percent"]) < 0.05
    assert model["worst_percent"] > model["fitted_intercept_worst_percent"]
    decoder = [circuit for circuit in circuits if circuit["name"] == "4-to-16 decoder"][0]
    assert decoder["floor_predicted"] < decoder["layout_predicted"]
    assert decoder["floor_error_percent"] > 0 > decoder["layout_error_percent"]

    rows = payload["rows_model"]
    assert (round(rows["fixed"]), round(rows["per_row"], 2), round(rows["per_connection"], 2),
            round(rows["per_thousand_entries"], 3)) == (403, 0.9, 1.11, 0.827)
    assert rows["worst_percent"] < model["fitted_intercept_worst_percent"]
    assert rows["held_out_worst_percent"] > 2 * 13.0
    assert rows["held_out_worst_circuit"] == "clock unrolled five times"

    section = PAPER.read_text(encoding="utf-8").split("5.93 The fixed term")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 103", "289 B", "18.9%", "31.4%", "10.68%", "171 B"):
        assert text in section, text


def test_the_archive_loses_to_a_plain_edge_list():
    """§5.94: the connection price is what this codec charges, not what a circuit costs."""
    payload = json.loads((PAPER.parent / "data" / "netlist_baseline.json").read_text(
        encoding="utf-8"))
    circuits = payload["circuits"]
    assert len(circuits) == 9
    assert payload["wins"] == 0
    assert not any(circuit["archive_wins"] for circuit in circuits)
    for circuit in circuits:
        assert circuit["archive"] > circuit["edge_list"]
        assert circuit["archive"] > circuit["row_bitmask"]
        assert abs(circuit["archive"] - 289 - circuit["archive_minus_floor"]) == 0
        assert round(circuit["archive"] / circuit["edge_list"], 2) >= 2.25
        assert round(1000 * circuit["archive"] / circuit["connections"]) / 1000 == \
            circuit["archive_bytes_per_connection"]
        assert round(1000 * circuit["edge_list"] / circuit["connections"]) / 1000 == \
            circuit["edge_bytes_per_connection"]
        # The floor is not the explanation: every circuit still loses without it.
        assert circuit["archive_minus_floor"] > circuit["edge_list"]
    totals = payload["totals"]
    assert totals["archive"] == sum(circuit["archive"] for circuit in circuits)
    assert totals["edge_list"] == sum(circuit["edge_list"] for circuit in circuits)
    assert totals["edge_list"] < totals["archive"] / 2
    assert (round(1000 * totals["archive"] / totals["connections"]) / 1000
            == round(totals["archive"] / totals["connections"], 3))
    assert round(totals["archive"] / totals["edge_list"], 1) == 2.6
    savings = 100 * (totals["archive"] - totals["edge_list"]) / totals["archive"]
    assert 61.5 < savings < 62.5

    section = PAPER.read_text(encoding="utf-8").split("5.94 The connection price")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 104", "8,980 B", "3,390 B", "0.931", "1.9×", "62%"):
        assert text in section, text


def test_the_sparse_stream_has_a_floor_and_the_archive_is_far_above_it():
    """§5.95: order-1 entropy of the edge-list streams bounds what any coder of that order reaches."""
    payload = json.loads((PAPER.parent / "data" / "netlist_context.json").read_text(
        encoding="utf-8"))
    circuits = payload["circuits"]
    assert len(circuits) == 9
    totals = payload["totals"]
    assert abs(totals["order_one_bytes"]
               - sum(row["order_one_bytes"] for row in circuits)) < 0.05
    assert abs(totals["order_one_bytes"] - 2022) < 1
    assert abs(totals["deflated_bytes"] / totals["order_one_bytes"] - 1.68) < 0.01
    assert abs(totals["archive"] / totals["order_one_bytes"] - 4.44) < 0.01
    for row in circuits:
        assert 1.0 < row["order_one_bits_per_byte"] < row["order_zero_bits_per_byte"]
        assert abs(row["order_one_bytes"]
                   - row["raw_bytes"] * row["order_one_bits_per_byte"] / 8) < 0.15
        assert row["deflated_bytes"] > row["order_one_bytes"]
        assert row["archive"] > row["deflated_bytes"]
        assert abs(round(row["archive"] / row["order_one_bytes"], 3)
                   - row["archive_over_order_one"]) < 0.02
    gains = [row["archive_over_order_one"] for row in circuits]
    assert abs(min(gains) - 2.695) < 0.01 and abs(max(gains) - 14.416) < 0.01
    # The bound is a bound: no measured size beats it.
    assert totals["deflated_bytes"] > totals["order_one_bytes"] > 0
    assert round(totals["order_one_bytes"] / totals["connections"], 3) == 0.555

    section = PAPER.read_text(encoding="utf-8").split("5.95 The sparse stream")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 105", "2,022 B", "4.44", "1.68", "0.555"):
        assert text in section, text


def test_the_order_one_coder_round_trips_and_still_loses_to_deflate():
    """§5.96: the coder works, is measured, and is behind deflate on every circuit."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from netlist_coded import decode_bytes, encode_bytes

    # The coder itself: skewed data shrinks, incompressible data expands, both survive.
    for stream in (b"", b"\x07", bytes(range(20)), bytes([3] * 300),
                   bytes([0, 1, 1, 2] * 50), bytes(range(256))):
        coded = encode_bytes(stream)
        assert decode_bytes(coded, len(stream)) == stream
    assert len(encode_bytes(bytes([3] * 300))) < 300
    assert len(encode_bytes(bytes(range(256)))) > 256

    payload = json.loads((PAPER.parent / "data" / "netlist_coded.json").read_text(
        encoding="utf-8"))
    circuits = payload["circuits"]
    assert len(circuits) == 9
    assert all(circuit["round_trip"] for circuit in circuits)
    assert [circuit["coded_bytes"] for circuit in circuits] == [
        237, 509, 748, 778, 1906, 201, 273, 357, 106]
    # It loses everywhere, and the loss is widest on the circuit that repeats itself most.
    assert all(circuit["coded_bytes"] > circuit["deflated_bytes"] for circuit in circuits)
    worst = max(circuits, key=lambda circuit: circuit["coded_over_deflate"])
    assert worst["name"] == "6-bit multiplier"
    assert abs(worst["coded_over_deflate"] - 1.649) < 0.01
    totals = payload["totals"]
    assert totals["coded_bytes"] == 5115 and totals["deflated_bytes"] == 3390
    assert totals["coded_bytes"] == sum(circuit["coded_bytes"] for circuit in circuits)
    assert abs(payload["coded_over_floor"] - 2.53) < 0.005
    assert abs(payload["coded_above_deflate_percent"] - 50.9) < 0.05
    assert abs(payload["archive_over_coded"] - 1.756) < 0.005
    assert round(totals["coded_bytes"] / totals["connections"], 3) == 1.405
    assert round(totals["archive"] / totals["deflated_bytes"], 2) == 2.65

    section = PAPER.read_text(encoding="utf-8").split("5.96 The bound was not reachable")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 106", "5,115", "50.9%", "2.53", "2.65×"):
        assert text in section, text


def test_the_hybrid_beats_both_coders_and_still_loses_to_deflate():
    """§5.97: matches plus context helps, and the composed coder is still behind zlib."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from netlist_hybrid import lz77, round_trip, unlz77

    for stream in (b"", b"abcd", b"abcabcabcabc", bytes([5] * 400), bytes(range(120))):
        literals, packed, matches, tokens = lz77(stream)
        assert unlz77(literals, packed, matches, tokens) == stream
        assert round_trip(stream)["tokens"] == tokens

    payload = json.loads((PAPER.parent / "data" / "netlist_hybrid.json").read_text(
        encoding="utf-8"))
    circuits = payload["circuits"]
    assert len(circuits) == 9
    assert all(circuit["round_trip"] for circuit in circuits)
    assert [circuit["hybrid_bytes"] for circuit in circuits] == [
        226, 438, 628, 649, 1425, 180, 232, 274, 108]
    totals = payload["totals"]
    assert totals["hybrid_bytes"] == 4160
    assert totals["hybrid_bytes"] == sum(circuit["hybrid_bytes"] for circuit in circuits)
    # It beats the pure coder on eight of nine and deflate on none: on the 126-byte decoder the
    # token map costs more than the matches save (108 against 106).
    ahead = [circuit["name"] for circuit in circuits
             if circuit["hybrid_bytes"] < circuit["coded_bytes"]]
    assert len(ahead) == 8 and "4-to-16 decoder" not in ahead
    decoder = [circuit for circuit in circuits if circuit["name"] == "4-to-16 decoder"][0]
    assert decoder["hybrid_bytes"] > decoder["coded_bytes"]
    assert not any(circuit["hybrid_bytes"] < circuit["deflated_bytes"] for circuit in circuits)
    assert payload["beats_deflate"] == 0
    assert abs(payload["below_coded_percent"] - 18.7) < 0.05
    assert abs(payload["below_deflate_percent"] + 22.7) < 0.05
    assert round(totals["hybrid_bytes"] / totals["connections"], 3) == 1.143
    assert abs(payload["archive_over_hybrid"] - 2.16) < 0.01
    # The repetition peaks where the pure coder was worst.
    peak = max(circuits, key=lambda circuit: circuit["match_fraction"])
    assert peak["name"] == "6-bit multiplier"
    assert abs(peak["match_fraction"] - 0.351) < 0.002
    lowest = min(circuits, key=lambda circuit: circuit["match_fraction"])
    assert lowest["name"] == "4-to-16 decoder"

    section = PAPER.read_text(encoding="utf-8").split("5.97 Composing the two mechanisms")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 107", "4,160 B", "18.7%", "22.7%", "35.1%"):
        assert text in section, text


def test_the_machines_are_restated_against_the_sparse_format():
    """§5.98: the same nine machines, three sizes, and the ratio a reader should quote."""
    payload = json.loads((PAPER.parent / "data" / "netlist_machines.json").read_text(
        encoding="utf-8"))
    machines = payload["machines"]
    assert len(machines) == 9
    assert [machine["archive"] for machine in machines] == [
        620, 1264, 770, 688, 1572, 2739, 15131, 3314, 3346]
    assert [machine["edge_list"] for machine in machines] == [
        189, 520, 276, 240, 778, 1467, 5762, 1735, 1820]
    for machine in machines:
        # fp32 is four bytes per entry and the two sparse columns are smaller than it.
        assert machine["fp32_bytes"] == machine["entries"] * 4
        assert machine["edge_list"] < machine["archive"] < machine["fp32_bytes"]
        assert machine["archive_over_edge"] > 1.8
        assert abs(round(machine["fp32_bytes"] / machine["edge_list"], 2)
                   - machine["fp32_over_edge"]) < 0.02
        assert abs(round(machine["edge_list"] / machine["connections"], 3)
                   - machine["edge_bytes_per_connection"]) < 0.002
    totals = payload["totals"]
    assert totals["archive"] == sum(machine["archive"] for machine in machines)
    assert totals["edge_list"] == sum(machine["edge_list"] for machine in machines)
    assert totals["fp32_bytes"] == sum(machine["fp32_bytes"] for machine in machines)
    assert abs(payload["archive_over_sparse"] - 2.3) < 0.01
    assert abs(payload["fp32_over_archive"] - 978.0) < 0.1
    assert abs(payload["fp32_over_sparse"] - 2251.9) < 0.1
    # The sparse rate on these machines agrees with §5.94's circuits to half a percent.
    rate = totals["edge_list"] / totals["connections"]
    assert abs(rate - 0.926) < 0.002
    assert abs(rate - 0.931) < 0.006
    # Ordering by size: the smallest machine is furthest above the bar.
    assert machines[0]["archive_over_edge"] == max(
        machine["archive_over_edge"] for machine in machines)
    assert machines[8]["archive_over_edge"] == min(
        machine["archive_over_edge"] for machine in machines)

    section = PAPER.read_text(encoding="utf-8").split("5.98 The machines against the bar")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 108", "2,252", "978", "0.926", "4,062.16", "1,000.74"):
        assert text in section, text


def test_the_edge_writer_is_shipped_and_halves_the_machines():
    """§5.99: the module round-trips exactly and the nine machines fall by 53.3%."""
    payload = json.loads((PAPER.parent / "data" / "netlist_writer.json").read_text(
        encoding="utf-8"))
    machines = payload["machines"]
    assert len(machines) == 9
    assert all(machine["exact"] for machine in machines)
    assert [machine["module"] for machine in machines] == [
        293, 628, 381, 344, 885, 1576, 5873, 1846, 1929]
    assert [machine["archive"] for machine in machines] == [
        620, 1264, 770, 688, 1572, 2739, 15131, 3314, 3346]
    for machine in machines:
        assert machine["module"] < machine["archive"]
        assert abs(round(machine["archive"] / machine["module"], 2)
                   - machine["archive_over_module"]) < 0.01
        assert 1.7 < machine["archive_over_module"] < 2.6
    totals = payload["totals"]
    assert totals["module"] == 13755 and totals["archive"] == 29444
    assert totals["module"] == sum(machine["module"] for machine in machines)
    assert abs(payload["saved_percent"] - 53.3) < 0.05
    assert abs(payload["archive_over_module"] - 2.14) < 0.01
    assert abs(payload["fp32_over_module"] - 2093.5) < 0.1
    # The header is what separates this from Table 108's bare streams.
    assert payload["header_bytes"] == totals["module"] - payload["bare_streams"]
    assert payload["bare_streams"] == 12787
    # The widest ratio is the biggest machine, the narrowest the loop.
    widest = max(machines, key=lambda machine: machine["archive_over_module"])
    narrowest = min(machines, key=lambda machine: machine["archive_over_module"])
    assert widest["name"] == "clock unrolled five times"
    assert narrowest["name"] == "countdown loop"

    section = PAPER.read_text(encoding="utf-8").split("5.99 The fix, implemented")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 109", "13,755", "29,444", "53.3%", "2,093.5", "968 B"):
        assert text in section, text


def test_the_edge_price_does_not_transfer_to_another_family():
    """§5.100: a high R² on machines is 23% out on circuits, and the header explains part of it."""
    payload = json.loads((PAPER.parent / "data" / "price_edges.json").read_text(
        encoding="utf-8"))
    machines = payload["machines"]
    circuits = payload["circuits"]
    assert len(machines) == 9 and len(circuits) == 9
    assert abs(payload["intercept"] - 265.0) < 1.0
    assert abs(payload["slope"] - 0.824) < 0.005
    assert payload["r2"] > 0.995
    # The line is recomputed from its own coefficients for every circuit.
    errors = []
    for circuit in circuits:
        predicted = payload["intercept"] + payload["slope"] * circuit["connections"]
        # The published coefficients are rounded, so the recomputed line is within a byte.
        assert abs(round(predicted, 1) - circuit["predicted"]) < 0.6
        error = 100 * (circuit["bytes"] - predicted) / predicted
        errors.append(error)
        assert abs(round(error, 2) - circuit["error_percent"]) < 0.06
        assert circuit["error_percent"] < 0        # every circuit falls below the line
    assert abs(sum(errors) / len(errors) - payload["held_out_mean_percent"]) < 0.02
    assert abs(payload["held_out_worst_percent"] - 45.78) < 0.01
    # Leave-one-out and in-sample are both worse than the codec's held-out 13.0%.
    assert payload["leave_one_out_worst_percent"] > 30
    assert payload["in_sample_worst_percent"] > 27
    assert abs(payload["held_out_mean_percent"]) > 13.0
    # The header is measured, and anchoring the slope on it narrows the fit.
    anchored = payload["anchored"]
    assert payload["header_bytes"] == 109
    assert anchored["fixed"] == payload["header_bytes"]
    assert abs(anchored["per_connection"] - 0.9247) < 0.001
    assert anchored["worst_percent"] < abs(payload["held_out_worst_percent"])
    assert anchored["circuits"] == 18
    # The extremes are the wide clock and the narrow decoder.
    widest = max(circuits, key=lambda circuit: circuit["entries"] / circuit["rows"])
    narrowest = min(circuits, key=lambda circuit: circuit["entries"] / circuit["rows"])
    assert widest["bytes"] / widest["connections"] == min(
        circuit["bytes"] / circuit["connections"] for circuit in circuits)
    assert narrowest["bytes"] / narrowest["connections"] == max(
        circuit["bytes"] / circuit["connections"] for circuit in circuits)

    section = PAPER.read_text(encoding="utf-8").split("5.100 The cheaper format")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 110", "265 + 0.824", "−23.29%", "−45.78%", "109 + 0.925", "13.0%"):
        assert text in section, text


def test_the_width_sweep_and_the_byte_split():
    """§5.101: 128× the width costs 3 B, and the price is deflate's ratio against stream length."""
    payload = json.loads((PAPER.parent / "data" / "price_deflate.json").read_text(
        encoding="utf-8"))

    # The sweep holds connections fixed, so any change is width and nothing else.
    for name, steps in payload["sweep"].items():
        assert steps[0]["width"] * 128 == steps[-1]["width"], name
        assert {step["connections"] for step in steps} == {steps[0]["connections"]}, name
        assert steps[-1]["bytes"] - steps[0]["bytes"] <= 4, name
    assert payload["sweep"]["8-bit adder"][0]["bytes"] == 293
    assert payload["sweep"]["8-bit adder"][-1]["bytes"] == 296

    # The header is constant, and the stream plus the header is the archive.
    points = payload["machines"] + payload["circuits"]
    assert len(points) == 18
    for point in points:
        assert point["header"] + point["stream"] == point["bytes"]
        assert abs(round(point["stream"] / point["raw"], 3) - point["ratio"]) < 0.001
    assert 100 <= payload["header_range"][0] <= payload["header_range"][1] <= 110
    assert payload["floor_bytes"] == 109

    # The ratio falls with stream length: the biggest stream compresses best.
    by_raw = sorted(points, key=lambda point: point["raw"])
    assert by_raw[-1]["ratio"] == min(point["ratio"] for point in points)
    assert by_raw[0]["ratio"] > 0.60
    assert by_raw[-1]["raw"] == 14936 and by_raw[-1]["ratio"] < 0.40

    # The published form is recomputed for every circuit from its own raw length.
    form = payload["ratio_form"]
    errors = []
    for point in points:
        predicted = payload["floor_bytes"] + point["raw"] * (
            form["intercept"] + form["slope"] * math.log10(point["raw"]))
        error = 100 * (point["bytes"] - predicted) / predicted
        errors.append(error)
        assert abs(round(error, 2) - point["form_percent"]) < 0.6
    assert max(abs(error) for error in errors) < 19
    assert abs(sum(errors) / len(errors) - payload["ratio_form_errors"]["mean_percent"]) < 0.1
    held = [point["form_percent"] for point in payload["circuits"]]
    # Better than §5.100's line, whose held-out mean was −23.29%.
    assert abs(sum(held) / len(held)) < 10.0
    assert max(abs(error) for error in held) < 19
    # The one-variable line over both families is much worse than the ratio form.
    assert payload["line_over_both"]["worst_percent"] > 30

    section = PAPER.read_text(encoding="utf-8").split("5.101 The width story")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 111", "Table 112", "3 B", "128 times", "101 to 108",
                 "1.147 − 0.196", "18.15%", "withdrawn"):
        assert text in section, text
    # §5.102 removes the two archives this fit had already seen; the number above is what §5.101
    # published, not a held-out result, and is kept here because that section reports it.


def test_the_corrected_price_and_the_entropy_term():
    """§5.102: the fit loses the two shared archives, and entropy makes the price worse."""
    payload = json.loads((PAPER.parent / "data" / "price_entropy.json").read_text(
        encoding="utf-8"))

    # Sixteen distinct archives, two of them built by both families.
    archives = payload["archives"]
    assert len(archives) == 18
    assert len({point["name"] for point in archives}) == 16
    assert payload["shared_archives"] == ["4-bit multiplier", "8-bit adder"]
    assert payload["floor_bytes"] == 109

    # The unfitted price is the floor plus the order-1 rate applied to the raw length.
    for point in archives:
        assert point["entropy_price"] == round(
            payload["floor_bytes"] + point["raw"] * point["entropy1"] / 8), point["name"]
        assert point["family"] in ("machine", "circuit")

    # Refit §5.101's form on seven machines and recompute the held-out errors from the archives.
    fit = [point for point in archives if point["family"] == "machine"
           and point["name"] not in payload["shared_archives"]]
    held = [point for point in archives if point["family"] == "circuit"
            and point["name"] not in payload["shared_archives"]]
    assert len(fit) == 7 and len(held) == 7
    xs = [math.log10(point["raw"]) for point in fit]
    ys = [point["deflated"] / point["raw"] for point in fit]
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    slope = (sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
             / sum((x - mean_x) ** 2 for x in xs))
    intercept = mean_y - slope * mean_x
    assert abs(intercept - payload["forms"]["A"]["fit"]["a"]) < 0.001
    assert abs(slope - payload["forms"]["A"]["fit"]["b"]) < 0.001
    errors = [100 * (payload["floor_bytes"]
                     + point["raw"] * (intercept + slope * math.log10(point["raw"]))
                     - point["bytes"]) / point["bytes"] for point in held]
    assert max(abs(error) for error in errors) < 26
    assert min(errors) > 0
    assert abs(sum(errors) / len(errors) - payload["forms"]["A"]["held_out"]) < 0.05

    # Every content term is worse than the length line, and the unfitted one is a floor.
    forms = payload["forms"]
    assert forms["A"]["held_out_worst"] < forms["C"]["held_out_worst"]
    assert forms["C"]["held_out_worst"] < forms["E"]["held_out_worst"]
    assert forms["B"]["held_out"] < -30
    assert forms["C"]["fit"]["b"] < 0 and forms["E"]["fit"]["b"] < 0
    assert payload["matcher_correlation"]["r"] < -0.7
    assert payload["matcher_correlation"]["points"] == 9

    # H₁ rises with the length of the machine streams, which is why the entropy term re-carries it.
    machine_entropy = sorted(point["entropy1"] for point in archives
                             if point["family"] == "machine")
    assert machine_entropy[0] < 1.7 and machine_entropy[-1] > 2.8

    section = PAPER.read_text(encoding="utf-8").split("5.102 The correction")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 113", "Table 114", "25.38%", "−33.74%", "42.18%", "−0.80",
                 "1.209", "corrected"):
        assert text in section, text


def test_the_row_order_and_the_row_rule():
    """§5.103: sorting rows raises adjacency and costs 18.28%, and the old rule could not read it."""
    payload = json.loads((PAPER.parent / "data" / "order_rows.json").read_text(
        encoding="utf-8"))
    archives = payload["archives"]
    orders = payload["orders"]
    assert len(archives) == 16
    assert orders == ["index", "reverse", "pattern", "length"]

    # The archive is the measured header plus the index-order stream, and nothing else.
    for point in archives:
        assert point["header"] + point["index"] == point["bytes"], point["name"]
        assert point["rows"] <= point["shape"][0]

    totals = {order: sum(point[order] for point in archives) for order in orders}
    assert totals == payload["totals"]
    assert totals["index"] == 15499 and totals["pattern"] == 18332
    assert abs(payload["change_percent"]["pattern"] - 18.28) < 0.01
    assert abs(payload["change_percent"]["reverse"] + 0.78) < 0.01

    # Sorting delivers the adjacency it promises and still loses, because the permutation is named.
    adjacent = {order: sum(point["adjacent_identical"][order] for point in archives)
                for order in orders}
    assert adjacent["index"] == 45 and adjacent["pattern"] == 928
    assert adjacent["reverse"] == adjacent["index"]
    raw = {order: sum(point["raw_" + order] for point in archives) for order in orders}
    assert raw["pattern"] - raw["index"] == 1597
    assert raw["reverse"] - raw["index"] == 12
    assert payload["smaller_than_index"] == {"pattern": 2, "length": 0, "reverse": 10}

    # The row-delta rule as it shipped reads only the orders whose deltas are 0 or ±1.
    assert payload["legacy_decoder"]["index"] == {"exact": 16}
    assert payload["legacy_decoder"]["reverse"] == {"exact": 16}
    assert payload["legacy_decoder"]["pattern"] == {"IndexError": 16}
    assert payload["legacy_decoder"]["length"] == {"IndexError": 16}
    demo = payload["gap_demonstration"]
    assert demo["deltas"] == [9, -5, -4]
    assert demo["before"] == {"exact": False, "marked": 3, "rows_used": [7, 8, 9]}
    assert demo["after"] == {"exact": True, "marked": 3, "rows_used": [0, 4, 9]}

    section = PAPER.read_text(encoding="utf-8").split("5.103 Row order")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 115", "Table 116", "18.28%", "2,833", "928", "475", "IndexError"):
        assert text in section, text


def test_the_header_measured_field_by_field():
    """§5.104: the header is a fifth of the small archive, and a compact one would save 8.91%."""
    payload = json.loads((PAPER.parent / "data" / "header_cost.json").read_text(
        encoding="utf-8"))
    archives = payload["archives"]
    assert len(archives) == 16
    assert payload["magic_bytes"] == 7

    # Every variant lays a different header over the same stream, and the shipped one is the file.
    for point in archives:
        assert point["stream"] + point["header"] == point["bytes"], point["name"]
        assert point["shipped"] == point["bytes"], point["name"]
        # A compact header is the magic plus one varint of length, so eight or nine bytes here.
        assert point["compact"] - point["stream"] == 8 + (point["stream"] >= 128), point["name"]
        assert point["bare"] - point["stream"] == 7, point["name"]
        assert point["no_name"] < point["shipped"]
        assert point["compact"] < point["shape_and_count"] < point["no_name"]

    totals = {key: sum(point[key] for point in archives)
              for key in ("shipped", "no_name", "shape_and_count", "compact", "bare")}
    assert totals == payload["totals"]
    assert totals["shipped"] == 17172 and totals["compact"] == 15642
    assert totals["shipped"] - totals["compact"] == 1530
    assert payload["change_percent"]["compact"] == -8.91

    # Each field's cost is the shipped header minus the same header without it, and they add up.
    costs = payload["field_costs"]
    assert costs["tensor_name"] == [15, 15, 240]
    assert costs["format_and_version"] == [55, 55, 880]
    assert costs["shape_count_and_punctuation"][:2] == [23, 29]
    assert sum(costs[key][2] for key in costs) + 7 * len(archives) == 1673

    # The smallest archive is the one that pays the most for the container.
    smallest = min(archives, key=lambda point: point["bytes"])
    assert smallest["name"] == "4-to-16 decoder" and smallest["bytes"] == 181
    assert smallest["header"] == 101

    section = PAPER.read_text(encoding="utf-8").split("5.104 The header")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 117", "Table 118", "8.91%", "1,673", "12,890", "55 B", "56%"):
        assert text in section, text


def test_the_ideal_sparse_code_and_where_the_ratio_stops():
    """§5.106: the payload meets the ideal, and each of the thirty files has its own ceiling."""
    payload = json.loads((PAPER.parent / "data" / "sparse_ideal.json").read_text(
        encoding="utf-8"))
    rows = payload["rows"]
    assert len(rows) == 14

    # Sparsity is what the artifact records; the ideal rate has to follow from it, both packed
    # files have to be their payload plus the bytes no threshold touches, and every file has to
    # survive its own container.
    for row in rows:
        p0 = row["sparsity"]
        entropy = 0.0 if p0 <= 0.0 or p0 >= 1.0 else (
            -p0 * math.log2(p0) - (1 - p0) * math.log2(1 - p0))
        assert abs(row["ideal_bits_per_weight"] - (entropy + 1 - p0)) < 1e-3
        for file in row["archive"].values():
            assert file["round_trip"] is True
        for side in ("fp32", "fp16"):
            zipped = row["archive"][f"zip_{side}_rans"]
            expected = row["payload_bytes"] + zipped["checkpoint_bytes"] + zipped["non_payload_bytes"]
            assert abs(zipped["bytes"] - expected) <= 1
        packed = row["archive"]["packed_fp32_rans"]
        assert packed["scales_bytes"] == 5120 and packed["verbatim_bytes"] == 7168
        assert abs(packed["bytes"] - (row["payload_bytes"] + packed["non_payload_bytes"])) <= 1
        # Half precision halves both side channels and changes nothing in the payload.
        half = row["archive"]["packed_fp16_rans"]
        assert half["scales_bytes"] == 2560 and half["verbatim_bytes"] == 3584
        assert abs(half["bytes"] - (row["payload_bytes"] + half["non_payload_bytes"])) <= 1
        for side in ("fp32", "fp16"):
            assert row["archive"][f"deflate_{side}_rans"]["bytes"] \
                < row["archive"][f"packed_{side}_rans"]["bytes"]

    # The measured payload meets the ideal at every stop, and sits under it at the sparse end.
    assert max(abs(row["payload_shortfall_percent"]) for row in rows) < 2.0
    assert rows[-1]["payload_bits_per_weight"] < rows[-1]["ideal_bits_per_weight"]

    # The bytes sparsity cannot touch, and the ceiling the ideal code's file sets.
    spread = [row["archive"]["packed_fp32_rans"]["non_payload_bytes"] for row in rows]
    assert min(spread) == 12872 and max(spread) - min(spread) == 30

    # The ratio is not monotone: 26.83× with nothing dropped, 18.02× at a third, 26.23× at three
    # quarters, and the sparse rows only start paying past that.
    ratios = [row["archive"]["packed_fp32_rans"]["ratio"] for row in rows]
    assert ratios[:5] == [26.83, 20.28, 18.51, 18.02, 19.49]
    assert ratios[5] == 26.23 and rows[5]["sparsity"] == 0.76262


def test_the_thirty_files_and_their_ceilings():
    """§5.106: three containers x two side precisions x five codings, each with its own floor."""
    payload = json.loads((PAPER.parent / "data" / "sparse_ideal.json").read_text(
        encoding="utf-8"))
    rows = payload["rows"]

    # Three containers x two side precisions x five codings, all measured.
    assert len(payload["variants"]) == 30
    assert payload["codings"] == [
        "rans", "huffman", "huffman_flat", "huffman_seek", "huffman_flat_seek"]
    assert payload["checkpoint_every"] == 4096
    assert payload["code_values"].startswith("a sparse-mode option")
    floors = {entry["key"]: (entry["floor_bytes"], entry["ratio_ceiling"])
              for entry in payload["variants"]}
    assert floors["packed_fp32_rans"] == (12872, 163.5)
    assert floors["deflate_fp32_rans"] == (9865, 213.3)
    assert floors["zip_fp32_rans"] == (17589, 119.6)
    assert floors["packed_fp16_rans"] == (6755, 311.5)
    assert floors["deflate_fp16_rans"] == (4933, 426.6)
    assert floors["zip_fp16_rans"] == (11553, 182.1)

    # The coding changes the table, not the file's structure: the packed fp32 ceiling moves
    # 163.3-163.9x, and Huffman's smaller code-length table gives the highest of the five.
    packed_fp32 = {entry["coding"]: entry for entry in payload["variants"]
                   if entry["container"] == "packed" and entry["side_dtype"] == "fp32"}
    assert [packed_fp32[coding]["ratio_ceiling"] for coding in
            ("rans", "huffman", "huffman_flat", "huffman_seek", "huffman_flat_seek")] == \
        [163.5, 163.9, 163.8, 163.4, 163.3]
    assert packed_fp32["huffman"]["floor_bytes"] == 12838

    # Checkpoints are one tensor per layer, which torch.save frames and the packed file almost
    # does not: 758 B of zip floor at fp32 against 44 B packed.
    zip_fp32 = {entry["coding"]: entry["floor_bytes"] for entry in payload["variants"]
                if entry["container"] == "zip" and entry["side_dtype"] == "fp32"}
    assert zip_fp32["huffman_seek"] - zip_fp32["huffman"] == 758
    assert packed_fp32["huffman_seek"]["floor_bytes"] - packed_fp32["huffman"]["floor_bytes"] == 44
    assert min(floors.values(), key=lambda pair: pair[1]) == (18352, 114.7)
    assert max(floors.values(), key=lambda pair: pair[1]) == (4897, 429.7)
    assert sum(1 for _floor, ceiling in floors.values() if ceiling > 163.5) == 22
    for entry in payload["variants"]:
        if entry["container"] != "deflate":
            assert entry["floor_kind"] == "non_payload"
            assert entry["floor_bytes"] == min(
                row["archive"][entry["key"]]["non_payload_bytes"] for row in rows)
        else:
            # One zlib stream cannot be subtracted, so the floor is the payload-free file.
            assert entry["floor_kind"] == "payload_free_file"
            assert entry["floor_bytes"] == min(
                row["archive"][entry["key"]]["payload_free_bytes"] for row in rows)
        assert abs(entry["floor_bytes"] * entry["ratio_ceiling"] - payload["fp32_bytes"]) \
            < 0.005 * payload["fp32_bytes"]

    # Every file's best stop is the sparsest one, and the smallest file is the deflated half one.
    bests = {entry["key"]: (entry["best"]["archive_bytes"], entry["best"]["ratio"],
                            entry["best"]["sparsity"]) for entry in payload["variants"]}
    assert bests["packed_fp32_rans"] == (14231, 147.87, 0.99821)
    assert bests["deflate_fp32_rans"] == (11338, 185.6, 0.99821)
    assert bests["zip_fp32_rans"] == (18937, 111.12, 0.99821)
    assert bests["packed_fp16_rans"] == (8115, 259.31, 0.99821)
    assert bests["deflate_fp16_rans"] == (6401, 328.75, 0.99821)
    assert bests["zip_fp16_rans"] == (12921, 162.86, 0.99821)
    # Huffman's payload is one bit per weight, so its file is nearly flat: undeflated its best
    # ratio is at tau = 0 where no mask has been applied, and only zlib gets it to the sparse end.
    for entry in payload["variants"]:
        if entry["coding"] == "rans" or entry["container"] == "deflate":
            assert entry["best"]["sparsity"] == 0.99821
        else:
            assert entry["best"]["sparsity"] == 0.0
    assert bests["packed_fp32_huffman"][1] == 26.85
    assert bests["deflate_fp32_huffman"][1] == 172.66

    # The windows move with the container as well as with the sparsity.
    windows = {(entry["key"], stop["level"]): stop.get("sparsity")
               for entry in payload["variants"] for stop in entry["crossings"]}
    assert windows[("packed_fp32_rans", 50)] == 0.93634
    assert windows[("packed_fp32_rans", 100)] == 0.98827
    assert windows[("deflate_fp32_rans", 50)] == 0.92563
    assert windows[("deflate_fp32_rans", 100)] == 0.98208
    assert windows[("packed_fp16_rans", 100)] == 0.97443
    assert windows[("deflate_fp16_rans", 100)] == 0.97443
    assert windows[("zip_fp32_rans", 50)] == 0.95641
    assert windows[("zip_fp32_rans", 100)] == 0.99821
    assert windows[("zip_fp16_rans", 100)] == 0.98827
    # A packed or zip Huffman file never reaches 50x; the deflated ones do.
    for entry in payload["variants"]:
        levels = {stop["level"]: stop["threshold"] for stop in entry["crossings"]}
        if entry["coding"] != "rans" and entry["container"] != "deflate":
            assert levels[50] is None and levels[100] is None
    assert windows[("deflate_fp32_huffman", 50)] == 0.95641
    assert windows[("deflate_fp32_huffman_flat_seek", 100)] == 0.99821

    # torch.save framing costs the same again on top of the packed file, at every stop.
    for row in rows:
        framing = row["archive"]["zip_fp32_rans"]["non_payload_bytes"] - 12872
        assert 4700 <= framing <= 4900, framing
        assert row["archive"]["zip_fp32_rans"]["bytes"] \
            > row["archive"]["packed_fp32_rans"]["bytes"]

    # A container is lossless and fp16 is not, but it moves the measured cosine by under 1e-5.
    for row in rows:
        files = row["archive"]
        reference = files["packed_fp32_rans"]["cosine"]
        for coding in payload["codings"]:
            for container in ("deflate", "zip"):
                assert files[f"{container}_fp32_{coding}"]["cosine"] == reference
        assert abs(files["packed_fp16_rans"]["cosine"] - reference) <= 1.1e-5

    section = PAPER.read_text(encoding="utf-8").split("5.106 The ideal sparse code")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 121", "Table 122", "1.3867", "12,872", "163.5×", "213.3×",
                 "311.5×", "426.6×", "119.6×", "182.1×", "17,589", "11,553", "4,717",
                 "147.87", "185.60", "111.12", "328.75", "9,865", "4,933",
                 "92.56%", "93.63%", "98.21%", "98.83%", "44.4×", "18,367",
                 "thirty files", "114.7×", "429.7×", "163.9×", "12,838", "64,289",
                 "0.615041", "22 of the"):
        assert text in section, text


def test_the_floor_itemised_and_the_container_choice():
    """§5.105: the 289 B floor is 263 B of file plus 26 B of container, and both containers load."""
    payload = json.loads((PAPER.parent / "data" / "floor_fields.json").read_text(
        encoding="utf-8"))

    # Every byte of the floor archive is one of the six parts.
    floor = payload["floor"]
    assert floor["deflated"] == 289 and floor["packed"] == 263
    assert sum(floor["layout"].values()) == 289
    assert floor["layout"]["compressed header"] == 229
    assert floor["layout"]["tensor bytes"] == 16
    assert floor["layout"]["deflate magic"] == 15
    assert floor["layout"]["zlib's own growth"] == 11
    assert floor["header_bytes"] == 229

    # The fields add up to the 123 B the section calls removable.
    costs = {entry["field"]: entry["deflated_saved"] for entry in payload["field_costs"]}
    assert costs["config, all eight keys"] == 81
    assert costs["seven config keys a ternary archive never consults"] == 68
    assert costs["format string and version"] == 14
    assert costs["shape and dtype together"] == 17
    assert costs["tensor order"] == 9
    assert costs["the top-level mode"] == 2
    removable = (costs["config, all eight keys"] + costs["shape and dtype together"]
                 + costs["format string and version"] + costs["tensor order"]
                 + costs["the top-level mode"])
    assert removable == 123

    # Both containers write a file the loader reads, and the packed one is the smaller at the floor.
    round_trip = payload["container_round_trip"]
    assert round_trip["packed"]["bytes"] == 263 and round_trip["packed"]["signs_exact"]
    assert round_trip["deflate"]["bytes"] == 289 and round_trip["deflate"]["signs_exact"]

    # The container difference is content, not size: two tensors of 131,072 parameters,
    # one where deflate wins by 15 B and one where it loses by 23 B.
    containers = payload["containers"]
    assert len(containers) == 11
    assert payload["deflate_wins"] == 6 and payload["deflate_loses"] == 5
    same_size = {point["name"]: point["difference"] for point in containers
                 if point["parameters"] == 131072}
    assert sorted(same_size.values()) == [-15, 23]
    assert min(point["difference"] for point in containers) == -9061
    assert max(point["difference"] for point in containers) == 26

    section = PAPER.read_text(encoding="utf-8").split("5.105 The 289-byte floor")[1]
    section = section.split("<h2>")[0]
    for text in ("Table 119", "Table 120", "263", "26", "79.2%", "123 B", "0.15%", "−9,061"):
        assert text in section, text


def test_the_changelog_lists_every_section_since_v2():
    """It said "everything below is new in v3" and stopped at §5.32 while the paper ran to §5.106."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from changelog import changelog_block, rewrite

    paper = PAPER.read_text(encoding="utf-8")
    history = (ROOT / "docs" / "history.md").read_text(encoding="utf-8")

    block = changelog_block(paper, history)
    assert block in paper
    listed = [int(number) for number in re.findall(r"<strong>§5\.(\d+)</strong>", block)]
    headings = [int(number) for number in re.findall(r"<h[23]>5\.(\d+) ", paper)]
    assert listed == [number for number in headings if number >= 18]
    assert len(listed) == len(set(listed))
    assert listed[-1] == max(headings)
    # The intro quotes the endpoints too; the generator owns both and a stale quoted
    # range would fail the same way a stale list does.
    quoted = re.search(r'<span class="changelog-range">([^<]+)</span>', paper)
    assert quoted, "the intro no longer marks the range the list covers"
    assert quoted.group(1) == f"§5.18 to §5.{max(headings)}"
    assert rewrite(paper, history) == paper
    # The stale sentence named v3 while the list stopped at §5.32.
    assert "new in <strong>v3</strong>" not in paper


def section_html(number: int) -> str:
    """The markup of §5.<number>, from its heading to the next section heading."""
    html = PAPER.read_text(encoding="utf-8")
    start = re.search(rf"<h[23]>5\.{number} ", html)
    assert start, f"§5.{number} has no heading"
    following = re.search(r"<h[23]>5\.\d+ ", html[start.end():])
    end = start.end() + following.start() if following else len(html)
    return html[start.start():end]


def test_the_machine_arc_counts_the_machines_it_prices():
    """§5.98 reads "nine machines" three ways; the count is the data's, not the prose's."""
    data = json.loads((ROOT / "docs" / "data" / "netlist_machines.json").read_text())
    machines = data["machines"]
    assert len(machines) == 9
    assert len({machine["name"] for machine in machines}) == 9
    assert "nine machines" in section_html(98)
    mechanics = (ROOT / "docs" / "mechanics.md").read_text(encoding="utf-8")
    assert "nine machines" in mechanics


def test_the_header_section_counts_the_archives_it_priced():
    """§5.104 says "sixteen archives" and "five headers"; both are in header_cost.json."""
    data = json.loads((ROOT / "docs" / "data" / "header_cost.json").read_text())
    assert len(data["archives"]) == 16
    assert len(data["totals"]) == 5
    section = section_html(104)
    assert "sixteen archives" in section
    assert "five headers" in section.lower()
    mechanics = (ROOT / "docs" / "mechanics.md").read_text(encoding="utf-8")
    assert "sixteen archives" in mechanics


def test_the_grid_sections_count_the_grids_and_checkpoints():
    """§5.83 is six grids on one checkpoint, §5.84 the same six on four."""
    one = json.loads((ROOT / "docs" / "data" / "lossless_grids.json").read_text())
    many = json.loads((ROOT / "docs" / "data" / "lossless_grids_models.json").read_text())
    assert len(one["variants"]) == 6
    assert len(many["grids"]) == 6
    assert len(many["models"]) == 4
    assert all(len(model["grids"]) == len(many["grids"]) for model in many["models"])
    assert "six grids" in section_html(83)
    four = section_html(84)
    assert "six grids" in four and "four checkpoints" in four
    mechanics = (ROOT / "docs" / "mechanics.md").read_text(encoding="utf-8")
    assert "six grids over the four models" in mechanics


def test_the_lossless_section_counts_the_models_it_archives():
    """§5.73 archives four trained models; the README said five and the data says four."""
    data = json.loads((ROOT / "docs" / "data" / "lossless.json").read_text())
    models = data["models"]
    assert len(models) == 4
    assert len({model["name"] for model in models}) == 4
    assert "four trained models" in section_html(73)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "four trained models" in readme
    assert "five trained models" not in readme


def test_the_fidelity_page_counts_the_configurations_it_scores():
    """The companion page's "seven configurations" is the seven rows of lossy.json."""
    data = json.loads((ROOT / "docs" / "data" / "lossy.json").read_text())
    assert len(data["rows"]) == 7
    fidelity = (ROOT / "docs" / "fidelity.html").read_text(encoding="utf-8")
    assert fidelity.count("seven configurations") == 2
    assert "Five of seven configurations" in fidelity
