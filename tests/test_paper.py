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
    assert len(items) == 1, f"open list has {len(items)} items"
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
    assert len(readme.split("\n")) <= 290, "README is growing again; move detail into docs/"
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
    count = PAPER.read_text(encoding="utf-8").count("<table>")
    readme = (PAPER.parents[1] / "README.md").read_text(encoding="utf-8")
    assert f"{count} measured tables" in readme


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
