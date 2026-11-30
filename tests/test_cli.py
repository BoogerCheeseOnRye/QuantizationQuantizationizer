import json

import click
import pytest
import torch
import torch.nn as nn
from click.testing import CliRunner

from bat import cli
from weight_sharing import ModelCompressor


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 8))


def test_help_lists_commands():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    for command in ("compress", "decompress", "analyze", "estimate", "verify"):
        assert command in result.output


def test_compress_then_decompress(tmp_path):
    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save(model, model_path)  # pickled module, not a state dict

    archive = tmp_path / "model.thebat"
    result = CliRunner().invoke(
        cli, ["compress", str(model_path), "-o", str(archive), "--threshold", "0.2"]
    )
    assert result.exit_code == 0, result.output
    assert archive.exists()

    report = json.loads((tmp_path / "model_report.json").read_text())
    assert report["ratio"] > 1.0
    assert report["compressed_bytes"] == archive.stat().st_size

    output = tmp_path / "decompressed.pt"
    result = CliRunner().invoke(cli, ["decompress", str(archive), "-o", str(output)])
    assert result.exit_code == 0, result.output

    state = torch.load(output, map_location="cpu", weights_only=True)
    assert set(state) == set(model.state_dict())
    for name, tensor in model.state_dict().items():
        assert state[name].shape == tensor.shape


def test_compress_accepts_state_dict_file(tmp_path):
    model_path = tmp_path / "state.pt"
    torch.save(make_model().state_dict(), model_path)

    archive = tmp_path / "state.thebat"
    result = CliRunner().invoke(cli, ["compress", str(model_path), "-o", str(archive)])
    assert result.exit_code == 0, result.output
    assert archive.exists()


def test_analyze_estimate_and_verify(tmp_path):
    model_path = tmp_path / "model.pt"
    torch.save(make_model(), model_path)

    runner = CliRunner()
    analyze = runner.invoke(cli, ["analyze", str(model_path), "--threshold", "0.2"])
    assert analyze.exit_code == 0, analyze.output
    assert "TOTAL" in analyze.output
    assert "0.weight" in analyze.output

    estimate = runner.invoke(cli, ["estimate", str(model_path), "--mode", "codebook"])
    assert estimate.exit_code == 0, estimate.output
    assert "Ratio" in estimate.output

    verify = runner.invoke(cli, ["verify", str(model_path)])
    assert verify.exit_code == 0, verify.output
    assert "cosine (encoded)" in verify.output
    assert "cosine (all)" in verify.output
    assert "Structure preserved" in verify.output


def test_compress_rejects_missing_file(tmp_path):
    result = CliRunner().invoke(cli, ["compress", str(tmp_path / "nope.pt")])
    assert result.exit_code != 0


def test_decompress_rejects_foreign_file(tmp_path):
    path = tmp_path / "random.pt"
    torch.save({"weight": torch.zeros(2, 2)}, path)
    result = CliRunner().invoke(cli, ["decompress", str(path)])
    assert result.exit_code != 0
    assert "could not read archive" in result.output


def test_default_archive_is_not_a_batch_script(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model_path = tmp_path / "model.pt"
    torch.save(make_model(), model_path)

    result = CliRunner().invoke(cli, ["compress", str(model_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "compressed.thebat").exists()
    assert not (tmp_path / "compressed.bat").exists()


def test_compress_refuses_bat_output(tmp_path):
    """Windows would execute a .bat, so the CLI refuses to create one."""
    model_path = tmp_path / "model.pt"
    torch.save(make_model(), model_path)
    archive = tmp_path / "model.bat"

    result = CliRunner().invoke(cli, ["compress", str(model_path), "-o", str(archive)])
    assert result.exit_code != 0
    assert ".bat" in result.output
    assert ".thebat" in result.output
    assert not archive.exists()


def test_decompress_still_reads_legacy_bat_archive(tmp_path):
    """Reading a legacy .bat must keep working: only writing is refused."""
    model_path = tmp_path / "model.pt"
    torch.save(make_model(), model_path)
    current = tmp_path / "model.thebat"
    result = CliRunner().invoke(cli, ["compress", str(model_path), "-o", str(current)])
    assert result.exit_code == 0, result.output

    legacy = tmp_path / "legacy.bat"
    legacy.write_bytes(current.read_bytes())
    output = tmp_path / "restored.pt"
    result = CliRunner().invoke(cli, ["decompress", str(legacy), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert torch.load(output, map_location="cpu", weights_only=True)


def test_invalid_option_is_reported(tmp_path):
    model_path = tmp_path / "model.pt"
    torch.save(make_model(), model_path)
    result = CliRunner().invoke(cli, ["compress", str(model_path), "--threshold", "1.5"])
    assert result.exit_code != 0


def test_the_cli_defaults_to_the_container_the_paper_measured():
    """§5.49: on a small model the container is worth more than the coder, so the default moved."""
    import bat

    option = next(p for p in bat.compress.params if getattr(p, "name", "") == "container")
    assert option.default == "deflate"
    assert bat.build_compressor("ternary", 0.2, 16, 64, 0.0).container == "deflate"


def test_flat_codes_are_optional_and_round_trip(tmp_path):
    """§5.49: --flat costs under 3% of the bytes for codebook 16 and keeps the weights."""
    import numpy as np
    from bat import build_compressor

    g = torch.Generator().manual_seed(0)
    state = {"w": torch.randn(64, 32, generator=g) * 0.04}
    plain = build_compressor("codebook", 0.1, 16, 8, 0.0)
    flat = build_compressor("codebook", 0.1, 16, 8, 0.0, flat=True)
    assert flat.container == "deflate"
    plain_art = plain.compress(state)["artifact"]
    flat_art = flat.compress(state)["artifact"]

    from weight_sharing import HuffmanCoder
    layer = next(iter(flat_art["layers"].values()))
    assert HuffmanCoder(np.asarray(layer["code_lengths"])).uniform_width() == 4
    assert ModelCompressor.artifact_bytes(flat_art) < 1.03 * ModelCompressor.artifact_bytes(plain_art)

    left = plain.decompress(plain_art)
    right = flat.decompress(flat_art)
    assert all(torch.equal(left[name], right[name]) for name in left)


def test_per_layer_codebooks_are_opt_in_and_version_two():
    """§5.52: a per-tensor codebook is a header map, not a new format version."""
    torch.manual_seed(0)
    state = {"a.weight": torch.randn(8, 9), "b.weight": torch.randn(16, 9)}
    plain = ModelCompressor(mode="codebook", codebook_size=8).compress(state)["artifact"]
    assert "codebook_sizes" not in plain["config"], "the map only appears when the option is used"

    mixed = ModelCompressor(mode="codebook", codebook_size=8,
                            layer_codebook_sizes={"a.weight": 2})
    artifact = mixed.compress(state)["artifact"]
    assert artifact["config"]["codebook_sizes"] == {"a.weight": 2}
    assert artifact["version"] == plain["version"] == 2, "a mixture needs no new version"
    assert int(artifact["layers"]["a.weight"]["codebook"].numel()) == 2
    assert int(artifact["layers"]["b.weight"]["codebook"].numel()) == 8
    restored = mixed.decompress(artifact)
    assert set(restored) == set(state)
    assert all(restored[name].shape == state[name].shape for name in state)
    # a reader that never heard of the map decodes the same tensors
    naive = ModelCompressor(mode="codebook", codebook_size=8).decompress(artifact)
    assert torch.equal(naive["a.weight"], restored["a.weight"])
    assert torch.equal(naive["b.weight"], restored["b.weight"])

    with pytest.raises(ValueError):
        ModelCompressor(mode="codebook", codebook_size=8, layer_codebook_sizes={"a.weight": 1})
    with pytest.raises(ValueError):
        ModelCompressor(mode="codebook", codebook_size=8,
                        layer_codebook_sizes={"c.weight": 4}).compress(state)


def test_the_cli_takes_per_layer_codebooks(tmp_path):
    from bat import parse_layer_codebook

    assert parse_layer_codebook(("conv1.weight=4", "fc.weight=16")) == {
        "conv1.weight": 4, "fc.weight": 16}
    with pytest.raises(click.BadParameter):
        parse_layer_codebook(("conv1.weight",))

    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict()}, model_path)
    archive = tmp_path / "mixed.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(archive), "--mode", "codebook",
        "--codebook-size", "8", "--layer-codebook", "0.weight=4",
    ])
    assert result.exit_code == 0, result.output
    assert "per-layer codebook: 0.weight=4" in result.output
    artifact = ModelCompressor.load(str(archive))
    assert artifact["config"]["codebook_sizes"] == {"0.weight": 4}
    assert artifact["version"] == 2


def test_the_cli_takes_row_codebooks(tmp_path):
    """§5.57: --row-codebook writes a codebook-rows layer and stays version 2."""
    from bat import parse_row_codebook

    assert parse_row_codebook(("fc1.weight=0.8", "0.weight=1")) == {
        "fc1.weight": 0.8, "0.weight": 1.0}
    with pytest.raises(click.BadParameter):
        parse_row_codebook(("fc1.weight",))

    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict()}, model_path)
    archive = tmp_path / "rows.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(archive), "--mode", "codebook",
        "--codebook-size", "8", "--row-codebook", "2.weight=0.8",
    ])
    assert result.exit_code == 0, result.output
    assert "per-row codebook:" in result.output
    artifact = ModelCompressor.load(str(archive))
    layer = artifact["layers"]["2.weight"]
    assert layer["kind"] == "codebook-rows"
    assert artifact["config"]["row_codebook_shares"] == {"2.weight": 0.8}
    assert artifact["version"] == 2, "a self-describing layer needs no new version"
    sizes = layer["row_sizes"].tolist()
    assert len(sizes) == model[2].weight.shape[0]
    assert max(sizes) <= 8 and set(sizes) <= {2, 4, 8}
    restored = ModelCompressor(mode="codebook", codebook_size=8).decompress(artifact)
    assert torch.equal(restored["2.weight"], ModelCompressor(
        mode="codebook", codebook_size=8, row_codebook_shares={"2.weight": 0.8},
    ).decompress(artifact)["2.weight"])


def test_the_cli_takes_block_codebooks(tmp_path):
    """§5.64: --codebook-blocks groups rows so one table serves each group."""
    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict()}, model_path)
    archive = tmp_path / "blocks.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(archive), "--mode", "codebook",
        "--codebook-size", "8", "--codebook-blocks", "4",
    ])
    assert result.exit_code == 0, result.output
    artifact = ModelCompressor.load(str(archive))
    layer = artifact["layers"]["2.weight"]
    rows = model[2].weight.shape[0]
    assert layer["kind"] == "codebook-blocks"
    assert artifact["config"]["codebook_blocks"] == 4
    assert artifact["version"] == 2, "a self-describing layer needs no new version"
    assert len(layer["block_sizes"]) == min(4, rows)
    assert int(layer["block_rows"].sum()) == rows
    restored = ModelCompressor(mode="codebook", codebook_size=8).decompress(artifact)
    assert restored["2.weight"].shape == model[2].weight.shape

    bad = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(tmp_path / "bad.thebat"), "--mode", "codebook",
        "--codebook-blocks", "1",
    ])
    assert bad.exit_code != 0 and "codebook_blocks" in bad.output


def test_the_cli_budgets_the_block_layer(tmp_path):
    """§5.65: --block-share walks each block's K down and stores the plan."""
    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict()}, model_path)
    archive = tmp_path / "budget.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(archive), "--mode", "codebook",
        "--codebook-size", "16", "--codebook-blocks", "8", "--block-share", "0.6",
    ])
    assert result.exit_code == 0, result.output
    artifact = ModelCompressor.load(str(archive))
    layer = artifact["layers"]["2.weight"]
    assert artifact["config"]["codebook_blocks"] == 8
    assert artifact["config"]["block_share"] == 0.6
    assert layer["kind"] == "codebook-blocks"
    assert max(layer["block_sizes"].tolist()) <= 16
    assert len(layer["block_sizes"]) == min(8, model[2].weight.shape[0])
    restored = ModelCompressor(mode="codebook", codebook_size=16).decompress(artifact)
    assert restored["2.weight"].shape == model[2].weight.shape

    no_blocks = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(tmp_path / "nope.thebat"),
        "--mode", "codebook", "--block-share", "0.8",
    ])
    assert no_blocks.exit_code != 0 and "block_share" in no_blocks.output


def test_the_cli_takes_a_per_tensor_block_policy(tmp_path):
    """§5.67: --block-codebook forces or guards the block layer per tensor."""
    from bat import parse_block_policy

    assert parse_block_policy(("fc1.weight=auto", "fc2.weight=8:0.8", "fc3=auto:2")) == {
        "fc1.weight": "auto", "fc2.weight": "8:0.8", "fc3": "auto:2"}
    with pytest.raises(click.BadParameter):
        parse_block_policy(("fc1.weight",))
    with pytest.raises(click.BadParameter):
        parse_block_policy(("fc1.weight=1:0.8",))

    model = make_model()
    model_path = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict()}, model_path)
    archive = tmp_path / "policy.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(archive), "--mode", "codebook",
        "--codebook-size", "16", "--block-codebook", "2.weight=auto",
    ])
    assert result.exit_code == 0, result.output
    artifact = ModelCompressor.load(str(archive))
    layer = artifact["layers"]["2.weight"]
    if layer["kind"] == "codebook-blocks":
        assert artifact["config"]["block_policies"] == {"2.weight": "auto"}
        assert max(layer["block_sizes"].tolist()) <= 16
    else:
        assert "block_policies" not in artifact["config"], "a decline leaves no trace"

    forced = tmp_path / "forced.thebat"
    result = CliRunner().invoke(cli, [
        "compress", str(model_path), "-o", str(forced), "--mode", "codebook",
        "--codebook-size", "16", "--block-codebook", "2.weight=4:0.8",
    ])
    assert result.exit_code == 0, result.output
    artifact = ModelCompressor.load(str(forced))
    assert artifact["layers"]["2.weight"]["kind"] == "codebook-blocks"
    assert artifact["config"]["block_policies"] == {"2.weight": "4:0.8"}


def test_the_auto_row_policy_decides_from_the_tensor_alone():
    """§5.59: 'auto' takes rows on a wide, heterogeneous tensor and declines a narrow one."""
    from bat import parse_row_codebook

    assert parse_row_codebook(("fc.weight=auto",)) == {"fc.weight": "auto"}
    with pytest.raises(click.BadParameter):
        parse_row_codebook(("fc.weight=half",))

    torch.manual_seed(0)
    scales = torch.arange(1, 33, dtype=torch.float32).reshape(-1, 1)
    state = {"w.weight": torch.randn(32, 784) * scales * 0.02,
             "v.weight": torch.randn(32, 96)}
    compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                 row_codebook_shares={"w.weight": "auto", "v.weight": "auto"})
    artifact = compressor.compress(state)["artifact"]
    assert artifact["layers"]["w.weight"]["kind"] == "codebook-rows"
    assert artifact["layers"]["v.weight"]["kind"] == "codebook", "a 96-weight row does not pay"
    assert artifact["config"]["row_codebook_shares"] == {"w.weight": "auto"}, (
        "a declined tensor is not recorded, so asking costs nothing")
    restored = compressor.decompress(artifact)
    assert set(restored) == set(state)
    assert restored["w.weight"].shape == state["w.weight"].shape


def test_bare_auto_offers_every_tensor_to_the_policy():
    """§5.60: 'auto' without a tensor name; a model it says no to is left untouched."""
    from bat import parse_row_codebook

    assert parse_row_codebook(("auto",)) == {"*": "auto"}
    with pytest.raises(click.BadParameter):
        parse_row_codebook(("half",))

    torch.manual_seed(0)
    scales = torch.arange(1, 33, dtype=torch.float32).reshape(-1, 1)
    state = {"w.weight": torch.randn(32, 784) * scales * 0.02,
             "v.weight": torch.randn(32, 96)}
    compressor = ModelCompressor(mode="codebook", codebook_size=16,
                                 row_codebook_shares=parse_row_codebook(("auto",)))
    artifact = compressor.compress(state)["artifact"]
    assert artifact["layers"]["w.weight"]["kind"] == "codebook-rows"
    assert artifact["config"]["row_codebook_shares"] == {"*": "auto"}
    assert ModelCompressor.artifact_bytes(artifact, "deflate") <= ModelCompressor.artifact_bytes(
        ModelCompressor(mode="codebook", codebook_size=16).compress(state)["artifact"], "deflate")

    flat = {"u.weight": torch.randn(16, 32) * 0.02}
    declined = ModelCompressor(mode="codebook", codebook_size=16,
                               row_codebook_shares={"*": "auto"}).compress(flat)["artifact"]
    assert declined["layers"]["u.weight"]["kind"] == "codebook"
    assert "row_codebook_shares" not in declined["config"]


def test_the_loosened_guard_spells_out_its_numbers():
    """§5.61: auto:SAVE:BAND buys bytes the bare guard declines, and still refuses a narrow row."""
    from bat import parse_row_codebook

    assert parse_row_codebook(("auto:0.10:0.75",)) == {"*": "auto:0.1:0.75"}
    assert parse_row_codebook(("fc.weight=auto:0.5:0",)) == {"fc.weight": "auto:0.5:0"}
    for bad in ("auto:1:0.5", "auto:0.2:-1", "auto:0.2", "auto:0.2:0.1:9"):
        with pytest.raises(click.BadParameter):
            parse_row_codebook((bad,))

    torch.manual_seed(0)
    scales = torch.arange(1, 33, dtype=torch.float32).reshape(-1, 1)
    state = {"w.weight": torch.randn(32, 784) * scales * 0.02}
    plain = ModelCompressor(mode="codebook", codebook_size=16)
    loose = ModelCompressor(mode="codebook", codebook_size=16,
                            row_codebook_shares={"*": "auto:0.10:1.00"})
    plain_artifact = plain.compress(state)["artifact"]
    artifact = loose.compress(state)["artifact"]
    assert artifact["layers"]["w.weight"]["kind"] == "codebook-rows"
    assert artifact["config"]["row_codebook_shares"] == {"*": "auto:0.1:1"}
    assert (ModelCompressor.artifact_bytes(artifact, "deflate")
            < ModelCompressor.artifact_bytes(plain_artifact, "deflate"))

    flat = {"u.weight": torch.randn(16, 32) * 0.02}
    declined = ModelCompressor(mode="codebook", codebook_size=16,
                               row_codebook_shares={"*": "auto:0.10:1.00"}).compress(flat)["artifact"]
    assert declined["layers"]["u.weight"]["kind"] == "codebook"
    assert "row_codebook_shares" not in declined["config"]
