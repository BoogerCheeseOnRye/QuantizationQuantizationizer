import pytest
import torch
import torch.nn as nn

from weight_sharing import ModelCompressor


class ToyNet(nn.Module):
    """Linear + Conv2d + LayerNorm, so all layer kinds are exercised."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(32, 64)
        self.conv = nn.Conv2d(3, 8, 3)
        self.norm = nn.LayerNorm(64)
        self.fc2 = nn.Linear(64, 4)

    def forward(self, x):  # pragma: no cover - not used by the tests
        x = torch.relu(self.fc1(x))
        return self.norm(self.fc2(x))


@pytest.fixture
def model():
    torch.manual_seed(0)
    return ToyNet()


def cosine(a, b):
    return float(
        torch.nn.functional.cosine_similarity(
            a.reshape(-1).float(), b.reshape(-1).float(), dim=0
        )
    )


def test_report_matches_measured_archive_size(model):
    result = ModelCompressor(mode="ternary", threshold=0.1).compress(model)
    report = result["report"]

    assert report["compressed_bytes"] == ModelCompressor.artifact_bytes(result["artifact"])
    assert report["ratio"] > 1.0
    assert report["encoded_layers"] == 3  # fc1, conv, fc2
    # 5 raw tensors: fc1.bias, conv.bias, fc2.bias, norm.weight, norm.bias
    assert report["raw_layers"] == 5
    assert 0.0 <= report["sparsity"] < 1.0


def test_roundtrip_preserves_structure_and_accuracy(model):
    compressor = ModelCompressor(mode="ternary", threshold=0.1)
    artifact = compressor.compress(model)["artifact"]
    rebuilt = compressor.decompress(artifact)
    reference = model.state_dict()

    assert set(rebuilt) == set(reference)
    for name, tensor in reference.items():
        assert rebuilt[name].shape == tensor.shape
        assert rebuilt[name].dtype == tensor.dtype

    metrics = compressor.verify(artifact, reference)
    assert metrics["missing"] == []
    assert metrics["shape_mismatch"] == []
    assert metrics["cosine_similarity"] > 0.5
    assert metrics["mean_abs_error"] < metrics["max_abs_error"]
    assert torch.isfinite(torch.tensor(metrics["rmse"]))


def test_one_dimensional_parameters_are_lossless(model):
    compressor = ModelCompressor(mode="ternary")
    artifact = compressor.compress(model)["artifact"]
    rebuilt = compressor.decompress(artifact)

    assert artifact["layers"]["fc2.bias"]["kind"] == "raw"
    assert torch.equal(rebuilt["fc2.bias"], model.fc2.bias)
    assert torch.equal(rebuilt["norm.weight"], model.norm.weight)
    assert torch.equal(rebuilt["conv.bias"], model.conv.bias)


def test_archive_saves_and_loads_identically(model, tmp_path):
    compressor = ModelCompressor(mode="ternary")
    artifact = compressor.compress(model)["artifact"]
    path = tmp_path / "model.thebat"

    compressor.save(artifact, path)
    loaded = ModelCompressor.load(path)

    assert loaded["format"] == ModelCompressor.FORMAT
    assert loaded["mode"] == "ternary"
    first = compressor.decompress(artifact)
    second = compressor.decompress(loaded)
    for name in first:
        assert torch.equal(first[name], second[name])


def test_archive_is_smaller_than_fp32_state(model):
    report = ModelCompressor(mode="ternary").compress(model)["report"]
    original = sum(t.numel() * t.element_size() for t in model.state_dict().values())
    assert report["original_bytes"] == original
    assert report["compressed_bytes"] < original


def test_pruning_increases_sparsity(model):
    baseline = ModelCompressor(mode="ternary", threshold=0.05).compress(model)["report"]
    pruned = ModelCompressor(
        mode="ternary", threshold=0.05, prune_ratio=0.5
    ).compress(model)["report"]
    assert pruned["sparsity"] > baseline["sparsity"]

    artifact = ModelCompressor(mode="ternary", prune_ratio=0.5).compress(model)["artifact"]
    rebuilt = ModelCompressor(mode="ternary").decompress(artifact)
    zero_fraction = float((rebuilt["fc1.weight"] == 0).float().mean())
    assert zero_fraction > 0.4


def test_codebook_mode_roundtrip(model):
    compressor = ModelCompressor(mode="codebook", codebook_size=16)
    result = compressor.compress(model)
    artifact, report = result["artifact"], result["report"]

    rebuilt = compressor.decompress(artifact)
    assert report["ratio"] > 1.0
    assert report["config"]["codebook_size"] == 16
    for name in ("fc1.weight", "conv.weight", "fc2.weight"):
        assert artifact["layers"][name]["kind"] == "codebook"
        assert cosine(rebuilt[name], model.state_dict()[name]) > 0.9


def test_compress_accepts_state_dict_and_wrapped_dicts(model):
    state = model.state_dict()
    for candidate in (state, {"state_dict": state}, {"model": model}):
        artifact = ModelCompressor(mode="ternary").compress(candidate)["artifact"]
        assert set(ModelCompressor().decompress(artifact)) == set(state)


def test_compress_rejects_non_model_input():
    with pytest.raises(TypeError):
        ModelCompressor().compress("not a model")
    with pytest.raises(TypeError):
        ModelCompressor().compress({"a": 1})


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        ModelCompressor(mode="binary")
    with pytest.raises(ValueError):
        ModelCompressor(prune_ratio=1.0)
    with pytest.raises(ValueError):
        ModelCompressor(threshold=1.5)


def test_decompress_rejects_foreign_archive():
    with pytest.raises(ValueError):
        ModelCompressor().decompress({"format": "something-else"})
    with pytest.raises(ValueError):
        ModelCompressor().decompress(
            {"format": ModelCompressor.FORMAT, "version": 999}
        )


def test_verify_detects_missing_tensors(model):
    artifact = ModelCompressor().compress(model)["artifact"]
    reference = dict(model.state_dict())
    reference["extra.weight"] = torch.zeros(2, 2)

    metrics = ModelCompressor().verify(artifact, reference)
    assert metrics["missing"] == ["extra.weight"]


def test_tiny_layers_are_stored_raw():
    model = nn.Linear(2, 2)
    artifact = ModelCompressor().compress(model)["artifact"]
    assert artifact["layers"]["weight"]["kind"] == "raw"
    state = ModelCompressor().decompress(artifact)
    assert torch.equal(state["weight"], model.weight)


def test_lossless_mode_returns_the_exact_tensors(model, tmp_path):
    compressor = ModelCompressor(mode="lossless", container="deflate")
    artifact = compressor.compress(model)["artifact"]
    assert all(layer["kind"] == "planes" for layer in artifact["layers"].values())

    for container in ("zip", "packed", "deflate"):
        path = tmp_path / f"lossless-{container}.thebat"
        ModelCompressor.save(artifact, path, container=container)
        rebuilt = ModelCompressor().decompress(ModelCompressor.load(path))
        for name, tensor in model.state_dict().items():
            assert rebuilt[name].dtype == tensor.dtype, name
            assert rebuilt[name].shape == tensor.shape, name
            assert torch.equal(rebuilt[name], tensor), name

    metrics = compressor.verify(artifact, model.state_dict())
    assert metrics["max_abs_error"] == 0.0
    assert metrics["rmse"] == 0.0


def test_lossless_mode_keeps_buffers_odd_shapes_and_dtypes():
    state = {
        "steps": torch.tensor(7, dtype=torch.int64),
        "double": torch.linspace(-1.0, 1.0, 15, dtype=torch.float64).reshape(5, 3),
        "empty": torch.zeros(0, 4),
        "flags": torch.tensor([True, False, True]),
    }
    compressor = ModelCompressor(mode="lossless")
    artifact = compressor.compress(state)["artifact"]
    rebuilt = compressor.decompress(artifact)

    for name, tensor in state.items():
        assert rebuilt[name].dtype == tensor.dtype, name
        assert torch.equal(rebuilt[name], tensor), name
    assert torch.equal(compressor.decompress_slice(artifact, "double", 1, 4),
                       state["double"].reshape(-1)[1:4])


def test_lossless_mode_refuses_every_lossy_option():
    for options in ({"prune_ratio": 0.5}, {"side_dtype": "fp16"},
                    {"layer_codebook_sizes": {"fc1": 8}}, {"row_codebook_shares": {"*": 0.5}},
                    {"codebook_blocks": 4}, {"block_policies": {"*": "auto"}}):
        with pytest.raises(ValueError):
            ModelCompressor(mode="lossless", **options)


def test_the_lossless_back_end_codes_each_plane_as_its_own_stream():
    state = {"weight": torch.randn(48, 12) * 0.5, "bias": torch.linspace(-0.3, 0.3, 12)}
    compressor = ModelCompressor(mode="lossless", container="deflate")
    artifact = compressor.compress(state)["artifact"]
    for layer in artifact["layers"].values():
        assert len(layer["coders"]) == layer["itemsize"]
        assert len(layer["stream_sizes"]) == layer["itemsize"]
        assert set(layer["coders"]) <= {"deflate", "rans"}
        assert int(layer["streams"].numel()) == sum(layer["stream_sizes"])
        # Only the exponent plane is offered to the arithmetic coder.
        assert layer["coders"][:-1] == ["deflate"] * (layer["itemsize"] - 1)
    rebuilt = compressor.decompress(artifact)
    for name, tensor in state.items():
        assert torch.equal(rebuilt[name], tensor), name


def test_archives_written_before_the_plane_streams_still_load():
    state = {"weight": torch.randn(20, 5), "bias": torch.randn(5)}
    compressor = ModelCompressor(mode="lossless")
    artifact = compressor.compress(state)["artifact"]
    legacy = {}
    for name, layer in artifact["layers"].items():
        whole = state[name].detach().cpu().contiguous()
        itemsize = int(whole.element_size())
        planes = whole.reshape(-1).view(torch.uint8).reshape(-1, itemsize).T.reshape(-1).clone()
        legacy[name] = {
            "name": name,
            "kind": "planes",
            "shape": tuple(whole.shape),
            "dtype": str(whole.dtype).replace("torch.", ""),
            "numel": int(whole.numel()),
            "itemsize": itemsize,
            "planes": planes,
            "payload_bits": int(planes.numel()) * 8,
        }
    older = dict(artifact)
    older["layers"] = legacy
    rebuilt = compressor.decompress(older)
    for name, tensor in state.items():
        assert torch.equal(rebuilt[name], tensor), name
