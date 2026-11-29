"""Demo: build a small model, compress it, reload the archive, measure the error."""
import click
import torch
import torch.nn as nn

from bat import get_model_size, human_bytes
from weight_sharing import ModelCompressor


def create_test_model(size: str = "small") -> nn.Module:
    """Create a test model for compression demonstration."""
    configs = {
        "small": [256, 512, 512, 256],
        "medium": [768, 1024, 1024, 768],
        "large": [2048, 4096, 4096, 2048],
    }
    dims = configs.get(size, configs["small"])

    class TestModel(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.layers = nn.ModuleList()
            for i in range(len(dims) - 1):
                self.layers.append(nn.Linear(dims[i], dims[i + 1]))
                if i < len(dims) - 2:
                    self.layers.append(nn.ReLU())
            # 1-D parameters are stored raw; they exercise the passthrough path.
            self.norm = nn.LayerNorm(dims[-1])

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return self.norm(x)

    torch.manual_seed(0)
    return TestModel(dims)


def compress_and_measure(name, model, archive, **options):
    compressor = ModelCompressor(**options)
    result = compressor.compress(model)
    artifact, report = result["artifact"], result["report"]
    metrics = compressor.verify(artifact, model.state_dict())

    ModelCompressor.save(artifact, archive)
    reloaded = compressor.decompress(ModelCompressor.load(archive))

    click.echo(f"{name}:")
    click.echo(f"  archive:  {human_bytes(report['compressed_bytes'])}")
    click.echo(
        f"  ratio:    {report['ratio']:.2f}x  "
        f"({report['bits_per_weight']:.2f} bits/weight)"
    )
    click.echo(f"  sparsity: {report['sparsity'] * 100:.1f}%")
    click.echo(
        f"  cosine:   {metrics['cosine_similarity_encoded']:.4f} (encoded weights)  "
        f"max|err|: {metrics['max_abs_error']:.4f}"
    )
    click.echo(f"  reloaded: {archive} -> {len(reloaded)} tensors\n")


def main():
    model = create_test_model("small")
    params = sum(p.numel() for p in model.parameters())
    click.echo(f"🦇 Test model: {params:,} params ({get_model_size(model):.2f} MB FP32)")

    model_path = "test_model.pt"
    torch.save(model.state_dict(), model_path)
    click.echo(f"💾 Saved state dict to {model_path}\n")

    compress_and_measure(
        "1-bit only", model, "test_model_ternary.thebat", mode="ternary", threshold=0.1
    )
    compress_and_measure(
        "1-bit + 50% block pruning",
        model,
        "test_model_ternary_pruned.thebat",
        mode="ternary",
        threshold=0.1,
        prune_ratio=0.5,
    )
    compress_and_measure(
        "k-means weight sharing (16 entries)",
        model,
        "test_model_codebook.thebat",
        mode="codebook",
        codebook_size=16,
    )
    click.echo("✅ Demo complete.")


if __name__ == "__main__":
    main()
