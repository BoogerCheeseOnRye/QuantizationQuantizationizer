"""CLI tool: The Bat - Model compression utility"""
import torch
import torch.nn as nn
import click
from pathlib import Path
import json
from quantization import OneBitQuantizer, StructuredPruner, apply_1bit_quantization
from weight_sharing import ModelCompressor


def get_model_size(model: nn.Module, in_bytes: bool = False) -> float:
    """Calculate model size in MB"""
    total_params = sum(p.numel() for p in model.parameters())
    size_bytes = total_params * 4  # FP32 = 4 bytes
    size_mb = size_bytes / (1024 * 1024)
    return size_bytes if in_bytes else size_mb


@click.group()
def cli():
    """The Bat: Extreme model compression tool"""
    pass


@cli.command()
@click.argument('model_path', type=click.Path(exists=True))
@click.option('--threshold', default=0.1, help='Pruning threshold (0-1)')
@click.option('--codebook-size', default=256, help='Weight sharing codebook size')
@click.option('--output', default='compressed_model.pt', help='Output path')
def compress(model_path: str, threshold: float, codebook_size: int, output: str):
    """Compress a model: 1-bit + structured pruning + weight sharing"""
    click.echo(f"🦇 Loading model from {model_path}...")
    
    model = torch.load(model_path, map_location='cpu')
    if isinstance(model, dict):
        model = model.get('model', model)
    
    original_size = get_model_size(model)
    click.echo(f"Original size: {original_size:.2f} MB")
    
    click.echo(f"Applying 1-bit quantization + pruning (threshold={threshold})...")
    q_stats = apply_1bit_quantization(model, threshold=threshold)
    
    click.echo(f"Average sparsity: {q_stats.get('avg_sparsity', 0)*100:.1f}%")
    click.echo(f"Average compression: {q_stats.get('avg_compression_ratio', 0):.2f}x")
    
    click.echo("Computing weight sharing + entropy coding...")
    compressor = ModelCompressor(codebook_size=codebook_size)
    comp_report = compressor.compress(model)
    
    compressed_size = comp_report['total_compressed_size'] / (8 * 1024 * 1024)
    final_ratio = comp_report['final_ratio']
    
    click.echo(f"\n✅ Compression Results:")
    click.echo(f"   Original:   {original_size:.2f} MB")
    click.echo(f"   Compressed: {compressed_size:.2f} MB")
    click.echo(f"   Ratio:      {final_ratio:.1f}x")
    click.echo(f"   Reduction:  {(1 - compressed_size/original_size)*100:.1f}%")
    
    torch.save(model, output)
    click.echo(f"\n💾 Saved to {output}")
    
    # Save report
    report_path = Path(output).stem + '_report.json'
    with open(report_path, 'w') as f:
        json.dump(comp_report, f, indent=2, default=str)
    click.echo(f"📊 Report saved to {report_path}")


@cli.command()
@click.argument('model_path', type=click.Path(exists=True))
@click.option('--threshold', default=0.1, help='Pruning threshold')
def analyze(model_path: str, threshold: float):
    """Analyze compression potential without saving"""
    click.echo(f"🔍 Analyzing {model_path}...")
    
    model = torch.load(model_path, map_location='cpu')
    if isinstance(model, dict):
        model = model.get('model', model)
    
    original_size = get_model_size(model)
    click.echo(f"Original size: {original_size:.2f} MB")
    
    click.echo("\nLayer Analysis:")
    click.echo(f"{'Layer':<40} {'Sparsity':<12} {'Compression':<12}")
    click.echo("-" * 64)
    
    q_stats = apply_1bit_quantization(model, threshold=threshold)
    for layer_name, stats in q_stats.get('layers', {}).items():
        sparsity = stats['sparsity'] * 100
        ratio = stats['compression_ratio']
        click.echo(f"{layer_name:<40} {sparsity:>10.1f}% {ratio:>10.1f}x")
    
    if 'avg_sparsity' in q_stats:
        click.echo("-" * 64)
        click.echo(f"{'AVERAGE':<40} {q_stats['avg_sparsity']*100:>10.1f}% {q_stats['avg_compression_ratio']:>10.1f}x")


@cli.command()
@click.argument('model_path', type=click.Path(exists=True))
def estimate(model_path: str):
    """Estimate extreme compression: 1-bit + pruning + weight sharing + entropy"""
    model = torch.load(model_path, map_location='cpu')
    if isinstance(model, dict):
        model = model.get('model', model)
    
    original_mb = get_model_size(model)
    
    # Conservative estimate: 1-bit + 90% sparsity + entropy
    # ~2 bits per weight after quantization
    # 99% sparsity: 0.99 * 1 + 0.01 * 2 = 1.01 bits
    # With entropy coding on indices: ~0.5 bits effective
    
    extreme_estimate_mb = original_mb * 32 * 0.005 / 32  # ~0.5% of original
    conservative_estimate_mb = original_mb * 0.05  # ~5%
    
    click.echo(f"Original Model: {original_mb:.2f} MB")
    click.echo(f"\nCompression Estimates:")
    click.echo(f"  Conservative (1-bit + 90% sparse): {conservative_estimate_mb:.2f} MB ({conservative_estimate_mb/original_mb*100:.1f}%)")
    click.echo(f"  Extreme (1-bit + 99% sparse + entropy): {extreme_estimate_mb:.2f} MB ({extreme_estimate_mb/original_mb*100:.1f}%)")
    click.echo(f"\nFor 14B model → ~100MB: Need ~1400x compression")
    click.echo(f"  With current pipeline: ~200x realistic")
    click.echo(f"  Gap: Requires additional techniques (LoRA pruning, distillation)")


if __name__ == '__main__':
    cli()
