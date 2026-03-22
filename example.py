"""Example: Create & compress a test model"""
import torch
import torch.nn as nn
from bat import get_model_size, compress, analyze
import click


def create_test_model(size: str = 'small') -> nn.Module:
    """Create a test model for compression demonstration"""
    
    configs = {
        'small': [256, 512, 512, 256],
        'medium': [768, 1024, 1024, 768],
        'large': [2048, 4096, 4096, 2048],
    }
    
    dims = configs.get(size, configs['small'])
    
    class TestModel(nn.Module):
        def __init__(self, dims):
            super().__init__()
            self.layers = nn.ModuleList()
            for i in range(len(dims) - 1):
                self.layers.append(nn.Linear(dims[i], dims[i+1]))
                if i < len(dims) - 2:
                    self.layers.append(nn.ReLU())
        
        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x
    
    return TestModel(dims)


def main():
    click.echo("🦇 Creating test model...")
    model = create_test_model('large')
    
    original_size = get_model_size(model)
    click.echo(f"Original size: {original_size:.2f} MB")
    
    model_path = 'test_model.pt'
    torch.save(model.state_dict(), model_path)
    click.echo(f"Saved to {model_path}")
    
    # Run compression
    click.echo("\n" + "="*50)
    click.echo("COMPRESSION PIPELINE")
    click.echo("="*50 + "\n")
    
    from quantization import apply_1bit_quantization
    q_stats = apply_1bit_quantization(model, threshold=0.1)
    
    click.echo(f"1-BIT QUANTIZATION STATS:")
    click.echo(f"  Avg Sparsity: {q_stats.get('avg_sparsity', 0)*100:.1f}%")
    click.echo(f"  Avg Compression: {q_stats.get('avg_compression_ratio', 0):.2f}x")
    
    from weight_sharing import ModelCompressor
    compressor = ModelCompressor(codebook_size=256)
    comp_report = compressor.compress(model)
    
    final_size_mb = comp_report['total_compressed_size'] / (8 * 1024 * 1024)
    final_ratio = comp_report['final_ratio']
    
    click.echo(f"\nFINAL COMPRESSION:")
    click.echo(f"  Original:   {original_size:.2f} MB")
    click.echo(f"  Compressed: {final_size_mb:.2f} MB")
    click.echo(f"  Ratio:      {final_ratio:.1f}x")
    click.echo(f"  Reduction:  {(1 - final_size_mb/original_size)*100:.1f}%")
    
    click.echo("\n✅ Test complete!")


if __name__ == '__main__':
    main()
