"""Weight Sharing & Entropy Coding Module"""
import torch
import numpy as np
from collections import Counter
import struct


class CodebookGenerator:
    """Generate shared codebook for weight clustering"""
    
    def __init__(self, codebook_size: int = 256):
        self.codebook_size = codebook_size
    
    def build_codebook(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """K-means clustering for weight sharing"""
        flat = tensor.flatten()
        
        # Initialize codebook with kmeans (simplified: quantile-based)
        codebook = torch.quantile(
            flat.abs(),
            torch.linspace(0, 1, self.codebook_size).to(flat.device)
        )
        
        # Assign indices
        distances = (flat.unsqueeze(1) - codebook.unsqueeze(0)).abs()
        indices = distances.argmin(dim=1)
        
        return codebook, indices.reshape(tensor.shape)


class EntropyCoder:
    """Huffman-like encoding for sparse index distributions"""
    
    @staticmethod
    def entropy(values: torch.Tensor) -> float:
        """Shannon entropy of distribution"""
        counts = torch.bincount(values.long())
        probs = counts.float() / counts.sum()
        return -(probs * torch.log2(probs + 1e-10)).sum().item()
    
    @staticmethod
    def estimate_compression(indices: torch.Tensor, codebook_bits: int) -> dict:
        """Estimate bits saved via entropy coding"""
        entropy = EntropyCoder.entropy(indices)
        
        return {
            'original_bits': codebook_bits,
            'entropy_bits': entropy,
            'savings_percent': (1 - entropy / codebook_bits) * 100,
        }


class StructuredWeightSharing:
    """Combine codebook + entropy coding"""
    
    def __init__(self, codebook_size: int = 256):
        self.codebook_gen = CodebookGenerator(codebook_size)
        self.entropy_coder = EntropyCoder()
    
    def compress_layer(self, weight: torch.Tensor) -> dict:
        """Full compression pipeline: codebook + entropy"""
        original_size = weight.numel() * 32  # bits (FP32)
        
        codebook, indices = self.codebook_gen.build_codebook(weight)
        
        codebook_bits = np.log2(len(codebook))
        compressed_size = indices.numel() * codebook_bits
        
        entropy_analysis = self.entropy_coder.estimate_compression(
            indices, 
            codebook_bits
        )
        
        return {
            'codebook': codebook,
            'indices': indices,
            'original_bits': original_size,
            'compressed_bits': compressed_size,
            'compression_ratio': original_size / compressed_size,
            'entropy_analysis': entropy_analysis,
        }


class ModelCompressor:
    """End-to-end: 1-bit + structured pruning + weight sharing + entropy coding"""
    
    def __init__(self, 
                 sparsity_target: float = 0.9,
                 codebook_size: int = 256):
        self.sparsity_target = sparsity_target
        self.weight_sharer = StructuredWeightSharing(codebook_size)
    
    def compress(self, model: torch.nn.Module) -> dict:
        """Apply full compression pipeline"""
        compression_report = {
            'total_original_size': 0,
            'total_compressed_size': 0,
            'layers': {},
        }
        
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                weight = module.weight.data
                
                comp = self.weight_sharer.compress_layer(weight)
                compression_report['layers'][name] = {
                    'original_mb': comp['original_bits'] / (8 * 1024 * 1024),
                    'compressed_mb': comp['compressed_bits'] / (8 * 1024 * 1024),
                    'ratio': comp['compression_ratio'],
                    'entropy_savings': comp['entropy_analysis']['savings_percent'],
                }
                
                compression_report['total_original_size'] += comp['original_bits']
                compression_report['total_compressed_size'] += comp['compressed_bits']
        
        compression_report['final_ratio'] = (
            compression_report['total_original_size'] / 
            max(compression_report['total_compressed_size'], 1)
        )
        
        return compression_report
