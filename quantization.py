"""1-Bit Quantization Module"""
import torch
import torch.nn as nn
from typing import Tuple


class OneBitQuantizer:
    """Extreme quantization: weights to {-1, 0, 1} with learned scaling"""
    
    def __init__(self, threshold: float = 0.1):
        """
        Args:
            threshold: Relative threshold for pruning (% of max abs value)
        """
        self.threshold = threshold
    
    def quantize_tensor(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to 1-bit with structured pruning.
        
        Returns:
            quantized: Ternary tensor {-1, 0, 1}
            scale: Learned scale factor per channel
        """
        # Per-channel statistics
        scale = tensor.abs().mean(dim=0, keepdim=True)
        scale = torch.clamp(scale, min=1e-8)
        
        # Normalize
        normalized = tensor / scale
        
        # Compute pruning threshold (adaptive)
        abs_norm = normalized.abs()
        max_val = abs_norm.max()
        prune_threshold = self.threshold * max_val
        
        # Ternary quantization
        quantized = torch.sign(normalized)
        quantized[abs_norm < prune_threshold] = 0  # Structured pruning
        
        return quantized, scale
    
    def quantize_layer(self, layer: nn.Module) -> dict:
        """Quantize a linear/conv layer"""
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            weight = layer.weight.data
            
            q_weight, scale = self.quantize_tensor(weight)
            
            return {
                'quantized': q_weight,
                'scale': scale,
                'original_shape': weight.shape,
                'sparsity': (q_weight == 0).float().mean().item()
            }
        return None
    
    def compress_statistics(self, quantized: torch.Tensor) -> dict:
        """Analyze compression from quantization"""
        original_bits = 32  # FP32
        sparse_ratio = (quantized == 0).float().mean().item()
        
        # After 1-bit + pruning: ~2 bits per weight (sign bit + sparsity pattern)
        compressed_bits = 2 * (1 - sparse_ratio)
        
        return {
            'sparsity': sparse_ratio,
            'original_bits_per_weight': original_bits,
            'compressed_bits_per_weight': compressed_bits,
            'compression_ratio': original_bits / max(compressed_bits, 0.1),
        }


class StructuredPruner:
    """Structured pruning using saliency scores"""
    
    def __init__(self, block_size: int = 8):
        self.block_size = block_size
    
    def compute_saliency(self, weight: torch.Tensor) -> torch.Tensor:
        """Compute structured saliency score per block"""
        # Reshape into blocks
        B, C = weight.shape[:2] if len(weight.shape) > 1 else (weight.shape[0], 1)
        
        # Block-level L2 norm as saliency
        if len(weight.shape) == 2:
            # Linear layer: (out, in)
            blocked = weight.reshape(B // self.block_size, self.block_size, -1)
            saliency = blocked.norm(dim=(1, 2))  # L2 per block
        else:
            # Conv layer
            saliency = weight.view(B, -1).norm(dim=1)
        
        return saliency
    
    def prune_by_saliency(self, weight: torch.Tensor, prune_ratio: float) -> torch.Tensor:
        """Remove lowest-saliency blocks"""
        saliency = self.compute_saliency(weight)
        threshold = torch.quantile(saliency, prune_ratio)
        
        # Mask: keep high-saliency blocks
        if len(weight.shape) == 2:
            B = weight.shape[0]
            mask = (saliency > threshold).repeat_interleave(self.block_size)[:B]
            return weight * mask.unsqueeze(1)
        else:
            mask = saliency > threshold
            return weight * mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)


def apply_1bit_quantization(model: nn.Module, threshold: float = 0.1) -> dict:
    """Apply 1-bit quantization to all linear layers in model"""
    quantizer = OneBitQuantizer(threshold=threshold)
    stats = {'layers': {}, 'total_sparsity': 0, 'total_compression': 0}
    
    layer_count = 0
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            result = quantizer.quantize_layer(module)
            if result:
                # Apply quantized weights
                module.weight.data = result['quantized'] * result['scale']
                
                comp_stats = quantizer.compress_statistics(result['quantized'])
                stats['layers'][name] = {
                    'sparsity': result['sparsity'],
                    'compression_ratio': comp_stats['compression_ratio'],
                }
                
                stats['total_sparsity'] += result['sparsity']
                stats['total_compression'] += comp_stats['compression_ratio']
                layer_count += 1
    
    if layer_count > 0:
        stats['avg_sparsity'] = stats['total_sparsity'] / layer_count
        stats['avg_compression_ratio'] = stats['total_compression'] / layer_count
    
    return stats
