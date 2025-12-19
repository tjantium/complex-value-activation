"""
Test suite for complex-valued activation transformer models.

Run with: python -m pytest test_models.py -v
"""

import torch
import pytest
import numpy as np

from models import (
    modReLU, ComplexFFN, BaselineFFN,
    BaselineTransformer, ComplexTransformer
)


def test_modrelu_basic():
    """Test modReLU activation function."""
    modrelu = modReLU(bias_init=-0.1)
    
    # Test with simple inputs
    real = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    imag = torch.tensor([[0.5, 1.0], [1.5, 2.0]])
    
    out_real, out_imag = modrelu(real, imag)
    
    # Check output shapes
    assert out_real.shape == real.shape
    assert out_imag.shape == imag.shape
    
    # Check that phase is preserved (magnitude might change, but phase should be same)
    input_phase = torch.atan2(imag, real)
    output_phase = torch.atan2(out_imag, out_real)
    
    # Phase should be approximately preserved (within numerical precision)
    phase_diff = torch.abs(input_phase - output_phase)
    # Allow for small numerical errors
    assert torch.all(phase_diff < 0.01) or torch.all(phase_diff > (2 * np.pi - 0.01))


def test_modrelu_zero_magnitude():
    """Test modReLU with zero magnitude input."""
    modrelu = modReLU(bias_init=-0.1)
    
    real = torch.tensor([[0.0, 0.0]])
    imag = torch.tensor([[0.0, 0.0]])
    
    out_real, out_imag = modrelu(real, imag)
    
    # Should output zeros
    assert torch.allclose(out_real, torch.zeros_like(out_real))
    assert torch.allclose(out_imag, torch.zeros_like(out_imag))


def test_complex_ffn_shape():
    """Test ComplexFFN output shapes."""
    d_model = 64
    batch_size = 4
    seq_len = 10
    
    ffn = ComplexFFN(d_model)
    
    real = torch.randn(batch_size, seq_len, d_model)
    imag = torch.randn(batch_size, seq_len, d_model)
    
    out_real, out_imag = ffn(real, imag)
    
    assert out_real.shape == (batch_size, seq_len, d_model)
    assert out_imag.shape == (batch_size, seq_len, d_model)


def test_baseline_ffn_shape():
    """Test BaselineFFN output shapes."""
    d_model = 64
    batch_size = 4
    seq_len = 10
    
    ffn = BaselineFFN(d_model)
    
    x = torch.randn(batch_size, seq_len, d_model)
    out = ffn(x)
    
    assert out.shape == (batch_size, seq_len, d_model)


def test_baseline_transformer_forward():
    """Test baseline transformer forward pass."""
    vocab_size = 1000
    d_model = 128
    batch_size = 2
    seq_len = 20
    
    model = BaselineTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2
    )
    
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits = model(x)
    
    assert logits.shape == (batch_size, seq_len, vocab_size)


def test_complex_transformer_forward():
    """Test complex transformer forward pass."""
    vocab_size = 1000
    d_model = 128
    batch_size = 2
    seq_len = 20
    
    model = ComplexTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2
    )
    
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    logits = model(x)
    
    assert logits.shape == (batch_size, seq_len, vocab_size)


def test_model_parameter_count():
    """Compare parameter counts between models."""
    vocab_size = 1000
    d_model = 128
    
    baseline = BaselineTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2
    )
    
    complex_model = ComplexTransformer(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=4,
        n_layers=2
    )
    
    baseline_params = sum(p.numel() for p in baseline.parameters())
    complex_params = sum(p.numel() for p in complex_model.parameters())
    
    # Complex model should have more parameters (due to separate real/imag layers)
    assert complex_params > baseline_params
    
    print(f"Baseline params: {baseline_params:,}")
    print(f"Complex params: {complex_params:,}")


def test_gradient_flow():
    """Test that gradients flow through complex operations."""
    d_model = 32
    ffn = ComplexFFN(d_model)
    
    real = torch.randn(2, 5, d_model, requires_grad=True)
    imag = torch.randn(2, 5, d_model, requires_grad=True)
    
    out_real, out_imag = ffn(real, imag)
    loss = out_real.sum() + out_imag.sum()
    loss.backward()
    
    # Check gradients exist
    assert real.grad is not None
    assert imag.grad is not None
    assert not torch.allclose(real.grad, torch.zeros_like(real.grad))
    assert not torch.allclose(imag.grad, torch.zeros_like(imag.grad))


def test_modrelu_gradient():
    """Test gradients through modReLU."""
    modrelu = modReLU()
    
    real = torch.randn(2, 3, requires_grad=True)
    imag = torch.randn(2, 3, requires_grad=True)
    
    out_real, out_imag = modrelu(real, imag)
    loss = (out_real**2 + out_imag**2).sum()
    loss.backward()
    
    assert real.grad is not None
    assert imag.grad is not None


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v'])

