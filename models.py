"""
Complex-Valued Activation Transformer Models

This module implements both baseline (standard) and complex-valued transformer models
for comparison. The complex model uses modReLU activation which preserves phase information.
"""

# ============================================================================
# Imports
# ============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class modReLU(nn.Module):
    """
    modReLU (modified ReLU) activation function for complex numbers.
    
    This is the key innovation: it preserves phase information while applying
    a ReLU-like nonlinearity to the magnitude. Standard ReLU would destroy
    phase information, but modReLU maintains it.
    
    Formula: modReLU(z) = ReLU(|z| + b) * e^(iθ)
    
    Where:
        - z = real + i*imag is the complex number
        - |z| is the magnitude (absolute value)
        - θ is the phase (angle)
        - b is a learnable bias (typically negative, e.g., -0.1)
    
    Args:
        bias_init: Initial value for learnable bias (typically negative)
    """
    def __init__(self, bias_init=-0.1):
        super().__init__()
        # Learnable bias parameter
        # Negative bias allows some small-magnitude values to pass through
        self.bias = nn.Parameter(torch.tensor(bias_init))

    def forward(self, real, imag):
        """
        Apply modReLU activation to complex numbers.
        
        Args:
            real: Real part of complex numbers (tensor)
            imag: Imaginary part of complex numbers (tensor)
        
        Returns:
            Tuple of (activated_real, activated_imag)
        """
        # Compute magnitude: |z| = sqrt(real^2 + imag^2)
        # Add small epsilon (1e-8) to prevent division by zero
        magnitude = torch.sqrt(real**2 + imag**2 + 1e-8)
        
        # Compute phase: θ = atan2(imag, real)
        # atan2 gives the angle in the complex plane
        phase = torch.atan2(imag, real)
        
        # Apply ReLU to magnitude: ReLU(|z| + bias)
        # This is the nonlinearity applied to magnitude only
        activated = F.relu(magnitude + self.bias)
        
        # Preserve phase: multiply activated magnitude by e^(iθ)
        # e^(iθ) = cos(θ) + i*sin(θ)
        # So: activated * e^(iθ) = activated * (cos(θ) + i*sin(θ))
        return activated * torch.cos(phase), activated * torch.sin(phase)


class ComplexFFN(nn.Module):
    """
    Complex-valued Feed-Forward Network.
    
    This implements a two-layer feed-forward network with complex-valued operations.
    Instead of standard real-valued matrix multiplication, we approximate complex
    matrix multiplication using separate real and imaginary weight matrices.
    
    Architecture: Linear -> modReLU -> Linear
    (similar to standard FFN: Linear -> GELU -> Linear)
    
    Args:
        d_model: Model dimension (for real part only; total dimension is 2*d_model
                 when real and imag are concatenated)
    """
    def __init__(self, d_model):
        super().__init__()
        # First layer: expand from d_model to d_model * 4
        # We need separate weights for real and imaginary parts
        d_half = d_model // 2
        self.linear1_real = nn.Linear(d_half, d_half * n_heads)  # Real part weights
        self.linear1_imag = nn.Linear(d_half, d_half * n_heads)    # Imaginary part weights
        
        # # Second layer: contract from d_model * 4 back to d_model
        # self.linear2_real = nn.Linear(d_model * 4, d_model)
        # self.linear2_imag = nn.Linear(d_model * 4, d_model)
        self.linear2 = nn.Linear(d_model * n_heads, d_model)
        # Complex activation function
        # self.modrelu = modReLU()
        self.activation = nn.GELU()


    def forward(self, x):
        """
        Forward pass through complex feed-forward network.
        
        Implements complex matrix multiplication:
        (W_real + i*W_imag) * (x_real + i*x_imag) = 
            (W_real*x_real - W_imag*x_imag) + i*(W_real*x_imag + W_imag*x_real)
        
        Args:
            real: Real part of input (batch_size, seq_len, d_model)
            imag: Imaginary part of input (batch_size, seq_len, d_model)
        
        Returns:
            Tuple of (output_real, output_imag)
        """
        # imag = x.imag
        # real = x.real
        d_half = x.shape[-1] // 2
        print(f"x.shape: {x.shape}")
        real = x[..., :d_half]      # First half = real part
        imag = x[..., d_half:]  
        # ====================================================================
        # First complex linear transformation
        # ====================================================================
        # Complex multiplication: (W_real + i*W_imag) * (x_real + i*x_imag)
        # Real part: W_real*x_real - W_imag*x_imag
        out_real = self.linear1_real(real) - self.linear1_imag(imag)
        
        # Imaginary part: W_real*x_imag + W_imag*x_real
        out_imag = self.linear1_real(imag) + self.linear1_imag(real)

        # ====================================================================
        # Apply complex activation (modReLU)
        # ====================================================================
        # # This preserves phase while applying ReLU to magnitude
        # out_real, out_imag = self.modrelu(out_real, out_imag)

        # conact the real and imag part
        out = torch.cat([out_real, out_imag], dim=-1) # dim is back to normal size
    
        # just the gelu of the out
        out = self.activation(out)

        # apply the out to the linear2
        out = self.linear2(out)

        return out


class BaselineFFN(nn.Module):
    """
    Standard real-valued Feed-Forward Network with GELU activation.
    
    This is the baseline FFN used in standard transformers (e.g., GPT, BERT).
    It uses real-valued operations and GELU activation, which does NOT preserve
    phase information (since there's no phase in real numbers).
    
    Architecture: Linear -> GELU -> Linear
    
    Args:
        d_model: Model dimension
    """
    def __init__(self, d_model):
        super().__init__()
        # First layer: expand dimension (standard transformer pattern)
        self.linear1 = nn.Linear(d_model, d_model * 4)
        
        # Second layer: contract back to original dimension
        self.linear2 = nn.Linear(d_model * 4, d_model)
        
        # GELU activation: Gaussian Error Linear Unit
        # Commonly used in transformers (GPT, BERT, etc.)
        self.activation = nn.GELU()

    def forward(self, x):
        """
        Forward pass through baseline feed-forward network.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
        
        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        # Expand dimension
        x = self.linear1(x)
        
        # Apply nonlinearity (GELU)
        x = self.activation(x)
        
        # Contract back to original dimension
        x = self.linear2(x)
        
        return x


class MultiHeadAttention(nn.Module):
    """
    Standard multi-head self-attention mechanism.
    
    This implements the scaled dot-product attention from "Attention Is All You Need".
    Both baseline and complex models use the same attention mechanism (real-valued).
    The complex operations only appear in the feed-forward layers.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads (must divide d_model evenly)
    """
    def __init__(self, d_model, n_heads):
        super().__init__()
        # Ensure d_model is divisible by n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads  # Dimension per head

        # Linear projections for Query, Key, Value, and Output
        self.W_q = nn.Linear(d_model, d_model)  # Query projection
        self.W_k = nn.Linear(d_model, d_model)  # Key projection
        self.W_v = nn.Linear(d_model, d_model)  # Value projection
        self.W_o = nn.Linear(d_model, d_model)  # Output projection

    def forward(self, x, mask=None):
        """
        Forward pass through multi-head attention.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional attention mask (batch_size, seq_len, seq_len)
        
        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        batch_size, seq_len, _ = x.shape

        # ====================================================================
        # Compute Q, K, V and split into multiple heads
        # ====================================================================
        # Project input to Q, K, V, then reshape for multi-head attention
        # Shape transformation: (batch, seq_len, d_model) -> (batch, n_heads, seq_len, d_k)
        Q = self.W_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)

        # ====================================================================
        # Scaled dot-product attention
        # ====================================================================
        # Compute attention scores: Q @ K^T / sqrt(d_k)
        # Shape: (batch, n_heads, seq_len, seq_len)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask if provided (set masked positions to very negative value)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax to get attention weights
        attn_weights = F.softmax(scores, dim=-1)
        
        # Weighted sum of values
        attn_output = torch.matmul(attn_weights, V)

        # ====================================================================
        # Concatenate heads back together
        # ====================================================================
        # Reshape: (batch, n_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        attn_output = attn_output.transpose(1, 2).contiguous().view(
            batch_size, seq_len, self.d_model
        )
        
        # Final output projection
        return self.W_o(attn_output)


class TransformerBlock(nn.Module):
    """
    Transformer block: attention + feed-forward network.
    
    This is the core building block of transformers. It can use either:
    - BaselineFFN (standard, with GELU) for baseline model
    - ComplexFFN (with modReLU) for complex model
    
    Architecture: Attention -> LayerNorm -> FFN -> LayerNorm
    (with residual connections around each sub-layer)
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        use_complex: If True, use ComplexFFN; otherwise use BaselineFFN
    """
    def __init__(self, d_model, n_heads, use_complex=False):
        super().__init__()
        self.use_complex = use_complex
        
        # Multi-head self-attention (same for both models)
        self.attention = MultiHeadAttention(d_model, n_heads)
        
        # Layer normalization layers (post-norm architecture)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Choose feed-forward network based on model type
        if use_complex:
            # For complex FFN, we split the d_model dimension in half
            # First half = real part, second half = imaginary part
            # So ComplexFFN operates on d_model // 2 for each part
            self.ffn = ComplexFFN(d_model // 2)
        else:
            # Standard real-valued FFN
            self.ffn = BaselineFFN(d_model)

    def forward(self, x, mask=None):
        """
        Forward pass through transformer block.
        
        Args:
            x: Input tensor (batch_size, seq_len, d_model)
            mask: Optional attention mask
        
        Returns:
            Output tensor (batch_size, seq_len, d_model)
        """
        # ====================================================================
        # Self-attention sub-layer with residual connection
        # ====================================================================
        # Compute attention output
        attn_out = self.attention(x, mask)
        
        # Residual connection + layer normalization
        # Post-norm: norm(input + sublayer(input))
        x = self.norm1(x + attn_out)

        # ====================================================================
        # Feed-forward sub-layer with residual connection
        # ====================================================================
        if self.use_complex:
            # For complex model: split input into real and imaginary parts
            d_half = x.shape[-1] // 2
            real = x[..., :d_half]      # First half = real part
            imag = x[..., d_half:]     # Second half = imaginary part
            
            # Pass through complex FFN
            ffn_real, ffn_imag = self.ffn(real, imag)
            
            # Concatenate real and imaginary parts back together
            ffn_out = torch.cat([ffn_real, ffn_imag], dim=-1)
        else:
            # For baseline model: standard real-valued FFN
            ffn_out = self.ffn(x)
        
        # Residual connection + layer normalization
        x = self.norm2(x + ffn_out)
        
        return x


class ComplexTransformer(nn.Module):
    """
    Transformer model with complex-valued activations in feed-forward layers.
    
    This is the experimental model that uses modReLU activation in FFN layers.
    Key differences from BaselineTransformer:
    - Uses ComplexFFN instead of BaselineFFN
    - ComplexFFN preserves phase information through modReLU
    - Attention mechanism remains standard (real-valued)
    
    The model treats the embedding dimension as [real_part; imaginary_part],
    where each part has dimension d_model // 2.
    
    Args:
        vocab_size: Vocabulary size (number of unique tokens)
        d_model: Model dimension (total; will be split into real/imag parts)
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        max_seq_len: Maximum sequence length (for positional embeddings)
        dropout: Dropout rate for regularization
    """
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3, 
                 max_seq_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        
        # ====================================================================
        # Embedding layers
        # ====================================================================
        # Token embeddings: map token IDs to dense vectors
        # Output shape: (batch, seq_len, d_model)
        # The d_model dimension will be treated as [real; imag] in transformer blocks
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional embeddings: encode position information
        # Learnable positional embeddings (alternative to sinusoidal)
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        # ====================================================================
        # Transformer blocks
        # ====================================================================
        # Stack multiple transformer blocks
        # Each block uses ComplexFFN (with modReLU) instead of BaselineFFN
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, use_complex=True)
            for _ in range(n_layers)
        ])
        
        # ====================================================================
        # Final layers
        # ====================================================================
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Final layer normalization
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output head: projects to vocabulary size for next-token prediction
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        """
        Forward pass through complex transformer.
        
        Args:
            x: Input token IDs (batch_size, seq_len)
            mask: Optional attention mask
        
        Returns:
            Logits for next token prediction (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape
        device = x.device

        # ====================================================================
        # Embedding: token + position
        # ====================================================================
        # Get token embeddings
        tok_emb = self.embedding(x)  # (batch, seq_len, d_model)
        
        # Create position indices: [0, 1, 2, ..., seq_len-1]
        pos = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Get positional embeddings
        pos_emb = self.pos_embedding(pos)  # (batch, seq_len, d_model)
        
        # Combine token and position embeddings, apply dropout
        x = self.dropout(tok_emb + pos_emb)

        # ====================================================================
        # Pass through transformer blocks
        # ====================================================================
        # Each block applies attention + complex FFN
        for block in self.blocks:
            x = block(x, mask)

        # ====================================================================
        # Final output projection
        # ====================================================================
        # Final layer normalization
        x = self.ln_f(x)
        
        # Project to vocabulary size for next-token prediction
        logits = self.head(x)  # (batch, seq_len, vocab_size)
        
        return logits


class BaselineTransformer(nn.Module):
    """
    Standard transformer model with GELU activation (baseline for comparison).
    
    This is the baseline model that uses standard real-valued operations throughout.
    It serves as a control to compare against the ComplexTransformer.
    
    Architecture is identical to ComplexTransformer except:
    - Uses BaselineFFN (with GELU) instead of ComplexFFN (with modReLU)
    - All operations are real-valued (no complex number handling)
    
    Args:
        vocab_size: Vocabulary size (number of unique tokens)
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
        max_seq_len: Maximum sequence length (for positional embeddings)
        dropout: Dropout rate for regularization
    """
    def __init__(self, vocab_size, d_model=128, n_heads=4, n_layers=3,
                 max_seq_len=512, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        
        # ====================================================================
        # Embedding layers
        # ====================================================================
        # Token embeddings: map token IDs to dense vectors
        self.embedding = nn.Embedding(vocab_size, d_model)
        
        # Positional embeddings: encode position information
        self.pos_embedding = nn.Embedding(max_seq_len, d_model)
        
        # ====================================================================
        # Transformer blocks
        # ====================================================================
        # Stack multiple transformer blocks
        # Each block uses BaselineFFN (with GELU) - standard transformer
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, use_complex=False)
            for _ in range(n_layers)
        ])
        
        # ====================================================================
        # Final layers
        # ====================================================================
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Final layer normalization
        self.ln_f = nn.LayerNorm(d_model)
        
        # Output head: projects to vocabulary size for next-token prediction
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, x, mask=None):
        """
        Forward pass through baseline transformer.
        
        Args:
            x: Input token IDs (batch_size, seq_len)
            mask: Optional attention mask
        
        Returns:
            Logits for next token prediction (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = x.shape
        device = x.device

        # ====================================================================
        # Embedding: token + position
        # ====================================================================
        # Get token embeddings
        tok_emb = self.embedding(x)  # (batch, seq_len, d_model)
        
        # Create position indices: [0, 1, 2, ..., seq_len-1]
        pos = torch.arange(0, seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        
        # Get positional embeddings
        pos_emb = self.pos_embedding(pos)  # (batch, seq_len, d_model)
        
        # Combine token and position embeddings, apply dropout
        x = self.dropout(tok_emb + pos_emb)

        # ====================================================================
        # Pass through transformer blocks
        # ====================================================================
        # Each block applies attention + baseline FFN (with GELU)
        for block in self.blocks:
            x = block(x, mask)

        # ====================================================================
        # Final output projection
        # ====================================================================
        # Final layer normalization
        x = self.ln_f(x)
        
        # Project to vocabulary size for next-token prediction
        logits = self.head(x)  # (batch, seq_len, vocab_size)
        
        return logits



class ComplexFeedForward(nn.Module):
    """
    Complex-valued feed-forward network.
    
    This implements a two-layer feed-forward network with complex-valued operations.
    Instead of standard real-valued matrix multiplication, we approximate complex
    matrix multiplication using separate real and imaginary weight matrices.
    
    Architecture: Linear -> modReLU -> Linear
    (similar to standard FFN: Linear -> GELU -> Linear)
    """
    def __init__(self, d_model):
        super().__init__()
        # self.linear1_real = nn.Linear(d_model, d_model*4)
        # self.linear1_imag = nn.Linear(d_model, d_model*4)
        # self.linear2_real = nn.Linear(d_model*4, d_model)
        # self.linear2_imag = nn.Linear(d_model*4, d_model)
        # self.modrelu = modReLU()
        # Initialize 256x256 complex 2D tensor
        # Using Xavier/Glorot initialization for complex weights
        weight_real = torch.randn(256, 256) * math.sqrt(2.0 / (256 + 256))
        weight_imag = torch.randn(256, 256) * math.sqrt(2.0 / (256 + 256))
        self.weight = nn.Parameter(torch.complex(weight_real, weight_imag))

    def forward(self, x):
        w_r = self.weight.real
        w_i = self.weight.imag
        x_r = x.real
        x_i = x.imag
        out_r = torch.matmul(w_r, x_r) - torch.matmul(w_i, x_i)
        out_i = torch.matmul(w_r, x_i) + torch.matmul(w_i, x_r)
        return torch.complex(out_r, out_i)

    def activation(self, x):
        # take the magnitude of the complex number
        magnitude = torch.sqrt(x.real**2 + x.imag**2)
        # we should consider the real part and then relu
        out_r = F.relu(x.real)
        out_i = 0
        return torch.complex(out_r, out_i)
    
               