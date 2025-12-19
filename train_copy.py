"""
Training script with random shapes for testing model architectures.

This script creates random data and tests models without requiring actual datasets.
It prints shapes at each step to understand data flow.
"""

# ============================================================================
# Imports
# ============================================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import argparse
import os
import json
from tqdm import tqdm
import time
import matplotlib.pyplot as plt
import numpy as np

# Project-specific imports
from models import BaselineTransformer, ComplexTransformer, BaselineFFN, ComplexFFN, MultiHeadAttention, TransformerBlock


class RandomDataset(Dataset):
    """Dataset that generates random token sequences."""
    
    def __init__(self, num_samples, seq_len, vocab_size):
        """
        Args:
            num_samples: Number of samples to generate
            seq_len: Sequence length
            vocab_size: Vocabulary size (max token ID)
        """
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # Generate random token IDs: input sequence
        input_seq = torch.randint(0, self.vocab_size, (self.seq_len,))
        # Target is input shifted by 1 (next token prediction)
        target_seq = torch.roll(input_seq, -1)
        # Last token wraps around, but that's fine for testing
        return input_seq, target_seq


def create_random_dataloader(num_samples, seq_len, vocab_size, batch_size):
    """Create a DataLoader with random data."""
    dataset = RandomDataset(num_samples, seq_len, vocab_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader


def train_epoch(model, dataloader, criterion, optimizer, device, model_type="baseline"):
    """
    Train the model for one epoch with shape printing.
    
    Args:
        model: The model to train
        dataloader: DataLoader containing training batches
        criterion: Loss function
        optimizer: Optimizer
        device: Device to run on
        model_type: String identifier for logging
    
    Returns:
        Average training loss for the epoch
    """
    model.train()
    total_loss = 0
    num_batches = 0
    
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Model - Shape Tracking")
    print(f"{'='*60}")
    
    for batch_idx, (input_seq, target_seq) in enumerate(tqdm(dataloader, desc=f"Training {model_type}")):
        # Move data to device
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        
        # Print input shapes
        if batch_idx == 0:
            print(f"\nBatch {batch_idx + 1}:")
            print(f"  Input sequence shape: {input_seq.shape}")
            print(f"  Target sequence shape: {target_seq.shape}")
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(input_seq)
        
        # Print logits shape
        if batch_idx == 0:
            print(f"  Logits shape (before reshape): {logits.shape}")
        
        # Reshape for cross-entropy loss
        logits = logits.view(-1, logits.size(-1))
        targets = target_seq.contiguous().view(-1)
        
        # Print reshaped shapes
        if batch_idx == 0:
            print(f"  Logits shape (after reshape): {logits.shape}")
            print(f"  Targets shape (after reshape): {targets.shape}")
        
        # Compute loss
        loss = criterion(logits, targets)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update parameters
        optimizer.step()
        
        # Accumulate loss
        total_loss += loss.item()
        num_batches += 1
        
        # Only print shapes for first batch
        if batch_idx == 0:
            print(f"  Loss: {loss.item():.4f}")
    
    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device, model_type="baseline"):
    """
    Evaluate the model with shape printing.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader containing validation/test batches
        criterion: Loss function
        device: Device to run on
        model_type: String identifier for logging
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    model.eval()
    total_loss = 0
    num_batches = 0
    correct = 0
    total_tokens = 0
    
    print(f"\n{'='*60}")
    print(f"Evaluating {model_type.upper()} Model - Shape Tracking")
    print(f"{'='*60}")
    
    with torch.no_grad():
        for batch_idx, (input_seq, target_seq) in enumerate(tqdm(dataloader, desc=f"Evaluating {model_type}")):
            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)
            
            # Print input shapes
            if batch_idx == 0:
                print(f"\nBatch {batch_idx + 1}:")
                print(f"  Input sequence shape: {input_seq.shape}")
                print(f"  Target sequence shape: {target_seq.shape}")
            
            # Forward pass
            logits = model(input_seq)
            
            # Print logits shape
            if batch_idx == 0:
                print(f"  Logits shape (before reshape): {logits.shape}")
            
            # Reshape for loss computation
            logits = logits.view(-1, logits.size(-1))
            targets = target_seq.contiguous().view(-1)
            
            # Print reshaped shapes
            if batch_idx == 0:
                print(f"  Logits shape (after reshape): {logits.shape}")
                print(f"  Targets shape (after reshape): {targets.shape}")
            
            # Compute loss
            loss = criterion(logits, targets)
            total_loss += loss.item()
            num_batches += 1
            
            # Calculate accuracy
            predictions = logits.argmax(dim=-1)
            correct += (predictions == targets).sum().item()
            total_tokens += targets.numel()
            
            # Print accuracy info
            if batch_idx == 0:
                batch_acc = (predictions == targets).sum().item() / targets.numel()
                print(f"  Loss: {loss.item():.4f}")
                print(f"  Batch accuracy: {batch_acc:.4f}")
    
    avg_loss = total_loss / num_batches
    accuracy = correct / total_tokens if total_tokens > 0 else 0.0
    
    return avg_loss, accuracy


def test_model_components(config, device):
    """Test individual model components with random inputs and print shapes."""
    print(f"\n{'='*60}")
    print("Testing Model Components")
    print(f"{'='*60}")
    
    d_model = config['d_model']
    n_heads = config['n_heads']
    seq_len = config['max_length']
    batch_size = 4
    
    # Test MultiHeadAttention
    print("\n1. Testing MultiHeadAttention:")
    print(f"   Input shape: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
    attention = MultiHeadAttention(d_model, n_heads).to(device)
    x_attn = torch.randn(batch_size, seq_len, d_model).to(device)
    out_attn = attention(x_attn)
    print(f"   Output shape: {out_attn.shape}")
    
    # Test BaselineFFN
    print("\n2. Testing BaselineFFN:")
    print(f"   Input shape: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
    baseline_ffn = BaselineFFN(d_model).to(device)
    x_baseline = torch.randn(batch_size, seq_len, d_model).to(device)
    out_baseline = baseline_ffn(x_baseline)
    print(f"   Output shape: {out_baseline.shape}")
    
    # Test ComplexFFN
    print("\n3. Testing ComplexFFN:")
    d_half = d_model // 2
    print(f"   Input shape: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
    print(f"   Split into: real={d_half}, imag={d_half}")
    complex_ffn = ComplexFFN(d_half).to(device)
    x_complex = torch.randn(batch_size, seq_len, d_model).to(device)
    # ComplexFFN expects full d_model input and splits internally
    out_complex = complex_ffn(x_complex)
    print(f"   Output shape: {out_complex.shape}")
    
    # Test TransformerBlock (Baseline)
    print("\n4. Testing TransformerBlock (Baseline):")
    print(f"   Input shape: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
    block_baseline = TransformerBlock(d_model, n_heads, use_complex=False).to(device)
    x_block = torch.randn(batch_size, seq_len, d_model).to(device)
    out_block = block_baseline(x_block)
    print(f"   Output shape: {out_block.shape}")
    
    # Test TransformerBlock (Complex)
    print("\n5. Testing TransformerBlock (Complex):")
    print(f"   Input shape: (batch={batch_size}, seq_len={seq_len}, d_model={d_model})")
    block_complex = TransformerBlock(d_model, n_heads, use_complex=True).to(device)
    x_block = torch.randn(batch_size, seq_len, d_model).to(device)
    out_block = block_complex(x_block)
    print(f"   Output shape: {out_block.shape}")


def train_model(model, train_loader, val_loader, model_type, config, device):
    """
    Complete training pipeline for a single model with shape tracking.
    
    Args:
        model: Model to train
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        model_type: String identifier ("baseline" or "complex")
        config: Dictionary containing training hyperparameters
        device: Device to run on
    
    Returns:
        Tuple of (trained_model, training_history_dict)
    """
    print(f"\n{'='*60}")
    print(f"Training {model_type.upper()} Model")
    print(f"{'='*60}")
    
    # Print model architecture info
    print(f"\nModel Configuration:")
    print(f"  d_model: {config['d_model']}")
    print(f"  n_heads: {config['n_heads']}")
    print(f"  n_layers: {config['n_layers']}")
    print(f"  vocab_size: {config['vocab_size']}")
    print(f"  max_length: {config['max_length']}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Parameters:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    
    # Setup: Loss function, optimizer, and scheduler
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config['learning_rate'], 
        weight_decay=config['weight_decay']
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    
    # Initialize tracking variables
    history = {
        'train_loss': [],
        'val_loss': [],
        'val_accuracy': [],
        'learning_rates': []
    }
    
    best_val_loss = float('inf')
    best_model_state = None
    
    # Training loop
    for epoch in range(config['epochs']):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config['epochs']}")
        print(f"{'='*60}")
        
        # Train for one epoch
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, model_type)
        
        # Evaluate on validation set
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, model_type)
        
        # Update learning rate
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record metrics
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['learning_rates'].append(current_lr)
        
        # Print progress
        print(f"\nEpoch {epoch + 1} Summary:")
        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss: {val_loss:.4f}")
        print(f"  Val Acc: {val_acc:.4f}")
        print(f"  Learning Rate: {current_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
    
    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history


def gaussian_angle_transform(x, sigma=1.0):
    """
    Apply e^(Gaussian of angle) transformation to complex tensor.
    
    For a complex number z = r * e^(i*θ), this function:
    1. Extracts the angle (phase) θ
    2. Applies Gaussian: e^(-θ² / (2*σ²))
    3. Returns the transformed value
    
    Args:
        x: Complex tensor (any shape)
        sigma: Standard deviation for Gaussian (default: 1.0)
    
    Returns:
        Tensor with same shape as x, containing e^(-angle² / (2*σ²))
    """
    # Compute the angle (phase) of the complex number
    angle = torch.angle(x)
    
    # Apply Gaussian: e^(-angle² / (2*σ²))
    gaussian_angle = torch.exp(-angle**2 / (2 * sigma**2))
    
    return gaussian_angle


def plot_gaussian_angle(x, sigma=1.0, save_path=None, title="Gaussian of Angle"):
    """
    Plot the Gaussian transformation of angles for a complex tensor.
    
    Creates multiple visualizations:
    1. Histogram of original angles
    2. Histogram of Gaussian-transformed angles
    3. Scatter plot: angle vs Gaussian(angle)
    4. 2D visualization of complex plane with color-coded Gaussian values
    
    Args:
        x: Complex tensor (will be flattened for plotting)
        sigma: Standard deviation for Gaussian (default: 1.0)
        save_path: Optional path to save the plot
        title: Title for the plot
    """
    # Convert to numpy for plotting (flatten the tensor)
    if isinstance(x, torch.Tensor):
        x_np = x.detach().cpu().numpy().flatten()
    else:
        x_np = np.array(x).flatten()
    
    # Compute angles and Gaussian transformation
    angles = np.angle(x_np)
    gaussian_values = np.exp(-angles**2 / (2 * sigma**2))
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    # 1. Histogram of original angles
    ax1 = axes[0, 0]
    ax1.hist(angles, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax1.set_xlabel('Angle (radians)', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Distribution of Angles', fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.axvline(0, color='red', linestyle='--', alpha=0.5, label='Zero angle')
    ax1.legend()
    
    # 2. Histogram of Gaussian-transformed values
    ax2 = axes[0, 1]
    ax2.hist(gaussian_values, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax2.set_xlabel('e^(-angle² / (2σ²))', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title(f'Distribution of Gaussian Values (σ={sigma})', fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # 3. Scatter plot: angle vs Gaussian(angle)
    ax3 = axes[1, 0]
    scatter = ax3.scatter(angles, gaussian_values, alpha=0.5, s=10, c=gaussian_values, 
                         cmap='viridis', edgecolors='none')
    ax3.set_xlabel('Angle (radians)', fontsize=12)
    ax3.set_ylabel('e^(-angle² / (2σ²))', fontsize=12)
    ax3.set_title('Angle vs Gaussian Transformation', fontsize=12)
    ax3.grid(True, alpha=0.3)
    
    # Overlay theoretical Gaussian curve
    angle_range = np.linspace(angles.min(), angles.max(), 200)
    gaussian_curve = np.exp(-angle_range**2 / (2 * sigma**2))
    ax3.plot(angle_range, gaussian_curve, 'r-', linewidth=2, label=f'Gaussian curve (σ={sigma})')
    ax3.legend()
    plt.colorbar(scatter, ax=ax3, label='Gaussian Value')
    
    # 4. Complex plane visualization
    ax4 = axes[1, 1]
    real_parts = np.real(x_np)
    imag_parts = np.imag(x_np)
    scatter2 = ax4.scatter(real_parts, imag_parts, c=gaussian_values, cmap='viridis', 
                         alpha=0.6, s=20, edgecolors='none')
    ax4.set_xlabel('Real Part', fontsize=12)
    ax4.set_ylabel('Imaginary Part', fontsize=12)
    ax4.set_title('Complex Plane (colored by Gaussian value)', fontsize=12)
    ax4.grid(True, alpha=0.3)
    ax4.set_aspect('equal', adjustable='box')
    plt.colorbar(scatter2, ax=ax4, label='e^(-angle² / (2σ²))')
    
    # Add circle to show unit circle
    theta_circle = np.linspace(0, 2*np.pi, 100)
    circle_real = np.cos(theta_circle)
    circle_imag = np.sin(theta_circle)
    ax4.plot(circle_real, circle_imag, 'k--', alpha=0.3, linewidth=1, label='Unit circle')
    ax4.legend()
    
    plt.tight_layout()
    
    # Save if path provided
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    return fig


def test_gaussian_angle_plot():
    """Test function to demonstrate Gaussian angle transformation and plotting."""
    print("\n" + "="*60)
    print("Testing Gaussian Angle Transformation")
    print("="*60)
    
    # Create random complex tensor
    batch_size = 4
    seq_len = 32
    d_model = 128
    
    # Generate random complex numbers
    real_part = torch.randn(batch_size, seq_len, d_model)
    imag_part = torch.randn(batch_size, seq_len, d_model)
    x_complex = torch.complex(real_part, imag_part)
    
    print(f"\nInput complex tensor shape: {x_complex.shape}")
    print(f"Input dtype: {x_complex.dtype}")
    
    # Compute angles
    angles = torch.angle(x_complex)
    print(f"Angles shape: {angles.shape}")
    print(f"Angle range: [{angles.min():.4f}, {angles.max():.4f}]")
    
    # Apply Gaussian transformation with different sigma values
    sigmas = [0.5, 1.0, 2.0]
    
    for sigma in sigmas:
        gaussian_result = gaussian_angle_transform(x_complex, sigma=sigma)
        print(f"\nSigma = {sigma}:")
        print(f"  Gaussian values shape: {gaussian_result.shape}")
        print(f"  Gaussian values range: [{gaussian_result.min():.4f}, {gaussian_result.max():.4f}]")
        print(f"  Mean: {gaussian_result.mean():.4f}")
        print(f"  Std: {gaussian_result.std():.4f}")
        
        # Plot for sigma=1.0
        if sigma == 1.0:
            plot_gaussian_angle(x_complex, sigma=sigma, 
                              save_path=os.path.join('outputs', 'gaussian_angle_plot.png'),
                              title=f'Gaussian Angle Transformation (σ={sigma})')
            plt.show()


def main():
    """
    Main training function with random data generation.
    """
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Train Complex-Valued Activation Transformer (Random Data)')
    
    # Dataset arguments (for random data generation)
    parser.add_argument('--num_train_samples', type=int, default=100, help='Number of training samples')
    parser.add_argument('--num_val_samples', type=int, default=20, help='Number of validation samples')
    parser.add_argument('--num_test_samples', type=int, default=20, help='Number of test samples')
    parser.add_argument('--vocab_size', type=int, default=1000, help='Vocabulary size')
    
    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--max_length', type=int, default=32, help='Max sequence length')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    
    # Model architecture arguments
    parser.add_argument('--d_model', type=int, default=128, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=2, help='Number of transformer layers')
    
    # System arguments
    parser.add_argument('--device', type=str, default='auto', help='Device (auto, cpu, cuda, mps)')
    parser.add_argument('--output_dir', type=str, default='./outputs', help='Output directory')
    
    # Model selection
    parser.add_argument('--skip_baseline', action='store_true', help='Skip baseline model training')
    parser.add_argument('--skip_complex', action='store_true', help='Skip complex model training')
    parser.add_argument('--test_components', action='store_true', help='Test individual components')
    parser.add_argument('--plot_gaussian_angle', action='store_true', help='Plot Gaussian angle transformation')
    parser.add_argument('--sigma', type=float, default=1.0, help='Sigma for Gaussian angle transformation')
    
    args = parser.parse_args()
    
    # Device selection
    if args.device == 'auto':
        if torch.backends.mps.is_available():
            device = torch.device('mps')
        elif torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    print(f"{'='*60}")
    print("Random Shape Training Script")
    print(f"{'='*60}")
    print(f"Using device: {device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Sequence length: {args.max_length}")
    print(f"Vocabulary size: {args.vocab_size}")
    print(f"Model dimension: {args.d_model}")
    print(f"Number of heads: {args.n_heads}")
    print(f"Number of layers: {args.n_layers}")
    
    # Setup output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Plot Gaussian angle transformation if requested
    if args.plot_gaussian_angle:
        test_gaussian_angle_plot()
        return
    
    # Create random data loaders
    print(f"\n{'='*60}")
    print("Creating Random Data Loaders")
    print(f"{'='*60}")
    
    train_loader = create_random_dataloader(
        args.num_train_samples, args.max_length, args.vocab_size, args.batch_size
    )
    val_loader = create_random_dataloader(
        args.num_val_samples, args.max_length, args.vocab_size, args.batch_size
    )
    test_loader = create_random_dataloader(
        args.num_test_samples, args.max_length, args.vocab_size, args.batch_size
    )
    
    # Print data loader info
    print(f"\nData Loader Info:")
    sample_batch = next(iter(train_loader))
    input_seq, target_seq = sample_batch
    print(f"  Training batch - Input shape: {input_seq.shape}, Target shape: {target_seq.shape}")
    print(f"  Number of training batches: {len(train_loader)}")
    print(f"  Number of validation batches: {len(val_loader)}")
    print(f"  Number of test batches: {len(test_loader)}")
    
    # Create training configuration
    config = {
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'vocab_size': args.vocab_size,
        'max_length': args.max_length
    }
    
    # Save configuration
    with open(os.path.join(args.output_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Test individual components if requested
    if args.test_components:
        test_model_components(config, device)
    
    # Initialize results dictionary
    results = {}
    complex_model = None
    
    # Train Baseline Model
    if not args.skip_baseline:
        print(f"\n{'='*60}")
        print("Initializing Baseline Model")
        print(f"{'='*60}")
        
        baseline_model = BaselineTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            max_seq_len=args.max_length
        ).to(device)
        
        # Test forward pass with random input
        print("\nTesting Baseline Model Forward Pass:")
        test_input = torch.randint(0, args.vocab_size, (args.batch_size, args.max_length)).to(device)
        print(f"  Input shape: {test_input.shape}")
        with torch.no_grad():
            test_output = baseline_model(test_input)
        print(f"  Output shape: {test_output.shape}")
        
        # Train the model
        baseline_model, baseline_history = train_model(
            baseline_model, train_loader, val_loader, "baseline", config, device
        )
        
        # Evaluate on test set
        test_loss, test_acc = evaluate(
            baseline_model, test_loader, 
            nn.CrossEntropyLoss(ignore_index=-100), device, "baseline"
        )
        
        results['baseline'] = {
            'history': baseline_history,
            'test_loss': test_loss,
            'test_accuracy': test_acc
        }
        
        print(f"\n{'='*60}")
        print("Baseline Model Results")
        print(f"{'='*60}")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
    
    # Train Complex Model
    if not args.skip_complex:
        print(f"\n{'='*60}")
        print("Initializing Complex Model")
        print(f"{'='*60}")
        
        complex_model = ComplexTransformer(
            vocab_size=args.vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            max_seq_len=args.max_length
        ).to(device)
        
        # Test forward pass with random input
        print("\nTesting Complex Model Forward Pass:")
        test_input = torch.randint(0, args.vocab_size, (args.batch_size, args.max_length)).to(device)
        print(f"  Input shape: {test_input.shape}")
        with torch.no_grad():
            test_output = complex_model(test_input)
        print(f"  Output shape: {test_output.shape}")
        
        # Train the model
        complex_model, complex_history = train_model(
            complex_model, train_loader, val_loader, "complex", config, device
        )
        
        # Evaluate on test set
        test_loss, test_acc = evaluate(
            complex_model, test_loader,
            nn.CrossEntropyLoss(ignore_index=-100), device, "complex"
        )
        
        results['complex'] = {
            'history': complex_history,
            'test_loss': test_loss,
            'test_accuracy': test_acc
        }
        
        print(f"\n{'='*60}")
        print("Complex Model Results")
        print(f"{'='*60}")
        print(f"Test Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
    
    # Save results
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json_results = {}
        for model_type, data in results.items():
            json_results[model_type] = {
                'test_loss': data['test_loss'],
                'test_accuracy': data['test_accuracy'],
                'history': {
                    'train_loss': data['history']['train_loss'],
                    'val_loss': data['history']['val_loss'],
                    'val_accuracy': data['history']['val_accuracy'],
                    'learning_rates': data['history']['learning_rates']
                }
            }
        json.dump(json_results, f, indent=2)
    
    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Results saved to {args.output_dir}")


if __name__ == '__main__':
    import warnings
    warnings.filterwarnings('ignore', category=RuntimeWarning, module='multiprocess')
    
    try:
        main()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.")
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback
        traceback.print_exc()
        raise

