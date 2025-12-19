"""
Visualization utilities for training results and model analysis.

This module provides functions to plot training curves, compare models,
and visualize phase preservation in complex-valued activations.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import os


def plot_training_curves(results, output_dir):
    """
    Plot training curves comparing baseline and complex models.
    
    Args:
        results: Dictionary containing training results for both models
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Extract data
    baseline_history = results.get('baseline', {}).get('history', {})
    complex_history = results.get('complex', {}).get('history', {})
    
    epochs = range(1, len(baseline_history.get('train_loss', [])) + 1) if baseline_history else \
             range(1, len(complex_history.get('train_loss', [])) + 1) if complex_history else []
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    if baseline_history:
        ax.plot(epochs, baseline_history['train_loss'], 'b-o', label='Baseline', linewidth=2, markersize=4)
    if complex_history:
        ax.plot(epochs, complex_history['train_loss'], 'r-s', label='Complex', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax = axes[0, 1]
    if baseline_history:
        ax.plot(epochs, baseline_history['val_loss'], 'b-o', label='Baseline', linewidth=2, markersize=4)
    if complex_history:
        ax.plot(epochs, complex_history['val_loss'], 'r-s', label='Complex', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Loss', fontsize=12)
    ax.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Validation Accuracy
    ax = axes[1, 0]
    if baseline_history:
        ax.plot(epochs, baseline_history['val_accuracy'], 'b-o', label='Baseline', linewidth=2, markersize=4)
    if complex_history:
        ax.plot(epochs, complex_history['val_accuracy'], 'r-s', label='Complex', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Accuracy', fontsize=12)
    ax.set_title('Validation Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Learning Rate Schedule
    ax = axes[1, 1]
    # Ensure both models' learning rates are plotted
    if baseline_history and 'learning_rates' in baseline_history and len(baseline_history['learning_rates']) > 0:
        baseline_lr = baseline_history['learning_rates']
        # Use appropriate epochs for baseline (in case lengths differ)
        baseline_epochs = range(1, len(baseline_lr) + 1)
        ax.plot(baseline_epochs, baseline_lr, 'b-o', label='Baseline', linewidth=2, markersize=4)
    if complex_history and 'learning_rates' in complex_history and len(complex_history['learning_rates']) > 0:
        complex_lr = complex_history['learning_rates']
        # Use appropriate epochs for complex (in case lengths differ)
        complex_epochs = range(1, len(complex_lr) + 1)
        ax.plot(complex_epochs, complex_lr, 'r-s', label='Complex', linewidth=2, markersize=4)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_curves.png'), dpi=300, bbox_inches='tight')
    print(f"Saved training curves to {os.path.join(output_dir, 'training_curves.png')}")
    plt.close()


def plot_phase_preservation(model, dataloader, device, output_dir, num_samples=5):
    """
    Visualize phase preservation in complex-valued activations.
    
    This function extracts activations from the complex model and visualizes
    how phase information is preserved through the network.
    
    Args:
        model: Complex transformer model
        dataloader: DataLoader for extracting activations
        device: Device to run on
        output_dir: Directory to save plots
        num_samples: Number of samples to visualize
    """
    model.eval()
    
    # Hook to capture activations
    activations = []
    
    def hook_fn(module, input, output):
        if isinstance(output, tuple) and len(output) == 2:
            # Complex FFN output
            real, imag = output
            magnitude = torch.sqrt(real**2 + imag**2 + 1e-8)
            phase = torch.atan2(imag, real)
            activations.append({
                'magnitude': magnitude.detach().cpu().numpy(),
                'phase': phase.detach().cpu().numpy(),
                'real': real.detach().cpu().numpy(),
                'imag': imag.detach().cpu().numpy()
            })
    
    # Register hooks on ComplexFFN modules
    hooks = []
    for module in model.modules():
        if hasattr(module, '__class__') and 'ComplexFFN' in module.__class__.__name__:
            hooks.append(module.register_forward_hook(hook_fn))
    
    # Forward pass on a few samples
    sample_count = 0
    with torch.no_grad():
        for input_seq, target_seq in dataloader:
            if sample_count >= num_samples:
                break
            input_seq = input_seq.to(device)
            _ = model(input_seq)
            sample_count += 1
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    if not activations:
        print("No complex activations found to visualize.")
        return
    
    # Plot phase and magnitude distributions
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Get first activation for visualization
    act = activations[0]
    mag = act['magnitude'].flatten()
    phase = act['phase'].flatten()
    
    # Plot 1: Magnitude distribution
    ax = axes[0, 0]
    ax.hist(mag, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax.set_xlabel('Magnitude', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Magnitude Distribution (modReLU Output)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Phase distribution
    ax = axes[0, 1]
    ax.hist(phase, bins=50, alpha=0.7, color='red', edgecolor='black')
    ax.set_xlabel('Phase (radians)', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Phase Distribution (modReLU Output)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Complex plane visualization (scatter)
    ax = axes[1, 0]
    # Sample a subset for visualization
    sample_idx = np.random.choice(len(mag), min(1000, len(mag)), replace=False)
    real_sample = act['real'].flatten()[sample_idx]
    imag_sample = act['imag'].flatten()[sample_idx]
    mag_sample = mag[sample_idx]
    
    scatter = ax.scatter(real_sample, imag_sample, c=mag_sample, cmap='viridis', 
                        alpha=0.6, s=10)
    ax.set_xlabel('Real Part', fontsize=12)
    ax.set_ylabel('Imaginary Part', fontsize=12)
    ax.set_title('Complex Plane (colored by magnitude)', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color='k', linestyle='--', linewidth=0.5)
    ax.axvline(x=0, color='k', linestyle='--', linewidth=0.5)
    plt.colorbar(scatter, ax=ax, label='Magnitude')
    
    # Plot 4: Phase vs Magnitude
    ax = axes[1, 1]
    sample_idx = np.random.choice(len(mag), min(1000, len(mag)), replace=False)
    ax.scatter(phase[sample_idx], mag[sample_idx], alpha=0.5, s=10)
    ax.set_xlabel('Phase (radians)', fontsize=12)
    ax.set_ylabel('Magnitude', fontsize=12)
    ax.set_title('Phase vs Magnitude', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'phase_preservation.png'), dpi=300, bbox_inches='tight')
    print(f"Saved phase preservation plot to {os.path.join(output_dir, 'phase_preservation.png')}")
    plt.close()


def plot_model_comparison(results, output_dir):
    """
    Create a summary comparison plot of both models.
    
    Args:
        results: Dictionary containing test results
        output_dir: Directory to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    models = ['Baseline', 'Complex']
    test_losses = [
        results.get('baseline', {}).get('test_loss', 0),
        results.get('complex', {}).get('test_loss', 0)
    ]
    test_accuracies = [
        results.get('baseline', {}).get('test_accuracy', 0),
        results.get('complex', {}).get('test_accuracy', 0)
    ]
    
    # Plot 1: Test Loss
    ax = axes[0]
    bars = ax.bar(models, test_losses, color=['blue', 'red'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Test Loss', fontsize=12)
    ax.set_title('Test Loss Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, loss in zip(bars, test_losses):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{loss:.4f}', ha='center', va='bottom', fontsize=11)
    
    # Plot 2: Test Accuracy
    ax = axes[1]
    bars = ax.bar(models, test_accuracies, color=['blue', 'red'], alpha=0.7, edgecolor='black')
    ax.set_ylabel('Test Accuracy', fontsize=12)
    ax.set_title('Test Accuracy Comparison', fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, acc in zip(bars, test_accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved model comparison to {os.path.join(output_dir, 'model_comparison.png')}")
    plt.close()

