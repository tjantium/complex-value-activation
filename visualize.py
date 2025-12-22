"""
Visualization utilities for training results and model analysis.

This module provides functions to plot training curves, compare models,
visualize phase preservation in complex-valued activations, and generate
model architecture visualizations using torchview.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import os
import json
from datetime import datetime

try:
    from torchview import draw_graph
    TORCHVIEW_AVAILABLE = True
except ImportError:
    TORCHVIEW_AVAILABLE = False
    print("Warning: torchview not available. Model architecture visualization will be skipped.")


def plot_training_curves(results, output_dir):
    """
    Plot training curves comparing baseline and complex models.
    
    Includes early stopping annotations when learning rate reaches zero.
    Now supports multiple complex variants (learnable, fixed_45, hybrid).
    
    Args:
        results: Dictionary containing training results for both models
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    
    # Extract baseline data
    baseline_history = results.get('baseline', {}).get('history', {})
    
    # Extract complex variants (learnable, fixed_45, hybrid)
    complex_variants = {}
    for key in results.keys():
        if key.startswith('complex_'):
            variant_name = key.replace('complex_', '')
            complex_variants[variant_name] = results[key]
    
    # Get early stopping info for baseline
    baseline_early_stopped = baseline_history.get('early_stopped', False)
    baseline_early_epoch = baseline_history.get('early_stop_epoch')
    baseline_final_epoch = baseline_history.get('final_epoch', len(baseline_history.get('train_loss', [])))
    baseline_planned = baseline_history.get('planned_epochs', baseline_final_epoch)
    
    # Get early stopping info for complex variants
    complex_early_stopped = any(
        v.get('history', {}).get('early_stopped', False) 
        for v in complex_variants.values()
    )
    
    # Determine max epochs for x-axis
    all_histories = [baseline_history] + [v.get('history', {}) for v in complex_variants.values()]
    max_epochs = max(
        len(h.get('train_loss', [])) for h in all_histories if h
    ) if all_histories else 1
    epochs = range(1, max_epochs + 1)
    
    # Create title with early stopping info
    title_suffix = ""
    early_stop_info = []
    if baseline_early_stopped:
        early_stop_info.append(f"Baseline: stopped at epoch {baseline_early_epoch}/{baseline_planned} (LR→0)")
    for variant_name, variant_data in complex_variants.items():
        variant_history = variant_data.get('history', {})
        if variant_history.get('early_stopped', False):
            early_stop_info.append(f"{variant_name}: stopped at epoch {variant_history.get('early_stop_epoch')}/{variant_history.get('planned_epochs')} (LR→0)")
    if early_stop_info:
        title_suffix = f"\n{' | '.join(early_stop_info)}"
    
    # Color scheme for different models
    colors = {
        'baseline': 'blue',
        'learnable': 'red',
        'fixed_45': 'green',
        'hybrid': 'orange'
    }
    markers = {
        'baseline': 'o',
        'learnable': 's',
        'fixed_45': '^',
        'hybrid': 'D'
    }
    
    # Plot 1: Training Loss
    ax = axes[0, 0]
    # Plot baseline
    if baseline_history and baseline_history.get('train_loss'):
        baseline_epochs = range(1, len(baseline_history['train_loss']) + 1)
        ax.plot(baseline_epochs, baseline_history['train_loss'], 
               color=colors['baseline'], marker=markers['baseline'], linestyle='-', 
               label='Baseline', linewidth=2, markersize=4)
        if baseline_early_stopped and baseline_early_epoch:
            ax.axvline(x=baseline_early_epoch, color=colors['baseline'], linestyle='--', alpha=0.5, linewidth=1)
            ax.plot(baseline_early_epoch, baseline_history['train_loss'][baseline_early_epoch-1], 
                   color=colors['baseline'], marker='*', linestyle='None', markersize=12)
    
    # Plot complex variants
    for variant_name, variant_data in complex_variants.items():
        variant_history = variant_data.get('history', {})
        if variant_history.get('train_loss'):
            variant_epochs = range(1, len(variant_history['train_loss']) + 1)
            color = colors.get(variant_name, 'gray')
            marker = markers.get(variant_name, 'o')
            label = f'Complex ({variant_name})'
            ax.plot(variant_epochs, variant_history['train_loss'], 
                   color=color, marker=marker, linestyle='-',
                   label=label, linewidth=2, markersize=4)
            if variant_history.get('early_stopped') and variant_history.get('early_stop_epoch'):
                ax.axvline(x=variant_history['early_stop_epoch'], color=color, linestyle='--', alpha=0.5, linewidth=1)
                ax.plot(variant_history['early_stop_epoch'], 
                       variant_history['train_loss'][variant_history['early_stop_epoch']-1], 
                       color=color, marker='*', linestyle='None', markersize=12)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss Comparison' + title_suffix, fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Validation Loss
    ax = axes[0, 1]
    if baseline_history and baseline_history.get('val_loss'):
        baseline_epochs = range(1, len(baseline_history['val_loss']) + 1)
        ax.plot(baseline_epochs, baseline_history['val_loss'], 
               color=colors['baseline'], marker=markers['baseline'], linestyle='-',
               label='Baseline', linewidth=2, markersize=4)
        if baseline_early_stopped and baseline_early_epoch:
            ax.axvline(x=baseline_early_epoch, color=colors['baseline'], linestyle='--', alpha=0.5, linewidth=1)
            ax.plot(baseline_early_epoch, baseline_history['val_loss'][baseline_early_epoch-1], 
                   color=colors['baseline'], marker='*', linestyle='None', markersize=12)
    
    for variant_name, variant_data in complex_variants.items():
        variant_history = variant_data.get('history', {})
        if variant_history.get('val_loss'):
            variant_epochs = range(1, len(variant_history['val_loss']) + 1)
            color = colors.get(variant_name, 'gray')
            marker = markers.get(variant_name, 'o')
            label = f'Complex ({variant_name})'
            ax.plot(variant_epochs, variant_history['val_loss'], 
                   color=color, marker=marker, linestyle='-',
                   label=label, linewidth=2, markersize=4)
            if variant_history.get('early_stopped') and variant_history.get('early_stop_epoch'):
                ax.axvline(x=variant_history['early_stop_epoch'], color=color, linestyle='--', alpha=0.5, linewidth=1)
                ax.plot(variant_history['early_stop_epoch'], 
                       variant_history['val_loss'][variant_history['early_stop_epoch']-1], 
                       color=color, marker='*', linestyle='None', markersize=12)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Loss', fontsize=12)
    ax.set_title('Validation Loss Comparison' + title_suffix, fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Validation Accuracy
    ax = axes[1, 0]
    if baseline_history and baseline_history.get('val_accuracy'):
        baseline_epochs = range(1, len(baseline_history['val_accuracy']) + 1)
        ax.plot(baseline_epochs, baseline_history['val_accuracy'], 
               color=colors['baseline'], marker=markers['baseline'], linestyle='-',
               label='Baseline', linewidth=2, markersize=4)
        if baseline_early_stopped and baseline_early_epoch:
            ax.axvline(x=baseline_early_epoch, color=colors['baseline'], linestyle='--', alpha=0.5, linewidth=1)
            ax.plot(baseline_early_epoch, baseline_history['val_accuracy'][baseline_early_epoch-1], 
                   color=colors['baseline'], marker='*', linestyle='None', markersize=12)
    
    for variant_name, variant_data in complex_variants.items():
        variant_history = variant_data.get('history', {})
        if variant_history.get('val_accuracy'):
            variant_epochs = range(1, len(variant_history['val_accuracy']) + 1)
            color = colors.get(variant_name, 'gray')
            marker = markers.get(variant_name, 'o')
            label = f'Complex ({variant_name})'
            ax.plot(variant_epochs, variant_history['val_accuracy'], 
                   color=color, marker=marker, linestyle='-',
                   label=label, linewidth=2, markersize=4)
            if variant_history.get('early_stopped') and variant_history.get('early_stop_epoch'):
                ax.axvline(x=variant_history['early_stop_epoch'], color=color, linestyle='--', alpha=0.5, linewidth=1)
                ax.plot(variant_history['early_stop_epoch'], 
                       variant_history['val_accuracy'][variant_history['early_stop_epoch']-1], 
                       color=color, marker='*', linestyle='None', markersize=12)
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Validation Accuracy', fontsize=12)
    ax.set_title('Validation Accuracy Comparison' + title_suffix, fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Learning Rate Schedule
    ax = axes[1, 1]
    # Plot baseline learning rate
    if baseline_history and 'learning_rates' in baseline_history and len(baseline_history['learning_rates']) > 0:
        baseline_lr = baseline_history['learning_rates']
        baseline_epochs = range(1, len(baseline_lr) + 1)
        ax.plot(baseline_epochs, baseline_lr, 
               color=colors['baseline'], marker=markers['baseline'], linestyle='-',
               label='Baseline', linewidth=2, markersize=4, alpha=0.8)
    
    # Plot complex variants learning rates (all use same scheduler, so should be identical)
    lr_plotted = False
    for variant_name, variant_data in complex_variants.items():
        variant_history = variant_data.get('history', {})
        if variant_history.get('learning_rates'):
            variant_lr = variant_history['learning_rates']
            variant_epochs = range(1, len(variant_lr) + 1)
            color = colors.get(variant_name, 'gray')
            marker = markers.get(variant_name, 'o')
            label = f'Complex ({variant_name})'
            ax.plot(variant_epochs, variant_lr, 
                   color=color, marker=marker, linestyle='-',
                   label=label, linewidth=2, markersize=4, alpha=0.8)
            lr_plotted = True
    
    # Add note that all models use identical LR schedule
    if lr_plotted:
        ax.text(0.02, 0.98, 'Note: All models use identical LR schedule', 
               transform=ax.transAxes, fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Learning Rate', fontsize=12)
    ax.set_title('Learning Rate Schedule' + title_suffix, fontsize=14, fontweight='bold')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    # Add annotation about early stopping
    if baseline_early_stopped or complex_early_stopped:
        annotation_text = "Early Stopping: Training stops when LR < 1e-6 (marked with *)"
        fig.text(0.5, 0.02, annotation_text, ha='center', fontsize=10, 
                style='italic', bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.05)  # Make room for annotation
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
    # MPS device can have issues with certain operations, so use CPU for visualization
    # This is safe since we're just doing inference for visualization
    viz_device = torch.device('cpu')
    
    # Save original device to restore later
    original_device = next(model.parameters()).device
    
    # Move model to CPU - ensure all parameters are moved
    try:
        model = model.cpu()  # Use .cpu() which is more explicit
        model.eval()
        
        # Verify all parameters are on CPU
        for param in model.parameters():
            if str(param.device).startswith('mps') or param.is_cuda:
                param.data = param.data.cpu()
        
        # Force synchronization to ensure all operations are complete
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        # Small delay to ensure MPS operations complete
        import time
        time.sleep(0.1)
        
    except Exception as e:
        print(f"Warning: Could not move model to CPU: {e}")
        print("Skipping phase preservation visualization...")
        return
    
    # Hook to capture activations
    activations = []
    
    def hook_fn(module, input, output):
        if isinstance(output, tuple) and len(output) == 2:
            # Complex FFN output
            real, imag = output
            # Ensure we're working on CPU tensors
            real = real.cpu() if real.is_cuda or str(real.device).startswith('mps') else real
            imag = imag.cpu() if imag.is_cuda or str(imag.device).startswith('mps') else imag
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
    try:
        with torch.no_grad():
            for input_seq, target_seq in dataloader:
                if sample_count >= num_samples:
                    break
                # Move to CPU explicitly - ensure no MPS tensors
                input_seq = input_seq.cpu()
                # Double-check device
                if str(input_seq.device).startswith('mps'):
                    input_seq = input_seq.cpu()
                
                _ = model(input_seq)
                sample_count += 1
    except Exception as e:
        print(f"Error during forward pass for phase visualization: {e}")
        print("Skipping phase preservation visualization...")
        # Remove hooks before returning
        for hook in hooks:
            hook.remove()
        # Try to restore model to original device
        try:
            model = model.to(original_device)
        except:
            pass
        return
    
    # Remove hooks
    for hook in hooks:
        hook.remove()
    
    # Restore model to original device
    try:
        model = model.to(original_device)
    except Exception as e:
        print(f"Warning: Could not restore model to original device: {e}")
    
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
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Get early stopping info for labels
    baseline_history = results.get('baseline', {}).get('history', {})
    complex_history = results.get('complex', {}).get('history', {})
    
    baseline_early_stopped = baseline_history.get('early_stopped', False)
    baseline_early_epoch = baseline_history.get('early_stop_epoch')
    baseline_planned = baseline_history.get('planned_epochs', len(baseline_history.get('train_loss', [])))
    
    complex_early_stopped = complex_history.get('early_stopped', False)
    complex_early_epoch = complex_history.get('early_stop_epoch')
    complex_planned = complex_history.get('planned_epochs', len(complex_history.get('train_loss', [])))
    
    # Create model labels with early stopping info
    model_labels = []
    if baseline_early_stopped:
        model_labels.append(f'Baseline\n(stopped: {baseline_early_epoch}/{baseline_planned})')
    else:
        model_labels.append('Baseline')
    
    if complex_early_stopped:
        model_labels.append(f'Complex\n(stopped: {complex_early_epoch}/{complex_planned})')
    else:
        model_labels.append('Complex')
    
    test_losses = [
        results.get('baseline', {}).get('test_loss', 0),
        results.get('complex', {}).get('test_loss', 0)
    ]
    test_accuracies = [
        results.get('baseline', {}).get('test_accuracy', 0),
        results.get('complex', {}).get('test_accuracy', 0)
    ]
    
    # Check if any model had early stopping
    any_early_stopped = any(
        results.get('baseline', {}).get('history', {}).get('early_stopped', False) or
        any(v.get('history', {}).get('early_stopped', False) for v in complex_variants.values())
    )
    
    # Plot 1: Test Loss
    ax = axes[0]
    bars = ax.bar(model_names, test_losses, color=colors_list, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Test Loss', fontsize=12)
    title = 'Test Loss Comparison'
    if any_early_stopped:
        title += '\n(Early stopping when LR < 1e-6)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=15)
    
    # Add value labels on bars
    for bar, loss in zip(bars, test_losses):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{loss:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Plot 2: Test Accuracy
    ax = axes[1]
    bars = ax.bar(model_names, test_accuracies, color=colors_list, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Test Accuracy', fontsize=12)
    title = 'Test Accuracy Comparison'
    if any_early_stopped:
        title += '\n(Early stopping when LR < 1e-6)'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    ax.tick_params(axis='x', rotation=15)
    
    # Add value labels on bars
    for bar, acc in zip(bars, test_accuracies):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10)
    
    # Add footer note about early stopping
    if any_early_stopped:
        fig.text(0.5, 0.02, 'Note: Training automatically stops when learning rate reaches near zero (< 1e-6)', 
                ha='center', fontsize=9, style='italic', 
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))
    
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.12)  # Make room for annotation and rotated labels
    plt.savefig(os.path.join(output_dir, 'model_comparison.png'), dpi=300, bbox_inches='tight')
    print(f"Saved model comparison to {os.path.join(output_dir, 'model_comparison.png')}")
    plt.close()


def visualize_model_architecture(model, model_type, vocab_size, max_seq_len, output_dir, 
                                 d_model=128, n_heads=4, n_layers=3):
    """
    Visualize model architecture using torchview.
    
    Generates a graph visualization of the model architecture showing
    the network structure, layers, and connections.
    
    Args:
        model: The model to visualize
        model_type: String identifier ("baseline" or "complex")
        vocab_size: Vocabulary size (for input shape)
        max_seq_len: Maximum sequence length (for input shape)
        output_dir: Directory to save visualization
        d_model: Model dimension
        n_heads: Number of attention heads
        n_layers: Number of transformer layers
    """
    if not TORCHVIEW_AVAILABLE:
        print(f"Warning: torchview not available. Skipping architecture visualization for {model_type} model.")
        return
    
    try:
        print(f"\nGenerating architecture visualization for {model_type} model...")
        
        # Move model to CPU for visualization (torchview works better on CPU)
        # Save original device to restore later if needed
        original_device = next(model.parameters()).device
        model_cpu = model.cpu()
        
        # Create a dummy input to trace through the model
        # Shape: (batch_size, seq_len) - token IDs
        batch_size = 1
        seq_len = min(32, max_seq_len)  # Use smaller seq_len for visualization
        
        # Create input tensor with token IDs (on CPU)
        dummy_input = torch.randint(0, vocab_size, (batch_size, seq_len))
        
        # Generate model graph
        # expand_nested=True shows nested modules (e.g., inside TransformerBlock)
        try:
            model_graph = draw_graph(
                model_cpu,
                input_size=(batch_size, seq_len),
                expand_nested=True,
                save_graph=True,
                filename=f'{model_type}_model_architecture',
                directory=output_dir,
                graph_name=f'{model_type.upper()} Transformer Architecture'
            )
            
            print(f"Saved {model_type} model architecture to {os.path.join(output_dir, f'{model_type}_model_architecture.gv.png')}")
            
            # Also save as PDF if possible
            try:
                model_graph.visual_graph.render(
                    filename=f'{model_type}_model_architecture',
                    directory=output_dir,
                    format='pdf',
                    cleanup=True
                )
                print(f"Saved {model_type} model architecture PDF to {os.path.join(output_dir, f'{model_type}_model_architecture.pdf')}")
            except Exception as e:
                print(f"Note: PDF export not available ({e}). PNG saved instead.")
        
        except Exception as e:
            # Try with input_data instead of input_size if input_size fails
            try:
                print(f"Trying alternative visualization method...")
                model_graph = draw_graph(
                    model_cpu,
                    input_data=dummy_input,
                    expand_nested=True,
                    save_graph=True,
                    filename=f'{model_type}_model_architecture',
                    directory=output_dir,
                    graph_name=f'{model_type.upper()} Transformer Architecture'
                )
                print(f"Saved {model_type} model architecture to {os.path.join(output_dir, f'{model_type}_model_architecture.gv.png')}")
            except Exception as e2:
                raise e2  # Re-raise if both methods fail
        
        # Restore model to original device
        model.to(original_device)
        
    except Exception as e:
        print(f"Error generating architecture visualization for {model_type} model: {e}")
        print("This is often due to torchview/torchgraph compatibility issues.")
        print("Continuing without architecture visualization...")
        # Restore model to original device if it was moved
        try:
            if 'original_device' in locals():
                model.to(original_device)
        except:
            pass


def create_model_version_info(model, model_type, config, test_loss=None, test_accuracy=None):
    """
    Create version information for a trained model.
    
    This includes model architecture, hyperparameters, training config,
    and performance metrics. Useful for tracking model versions and
    comparing different runs.
    
    Args:
        model: The trained model
        model_type: String identifier ("baseline" or "complex")
        config: Training configuration dictionary
        test_loss: Final test loss (optional)
        test_accuracy: Final test accuracy (optional)
    
    Returns:
        Dictionary containing model version information
    """
    # Count model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Get model architecture info
    model_info = {
        'model_type': model_type,
        'version': '1.0.0',  # Model version
        'created_at': datetime.now().isoformat(),
        'architecture': {
            'type': model.__class__.__name__,
            'd_model': config.get('d_model', 'unknown'),
            'n_heads': config.get('n_heads', 'unknown'),
            'n_layers': config.get('n_layers', 'unknown'),
            'vocab_size': config.get('vocab_size', 'unknown'),
            'max_seq_len': config.get('max_length', 'unknown'),
        },
        'parameters': {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': total_params - trainable_params,
        },
        'training_config': {
            'epochs': config.get('epochs', 'unknown'),
            'learning_rate': config.get('learning_rate', 'unknown'),
            'weight_decay': config.get('weight_decay', 'unknown'),
            'batch_size': config.get('batch_size', 'unknown'),
        },
        'performance': {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
        },
        'pytorch_version': torch.__version__,
    }
    
    return model_info


def save_model_version(model, model_type, config, output_dir, test_loss=None, test_accuracy=None):
    """
    Save model with version information.
    
    Saves both the model weights and a JSON file containing version metadata.
    This allows tracking of model versions, hyperparameters, and performance.
    
    Args:
        model: The trained model
        model_type: String identifier ("baseline" or "complex")
        config: Training configuration dictionary
        output_dir: Directory to save model and metadata
        test_loss: Final test loss (optional)
        test_accuracy: Final test accuracy (optional)
    
    Returns:
        Path to saved model file
    """
    # Create version info
    version_info = create_model_version_info(model, model_type, config, test_loss, test_accuracy)
    
    # Save model weights
    model_path = os.path.join(output_dir, f'{model_type}_model.pt')
    torch.save(model.state_dict(), model_path)
    
    # Save version metadata
    version_path = os.path.join(output_dir, f'{model_type}_model_version.json')
    with open(version_path, 'w') as f:
        json.dump(version_info, f, indent=2)
    
    print(f"Saved {model_type} model to {model_path}")
    print(f"Saved {model_type} model version info to {version_path}")
    
    return model_path, version_path

