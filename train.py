"""
Training script for complex-valued activation transformer.

This script trains both baseline and complex models and compares their performance.
"""

# ============================================================================
# Imports
# ============================================================================
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import argparse
import os
import json
from tqdm import tqdm
import time
from datetime import datetime
import glob

# Project-specific imports
from models import BaselineTransformer, ComplexTransformer
from data import (
    load_huggingface_dataset, create_dataloaders, get_tokenizer,
    visualize_dataset, get_dataset_statistics
)
from visualize import (
    plot_training_curves, plot_phase_preservation, plot_model_comparison,
    visualize_model_architecture, save_model_version
)


def train_epoch(model, dataloader, criterion, optimizer, device, model_type="baseline"):
    """
    Train the model for one epoch.
    
    This function iterates through all batches in the dataloader, performs
    forward and backward passes, and updates model parameters.
    
    Args:
        model: The model to train (BaselineTransformer or ComplexTransformer)
        dataloader: DataLoader containing training batches
        criterion: Loss function (CrossEntropyLoss)
        optimizer: Optimizer for parameter updates
        device: Device to run on (cpu, cuda, or mps)
        model_type: String identifier for logging ("baseline" or "complex")
    
    Returns:
        Average training loss for the epoch
    """
    # Set model to training mode (enables dropout, batch norm updates, etc.)
    model.train()
    total_loss = 0
    num_batches = 0
    
    # Iterate through all batches in the training set
    for input_seq, target_seq in tqdm(dataloader, desc=f"Training {model_type}"):
        # Move data to the appropriate device (GPU/MPS/CPU)
        input_seq = input_seq.to(device)
        target_seq = target_seq.to(device)
        
        # Zero out gradients from previous iteration
        # Important: gradients accumulate, so we need to reset them
        optimizer.zero_grad()
        
        # Forward pass: compute model predictions
        # Input shape: (batch_size, seq_len)
        # Output shape: (batch_size, seq_len, vocab_size)
        logits = model(input_seq)
        
        # Reshape for cross-entropy loss
        # CrossEntropyLoss expects: (N, C) for logits and (N,) for targets
        # where N = batch_size * seq_len, C = vocab_size
        logits = logits.view(-1, logits.size(-1))  # Flatten sequence dimension
        targets = target_seq.contiguous().view(-1)  # Flatten to 1D
        
        # Compute loss
        loss = criterion(logits, targets)
        
        # Backward pass: compute gradients
        loss.backward()
        
        # Gradient clipping: prevent exploding gradients
        # Clips gradients to have max norm of 1.0
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update model parameters using computed gradients
        optimizer.step()
        
        # Accumulate loss for averaging
        total_loss += loss.item()
        num_batches += 1
    
    # Return average loss across all batches
    return total_loss / num_batches


def evaluate(model, dataloader, criterion, device, model_type="baseline", ignore_index=-100):
    """
    Evaluate the model on validation or test set.
    
    This function runs inference (no gradient computation) and computes
    both loss and accuracy metrics.
    
    IMPORTANT: Accuracy calculation now ignores padding tokens (same as loss),
    which gives a more accurate measure of model performance.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader containing validation/test batches
        criterion: Loss function
        device: Device to run on
        model_type: String identifier for logging
        ignore_index: Token index to ignore in accuracy calculation (default: -100, same as loss)
    
    Returns:
        Tuple of (average_loss, accuracy)
    """
    # Set model to evaluation mode (disables dropout, uses running stats for batch norm)
    model.eval()
    total_loss = 0
    num_batches = 0
    correct = 0
    total_tokens = 0
    
    # Disable gradient computation for efficiency during evaluation
    with torch.no_grad():
        for input_seq, target_seq in tqdm(dataloader, desc=f"Evaluating {model_type}"):
            # Move data to device
            input_seq = input_seq.to(device)
            target_seq = target_seq.to(device)
            
            # Forward pass (no gradients computed)
            logits = model(input_seq)
            
            # Reshape for loss computation (same as in training)
            logits = logits.view(-1, logits.size(-1))
            targets = target_seq.contiguous().view(-1)
            
            # Compute loss
            loss = criterion(logits, targets)
            total_loss += loss.item()
            num_batches += 1
            
            # Calculate accuracy: compare predicted tokens to ground truth
            # IMPORTANT: Ignore padding tokens (same as loss function does)
            # This prevents inflated accuracy from easy padding token predictions
            predictions = logits.argmax(dim=-1)
            
            # Create mask to ignore padding tokens (where target == ignore_index)
            valid_mask = (targets != ignore_index)
            
            # Only count predictions on valid (non-padding) tokens
            valid_predictions = predictions[valid_mask]
            valid_targets = targets[valid_mask]
            
            correct += (valid_predictions == valid_targets).sum().item()
            total_tokens += valid_mask.sum().item()
    
    # Compute average metrics
    avg_loss = total_loss / num_batches
    accuracy = correct / total_tokens if total_tokens > 0 else 0.0
    
    return avg_loss, accuracy


def train_model(model, train_loader, val_loader, model_type, config, device):
    """
    Complete training pipeline for a single model.
    
    This function handles the full training process including:
    - Setting up optimizer and learning rate scheduler
    - Training for multiple epochs
    - Validation after each epoch
    - Saving the best model based on validation loss
    - Tracking training history
    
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
    
    # ========================================================================
    # Setup: Loss function, optimizer, and learning rate scheduler
    # ========================================================================
    # CrossEntropyLoss for language modeling (next token prediction)
    # ignore_index=-100 ignores padding tokens in loss computation
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    # AdamW optimizer: Adam with decoupled weight decay
    # weight_decay provides L2 regularization
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config['learning_rate'], 
        weight_decay=config['weight_decay']
    )
    
    # Cosine annealing scheduler: gradually decreases learning rate
    # T_max is the number of epochs for one complete cosine cycle
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    
    # ========================================================================
    # Initialize tracking variables
    # ========================================================================
    history = {
        'train_loss': [],      # Training loss per epoch
        'val_loss': [],        # Validation loss per epoch
        'val_accuracy': [],    # Validation accuracy per epoch
        'learning_rates': []   # Learning rate per epoch
    }
    
    # Track best model based on validation loss
    best_val_loss = float('inf')
    best_model_state = None
    
    # Early stopping threshold for learning rate (stop when LR effectively reaches zero)
    lr_threshold = 1e-6  # Consider LR as zero if below this threshold
    early_stopped = False
    early_stop_epoch = None
    
    # ========================================================================
    # Training loop: iterate through epochs
    # ========================================================================
    for epoch in range(config['epochs']):
        print(f"\nEpoch {epoch + 1}/{config['epochs']}")
        
        # Train for one epoch
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, model_type)
        
        # Evaluate on validation set
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, model_type)
        
        # Update learning rate according to scheduler
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        # Record metrics for this epoch
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)
        history['learning_rates'].append(current_lr)
        
        # Print progress
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | LR: {current_lr:.6f}")
        
        # Check for early stopping: if learning rate reaches zero (or near zero)
        if current_lr < lr_threshold:
            early_stopped = True
            early_stop_epoch = epoch + 1
            print(f"\n{'='*60}")
            print(f"EARLY STOPPING: Learning rate reached {current_lr:.2e} (threshold: {lr_threshold:.2e})")
            print(f"Stopping training at epoch {early_stop_epoch} (out of {config['epochs']} planned epochs)")
            print(f"{'='*60}\n")
            break
        
        # Save best model: keep track of model with lowest validation loss
        # This helps prevent overfitting by using the best generalization model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = model.state_dict().copy()
    
    # Add early stopping info to history
    history['early_stopped'] = early_stopped
    history['early_stop_epoch'] = early_stop_epoch
    history['final_epoch'] = len(history['train_loss'])
    history['planned_epochs'] = config['epochs']
    
    # ========================================================================
    # Load best model: restore weights from epoch with best validation loss
    # ========================================================================
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history


def get_next_experiment_dir(base_dir='./experiments'):
    """
    Get the next available experiment directory.
    
    Creates incremental experiment folders: exp_001, exp_002, etc.
    
    Args:
        base_dir: Base directory for experiments (default: './experiments')
    
    Returns:
        Path to the next experiment directory
    """
    os.makedirs(base_dir, exist_ok=True)
    
    # Find all existing experiment directories
    existing_dirs = glob.glob(os.path.join(base_dir, 'exp_*'))
    
    if not existing_dirs:
        # First experiment
        exp_num = 1
    else:
        # Extract numbers from existing directories
        exp_nums = []
        for dir_path in existing_dirs:
            dir_name = os.path.basename(dir_path)
            try:
                num = int(dir_name.split('_')[1])
                exp_nums.append(num)
            except (ValueError, IndexError):
                continue
        
        # Get next number
        exp_num = max(exp_nums) + 1 if exp_nums else 1
    
    # Create experiment directory
    exp_dir = os.path.join(base_dir, f'exp_{exp_num:03d}')
    os.makedirs(exp_dir, exist_ok=True)
    
    return exp_dir


def save_experiment_info(exp_dir, description, args, config, stats, training_results=None):
    """
    Save experiment metadata to a JSON file.
    
    Args:
        exp_dir: Experiment directory path
        description: Experiment description
        args: Command-line arguments
        config: Training configuration
        stats: Dataset statistics
        training_results: Dictionary with training results including early stopping info
    """
    experiment_info = {
        'experiment_id': os.path.basename(exp_dir),
        'timestamp': datetime.now().isoformat(),
        'description': description,
        'command_line_args': vars(args),
        'training_config': config,
        'dataset_stats': stats,
        'pytorch_version': torch.__version__,
        'device': str(args.device) if hasattr(args, 'device') else 'auto',
        'early_stopping': {
            'enabled': True,
            'lr_threshold': 1e-6,
            'description': 'Training stops automatically when learning rate reaches near zero (< 1e-6)'
        }
    }
    
    # Add early stopping results if available
    if training_results:
        for model_type in ['baseline', 'complex']:
            if model_type in training_results and 'history' in training_results[model_type]:
                history = training_results[model_type]['history']
                if 'early_stopped' in history:
                    if f'{model_type}_early_stopping' not in experiment_info:
                        experiment_info[f'{model_type}_early_stopping'] = {}
                    experiment_info[f'{model_type}_early_stopping'] = {
                        'early_stopped': history.get('early_stopped', False),
                        'early_stop_epoch': history.get('early_stop_epoch'),
                        'final_epoch': history.get('final_epoch'),
                        'planned_epochs': history.get('planned_epochs'),
                        'final_learning_rate': history.get('learning_rates', [])[-1] if history.get('learning_rates') else None
                    }
    
    info_path = os.path.join(exp_dir, 'experiment_info.json')
    with open(info_path, 'w') as f:
        json.dump(experiment_info, f, indent=2)
    
    print(f"\n{'='*60}")
    print(f"Experiment Info Saved")
    print(f"{'='*60}")
    print(f"Experiment ID: {experiment_info['experiment_id']}")
    print(f"Description: {description}")
    print(f"Timestamp: {experiment_info['timestamp']}")
    print(f"Experiment directory: {exp_dir}")
    print(f"{'='*60}\n")
    
    return info_path


def main():
    """
    Main training function.
    
    Orchestrates the complete training pipeline:
    1. Parse command-line arguments
    2. Setup device (CPU/GPU/MPS)
    3. Load and preprocess data
    4. Train baseline model (if not skipped)
    5. Train complex model (if not skipped)
    6. Save results and generate visualizations
    """
    # ========================================================================
    # Parse command-line arguments
    # ========================================================================
    parser = argparse.ArgumentParser(description='Train Complex-Valued Activation Transformer')
    
    # Dataset arguments
    parser.add_argument('--dataset', type=str, default='wikitext', help='Hugging Face dataset name')
    parser.add_argument('--config', type=str, default='wikitext-2-raw-v1', help='Dataset config')
    parser.add_argument('--max_samples', type=int, default=1000, help='Max samples to load')
    
    # Training hyperparameters
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--max_length', type=int, default=128, help='Max sequence length')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')
    
    # Model architecture arguments
    parser.add_argument('--d_model', type=int, default=128, help='Model dimension')
    parser.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')
    parser.add_argument('--n_layers', type=int, default=3, help='Number of transformer layers')
    
    # System arguments
    parser.add_argument('--device', type=str, default='auto', help='Device (auto, cpu, cuda, mps)')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory (overrides experiment dir if set)')
    parser.add_argument('--experiments_dir', type=str, default='./experiments', help='Base directory for experiments')
    
    # Experiment tracking
    parser.add_argument('--description', type=str, default='', help='Description of this experiment')
    parser.add_argument('--exp_dir', type=str, default=None, help='Specific experiment directory (overrides auto-increment)')
    
    # Model selection (for testing individual models)
    parser.add_argument('--skip_baseline', action='store_true', help='Skip baseline model training')
    parser.add_argument('--skip_complex', action='store_true', help='Skip complex model training')
    
    args = parser.parse_args()
    
    # ========================================================================
    # Device selection: automatically detect best available device
    # ========================================================================
    if args.device == 'auto':
        # Priority: MPS (Apple Silicon) > CUDA (NVIDIA GPU) > CPU
        if torch.backends.mps.is_available():
            device = torch.device('mps')  # Apple Silicon GPU
        elif torch.cuda.is_available():
            device = torch.device('cuda')  # NVIDIA GPU
        else:
            device = torch.device('cpu')   # CPU fallback
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # ========================================================================
    # Setup experiment directory for saving results
    # ========================================================================
    if args.output_dir:
        # Use explicit output directory if provided
        exp_dir = args.output_dir
        os.makedirs(exp_dir, exist_ok=True)
    elif args.exp_dir:
        # Use specific experiment directory if provided
        exp_dir = args.exp_dir
        os.makedirs(exp_dir, exist_ok=True)
    else:
        # Auto-increment experiment directory
        exp_dir = get_next_experiment_dir(args.experiments_dir)
    
    # Create subdirectories for artifacts
    artifacts_dir = os.path.join(exp_dir, 'artifacts')
    models_dir = os.path.join(exp_dir, 'models')
    plots_dir = os.path.join(exp_dir, 'plots')
    
    os.makedirs(artifacts_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)
    
    print(f"\n{'='*60}")
    print(f"Experiment Directory: {exp_dir}")
    print(f"{'='*60}")
    
    # ========================================================================
    # Load and analyze data
    # ========================================================================
    print("\nLoading dataset...")
    # Load text samples from Hugging Face dataset
    texts = load_huggingface_dataset(args.dataset, args.config, max_samples=args.max_samples)
    
    # Get tokenizer (converts text to token IDs)
    tokenizer = get_tokenizer()
    vocab_size = len(tokenizer)  # Size of vocabulary (number of unique tokens)
    
    print(f"Vocabulary size: {vocab_size}")
    
    # Get and display dataset statistics
    print("\nAnalyzing dataset...")
    stats = get_dataset_statistics(texts, tokenizer, args.dataset, args.config)
    
    print(f"\nDataset Statistics:")
    print(f"  Samples loaded: {stats['num_samples']:,}")
    if stats['full_dataset_size']:
        print(f"  Full dataset size: {stats['full_dataset_size']:,}")
        print(f"  Percentage used: {stats['percentage_used']:.4f}%")
    print(f"  Total tokens: {stats['tokens']['total']:,}")
    print(f"  Mean tokens per sample: {stats['tokens']['mean']:.1f}")
    print(f"  Total words: {stats['words']['total']:,}")
    print(f"  Mean words per sample: {stats['words']['mean']:.1f}")
    
    # Visualize dataset
    print("\nGenerating dataset visualizations...")
    visualize_dataset(texts, tokenizer, plots_dir, args.dataset, args.config)
    
    # Create data loaders: split data into train/val/test and create batches
    # DataLoader handles batching, shuffling, and parallel data loading
    train_loader, val_loader, test_loader = create_dataloaders(
        texts, tokenizer, args.batch_size, args.max_length
    )
    
    # ========================================================================
    # Create training configuration dictionary
    # ========================================================================
    config = {
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'weight_decay': args.weight_decay,
        'd_model': args.d_model,
        'n_heads': args.n_heads,
        'n_layers': args.n_layers,
        'vocab_size': vocab_size,
        'max_length': args.max_length
    }
    
    # Save configuration to file for reproducibility
    config_path = os.path.join(artifacts_dir, 'config.json')
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    
    # ========================================================================
    # Initialize results dictionary and model variable
    # ========================================================================
    results = {}
    complex_model = None  # Initialize for later use in visualization
    
    # ========================================================================
    # Train Baseline Model (Standard Transformer with GELU)
    # ========================================================================
    if not args.skip_baseline:
        # Initialize baseline transformer model
        # This is the standard transformer with GELU activation in FFN
        baseline_model = BaselineTransformer(
            vocab_size=vocab_size,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            max_seq_len=args.max_length
        ).to(device)
        
        # Train the baseline model
        # Returns trained model and training history (losses, accuracies, etc.)
        baseline_model, baseline_history = train_model(
            baseline_model, train_loader, val_loader, "baseline", config, device
        )
        
        # Evaluate on test set (unseen data)
        # This gives final performance metrics
        test_loss, test_acc = evaluate(baseline_model, test_loader, 
                                      nn.CrossEntropyLoss(ignore_index=-100), device, "baseline")
        
        # Store results for comparison and visualization
        results['baseline'] = {
            'history': baseline_history,      # Training curves data
            'test_loss': test_loss,           # Final test loss
            'test_accuracy': test_acc         # Final test accuracy
        }
        
        # Save model with versioning
        config['batch_size'] = args.batch_size  # Add batch_size to config for versioning
        save_model_version(
            baseline_model, "baseline", config, models_dir,
            test_loss=test_loss, test_accuracy=test_acc
        )
        
        # Generate architecture visualization
        visualize_model_architecture(
            baseline_model, "baseline", vocab_size, args.max_length, plots_dir,
            d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers
        )
        
        print(f"\nBaseline Model - Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
    
    # ========================================================================
    # Train Complex Models (Three variants: learnable, fixed_45, hybrid)
    # ========================================================================
    if not args.skip_complex:
        # Train three variants of complex model for comparison:
        # 1. Learnable rotation (θ is a learnable parameter)
        # 2. Fixed 45-degree rotation (θ = π/4, non-learnable)
        # 3. Hybrid activation (50% CReLU + 50% RotatedGELU with learnable rotation)
        
        complex_variants = [
            ('learnable', 'learnable'),
            ('fixed_45', 'fixed_45'),
            ('hybrid', 'hybrid')
        ]
        
        for variant_name, activation_mode in complex_variants:
            print(f"\n{'='*60}")
            print(f"Training Complex Model: {variant_name.upper()} ({activation_mode})")
            print(f"{'='*60}")
            
            # Initialize complex transformer model with specific activation mode
            complex_model = ComplexTransformer(
                vocab_size=vocab_size,
                d_model=args.d_model,
                n_heads=args.n_heads,
                n_layers=args.n_layers,
                max_seq_len=args.max_length,
                activation_mode=activation_mode
            ).to(device)
            
            # Train the complex model
            complex_model, complex_history = train_model(
                complex_model, train_loader, val_loader, f"complex_{variant_name}", config, device
            )
            
            # Evaluate on test set
            test_loss, test_acc = evaluate(complex_model, test_loader,
                                          nn.CrossEntropyLoss(ignore_index=-100), device, f"complex_{variant_name}")
            
            # Store results with variant name
            results[f'complex_{variant_name}'] = {
                'history': complex_history,
                'test_loss': test_loss,
                'test_accuracy': test_acc,
                'activation_mode': activation_mode
            }
            
            # Save model with versioning
            config['batch_size'] = args.batch_size  # Add batch_size to config for versioning
            save_model_version(
                complex_model, f"complex_{variant_name}", config, models_dir,
                test_loss=test_loss, test_accuracy=test_acc
            )
            
            # Generate architecture visualization
            visualize_model_architecture(
                complex_model, f"complex_{variant_name}", vocab_size, args.max_length, plots_dir,
                d_model=args.d_model, n_heads=args.n_heads, n_layers=args.n_layers
            )
            
            print(f"\nComplex Model ({variant_name}) - Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
        
        # Store reference to last complex model for phase preservation visualization
        complex_model = complex_model
    
    # ========================================================================
    # Save results to JSON file
    # ========================================================================
    # Convert results to JSON-serializable format and save
    # This allows easy analysis and comparison later
    results_path = os.path.join(artifacts_dir, 'results.json')
    with open(results_path, 'w') as f:
        json_results = {}
        for model_type, data in results.items():
            json_results[model_type] = {
                'test_loss': data['test_loss'],
                'test_accuracy': data['test_accuracy'],
                'history': {
                    'train_loss': data['history']['train_loss'],
                    'val_loss': data['history']['val_loss'],
                    'val_accuracy': data['history']['val_accuracy'],
                    'learning_rates': data['history']['learning_rates'],
                    'early_stopped': data['history'].get('early_stopped', False),
                    'early_stop_epoch': data['history'].get('early_stop_epoch'),
                    'final_epoch': data['history'].get('final_epoch', len(data['history']['train_loss'])),
                    'planned_epochs': data['history'].get('planned_epochs', config['epochs'])
                }
            }
        json.dump(json_results, f, indent=2)
    
    # Save experiment info with early stopping details (after training)
    save_experiment_info(exp_dir, args.description, args, config, stats, training_results=results)
    
    # ========================================================================
    # Generate visualizations
    # ========================================================================
    print("\nGenerating visualizations...")
    
    # If both models were trained, create comparison plots
    if 'baseline' in results and 'complex' in results:
        # Plot training curves comparing both models
        plot_training_curves(results, plots_dir)
        
        # Plot side-by-side comparison of final metrics
        plot_model_comparison(results, plots_dir)
        
        # Plot phase preservation analysis (complex model only)
        if complex_model is not None:
            plot_phase_preservation(complex_model, test_loader, device, plots_dir)
    
    # If only one model was trained, still create available plots
    elif 'baseline' in results or 'complex' in results:
        plot_training_curves(results, plots_dir)
        
        # Phase preservation only makes sense for complex model
        if 'complex' in results and complex_model is not None:
            plot_phase_preservation(complex_model, test_loader, device, plots_dir)
    
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"{'='*60}")
    print(f"Experiment directory: {exp_dir}")
    print(f"  - Models: {models_dir}")
    print(f"  - Plots: {plots_dir}")
    print(f"  - Artifacts: {artifacts_dir}")
    print(f"{'='*60}")


# ============================================================================
# Entry point: run training when script is executed directly
# ============================================================================
if __name__ == '__main__':
    import warnings
    
    # Suppress multiprocessing cleanup warnings
    # These are harmless errors that occur on macOS during Python shutdown
    # when using libraries that use multiprocessing (like datasets)
    warnings.filterwarnings('ignore', category=RuntimeWarning, module='multiprocess')
    
    try:
        # Run main training function
        main()
    except KeyboardInterrupt:
        # Handle user interruption gracefully
        print("\nTraining interrupted by user.")
    except Exception as e:
        # Print error and re-raise for debugging
        print(f"\nError during training: {e}")
        raise

