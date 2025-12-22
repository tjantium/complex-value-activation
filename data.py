"""
Data loading and preprocessing utilities.

This module handles loading datasets from Hugging Face and preparing them
for training the transformer models.
"""

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import torch
import numpy as np
from collections import Counter


class TextDataset(Dataset):
    """
    Dataset wrapper for text data from Hugging Face.
    
    Args:
        texts: List of text strings
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
    """
    def __init__(self, texts, tokenizer, max_length=128):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        
        # Tokenize and create input/target pairs for autoregressive modeling
        encoded = self.tokenizer(
            text,
            max_length=self.max_length + 1,  # +1 for target
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoded['input_ids'].squeeze(0)
        
        # For autoregressive: input is [:-1], target is [1:]
        input_seq = input_ids[:-1]
        target_seq = input_ids[1:]
        
        # Replace padding tokens in target with -100 (ignored by loss and accuracy)
        # This ensures padding tokens don't inflate accuracy metrics
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is not None:
            target_seq = target_seq.clone()
            target_seq[target_seq == pad_token_id] = -100
        
        return input_seq, target_seq


def load_huggingface_dataset(dataset_name="wikitext", config="wikitext-2-raw-v1", 
                             split="train", max_samples=1000):
    """
    Load a small dataset from Hugging Face.
    
    Args:
        dataset_name: Name of the dataset (e.g., "wikitext")
        config: Dataset configuration
        split: Split to load ("train", "validation", "test")
        max_samples: Maximum number of samples to load (for quick experiments)
    
    Returns:
        List of text strings
    """
    print(f"Loading dataset: {dataset_name} ({config})...")
    
    try:
        dataset = load_dataset(dataset_name, config, split=split)
        
        # Extract text column
        if 'text' in dataset.column_names:
            texts = [item['text'] for item in dataset if item['text'].strip()]
        elif 'sentence' in dataset.column_names:
            texts = [item['sentence'] for item in dataset if item['sentence'].strip()]
        else:
            # Try first column
            texts = [item[dataset.column_names[0]] for item in dataset 
                    if item[dataset.column_names[0]].strip()]
        
        # Filter out very short texts and limit samples
        texts = [t for t in texts if len(t.split()) > 5][:max_samples]
        
        print(f"Loaded {len(texts)} text samples")
        return texts
        
    except Exception as e:
        print(f"Error loading dataset: {e}")
        print("Falling back to synthetic data...")
        return generate_synthetic_data(num_samples=max_samples)


def generate_synthetic_data(num_samples=1000, seq_length=50):
    """
    Generate synthetic text-like data for testing.
    
    Args:
        num_samples: Number of samples to generate
        seq_length: Length of each sequence
    
    Returns:
        List of synthetic text strings
    """
    import random
    import string
    
    vocab = string.ascii_lowercase + string.digits + " "
    texts = []
    
    for _ in range(num_samples):
        # Generate random text
        text = ''.join(random.choices(vocab, k=seq_length))
        texts.append(text)
    
    return texts


def create_dataloaders(texts, tokenizer, batch_size=32, max_length=128, 
                      train_split=0.8, val_split=0.1):
    """
    Create train, validation, and test dataloaders.
    
    Args:
        texts: List of text strings
        tokenizer: Tokenizer to use
        batch_size: Batch size
        max_length: Maximum sequence length
        train_split: Fraction for training
        val_split: Fraction for validation
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Split data
    n = len(texts)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    
    train_texts = texts[:n_train]
    val_texts = texts[n_train:n_train + n_val]
    test_texts = texts[n_train + n_val:]
    
    # Create datasets
    train_dataset = TextDataset(train_texts, tokenizer, max_length)
    val_dataset = TextDataset(val_texts, tokenizer, max_length)
    test_dataset = TextDataset(test_texts, tokenizer, max_length)
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader


def get_tokenizer(model_name="gpt2"):
    """
    Get a tokenizer from Hugging Face.
    
    Args:
        model_name: Name of the tokenizer model
    
    Returns:
        Tokenizer instance
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        return tokenizer
    except Exception as e:
        print(f"Error loading tokenizer {model_name}: {e}")
        print("Using basic tokenizer...")
        # Fallback to a simple character-level tokenizer
        from transformers import GPT2Tokenizer
        return GPT2Tokenizer.from_pretrained("gpt2")


def get_dataset_statistics(texts, tokenizer, dataset_name="wikitext", config="wikitext-2-raw-v1"):
    """
    Calculate comprehensive statistics about the dataset.
    
    Args:
        texts: List of text strings
        tokenizer: Tokenizer to use
        dataset_name: Name of the dataset (for reference)
        config: Dataset configuration (for reference)
    
    Returns:
        Dictionary containing dataset statistics
    """
    stats = {
        'dataset_name': dataset_name,
        'config': config,
        'num_samples': len(texts),
        'texts': []
    }
    
    # Character and word statistics
    char_counts = []
    word_counts = []
    token_counts = []
    
    # Sample a few texts for display
    sample_texts = texts[:min(5, len(texts))]
    
    for text in texts:
        char_counts.append(len(text))
        word_counts.append(len(text.split()))
        
        # Tokenize to get token count
        tokens = tokenizer.encode(text, add_special_tokens=False)
        token_counts.append(len(tokens))
    
    stats['characters'] = {
        'total': sum(char_counts),
        'mean': np.mean(char_counts),
        'median': np.median(char_counts),
        'min': min(char_counts),
        'max': max(char_counts),
        'std': np.std(char_counts)
    }
    
    stats['words'] = {
        'total': sum(word_counts),
        'mean': np.mean(word_counts),
        'median': np.median(word_counts),
        'min': min(word_counts),
        'max': max(word_counts),
        'std': np.std(word_counts)
    }
    
    stats['tokens'] = {
        'total': sum(token_counts),
        'mean': np.mean(token_counts),
        'median': np.median(token_counts),
        'min': min(token_counts),
        'max': max(token_counts),
        'std': np.std(token_counts)
    }
    
    # Sample texts (first 5)
    stats['sample_texts'] = [
        {
            'text': text[:200] + '...' if len(text) > 200 else text,
            'char_count': len(text),
            'word_count': len(text.split()),
            'token_count': len(tokenizer.encode(text, add_special_tokens=False))
        }
        for text in sample_texts
    ]
    
    # Get full dataset size for comparison (if available)
    try:
        full_dataset = load_dataset(dataset_name, config, split='train')
        stats['full_dataset_size'] = len(full_dataset)
        stats['percentage_used'] = (len(texts) / len(full_dataset)) * 100
    except:
        stats['full_dataset_size'] = None
        stats['percentage_used'] = None
    
    return stats


def visualize_dataset(texts, tokenizer, output_dir, dataset_name="wikitext", config="wikitext-2-raw-v1"):
    """
    Create visualizations of the dataset.
    
    Generates plots showing:
    - Sample texts
    - Token distribution
    - Sequence length distribution
    - Word count distribution
    
    Args:
        texts: List of text strings
        tokenizer: Tokenizer to use
        output_dir: Directory to save plots
        dataset_name: Name of the dataset
        config: Dataset configuration
    """
    import matplotlib.pyplot as plt
    import os
    
    # Get statistics
    stats = get_dataset_statistics(texts, tokenizer, dataset_name, config)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Calculate distributions
    char_counts = [len(text) for text in texts]
    word_counts = [len(text.split()) for text in texts]
    token_counts = [len(tokenizer.encode(text, add_special_tokens=False)) for text in texts]
    
    # Plot 1: Token count distribution
    ax = axes[0, 0]
    ax.hist(token_counts, bins=50, alpha=0.7, color='blue', edgecolor='black')
    ax.axvline(np.mean(token_counts), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(token_counts):.1f}')
    ax.axvline(np.median(token_counts), color='green', linestyle='--', linewidth=2, label=f'Median: {np.median(token_counts):.1f}')
    ax.set_xlabel('Number of Tokens per Sample', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Token Count Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Word count distribution
    ax = axes[0, 1]
    ax.hist(word_counts, bins=50, alpha=0.7, color='green', edgecolor='black')
    ax.axvline(np.mean(word_counts), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(word_counts):.1f}')
    ax.axvline(np.median(word_counts), color='blue', linestyle='--', linewidth=2, label=f'Median: {np.median(word_counts):.1f}')
    ax.set_xlabel('Number of Words per Sample', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Word Count Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 3: Character count distribution
    ax = axes[1, 0]
    ax.hist(char_counts, bins=50, alpha=0.7, color='orange', edgecolor='black')
    ax.axvline(np.mean(char_counts), color='red', linestyle='--', linewidth=2, label=f'Mean: {np.mean(char_counts):.1f}')
    ax.axvline(np.median(char_counts), color='blue', linestyle='--', linewidth=2, label=f'Median: {np.median(char_counts):.1f}')
    ax.set_xlabel('Number of Characters per Sample', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Character Count Distribution', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 4: Dataset information text
    ax = axes[1, 1]
    ax.axis('off')
    
    info_text = f"""
Dataset Information

Dataset: {dataset_name}
Config: {config}
Samples Used: {stats['num_samples']:,}
"""
    
    if stats['full_dataset_size']:
        info_text += f"Full Dataset Size: {stats['full_dataset_size']:,}\n"
        info_text += f"Percentage Used: {stats['percentage_used']:.4f}%\n"
    
    info_text += f"""
Token Statistics:
  Total Tokens: {stats['tokens']['total']:,}
  Mean: {stats['tokens']['mean']:.1f}
  Median: {stats['tokens']['median']:.1f}
  Min: {stats['tokens']['min']}
  Max: {stats['tokens']['max']}

Word Statistics:
  Total Words: {stats['words']['total']:,}
  Mean: {stats['words']['mean']:.1f}
  Median: {stats['words']['median']:.1f}

Character Statistics:
  Total Characters: {stats['characters']['total']:,}
  Mean: {stats['characters']['mean']:.1f}
  Median: {stats['characters']['median']:.1f}
"""
    
    ax.text(0.1, 0.5, info_text, fontsize=11, family='monospace',
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dataset_statistics.png'), dpi=300, bbox_inches='tight')
    print(f"Saved dataset statistics to {os.path.join(output_dir, 'dataset_statistics.png')}")
    plt.close()
    
    # Save statistics to JSON
    import json
    stats_path = os.path.join(output_dir, 'dataset_statistics.json')
    # Convert numpy types to Python types for JSON serialization
    json_stats = {
        'dataset_name': stats['dataset_name'],
        'config': stats['config'],
        'num_samples': stats['num_samples'],
        'full_dataset_size': stats['full_dataset_size'],
        'percentage_used': float(stats['percentage_used']) if stats['percentage_used'] else None,
        'tokens': {k: float(v) if isinstance(v, (np.integer, np.floating)) else int(v) 
                  for k, v in stats['tokens'].items()},
        'words': {k: float(v) if isinstance(v, (np.integer, np.floating)) else int(v) 
                 for k, v in stats['words'].items()},
        'characters': {k: float(v) if isinstance(v, (np.integer, np.floating)) else int(v) 
                      for k, v in stats['characters'].items()},
        'sample_texts': stats['sample_texts']
    }
    
    with open(stats_path, 'w') as f:
        json.dump(json_stats, f, indent=2)
    
    print(f"Saved dataset statistics JSON to {stats_path}")
    
    return stats

