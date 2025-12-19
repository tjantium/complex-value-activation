"""
Data loading and preprocessing utilities.

This module handles loading datasets from Hugging Face and preparing them
for training the transformer models.
"""

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import torch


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

