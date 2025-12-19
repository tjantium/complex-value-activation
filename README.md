# Complex-Valued Activation Transformer

A toy project exploring the use of **complex-valued activations** (specifically modReLU) in transformer models. This project compares standard real-valued transformers with complex-valued variants that preserve phase information, which can be beneficial for tasks involving rotational or periodic patterns.

## 🎯 Project Overview

This project implements and compares two transformer models:

1. **Baseline Transformer**: Standard transformer with GELU activation
2. **Complex Transformer**: Transformer with modReLU activation in feed-forward layers, preserving phase information

The key insight is that standard activations like ReLU or GELU operate on real numbers and can distort phase/rotational structure. Complex activations like modReLU preserve phase while applying nonlinearity to magnitude, potentially improving performance on tasks with periodic or rotational patterns.

**Experimental Results**: On WikiText-2 (1,000 samples), both models achieve identical test accuracy (0.36), with the complex model demonstrating successful phase preservation while maintaining competitive performance. See the [Experimental Results](#-experimental-results) section for detailed analysis.

## 🔬 What We're Looking For

When training and comparing these models, we're looking for:

1. **Phase Preservation**: The complex model should preserve phase information through the network, which can be visualized in the phase preservation plots.

2. **Convergence Differences**: On tasks with rotational/periodic patterns, the complex model might:
   - Converge faster
   - Achieve lower loss
   - Show better generalization

3. **Activation Patterns**: The modReLU activations should show:
   - Preserved phase distributions
   - ReLU-like magnitude distributions
   - Complex plane visualizations showing rotational structure

4. **Performance Metrics**: Compare:
   - Training/validation loss curves
   - Test accuracy
   - Learning dynamics

## 📋 Requirements

- Python 3.8+
- PyTorch 2.0+
- See `requirements.txt` for full dependencies

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd complex-value-activation

# Install dependencies
pip install -r requirements.txt
```

### Basic Training

Train both models on a small dataset (we use WikiText-2 as the default dataset):

```bash
python train.py \
    --dataset wikitext \
    --config wikitext-2-raw-v1 \
    --max_samples 1000 \
    --epochs 5 \
    --batch_size 16 \
    --d_model 128 \
    --n_heads 4 \
    --n_layers 3
```

**Note**: The default dataset is WikiText-2 (Merity et al., 2016), a collection of over 100 million tokens extracted from Wikipedia articles. However, by default we only load **1,000 samples** (not the full dataset) for quick experimentation. The full WikiText-2 dataset contains millions of samples. You can adjust this with `--max_samples`. See the References section for citation details.

**Dataset Visualization**: After loading, the script automatically generates `dataset_statistics.png` showing token/word distributions and how much of the full dataset is being used.

### Training Options

```bash
python train.py --help
```

Key arguments:
- `--dataset`: Hugging Face dataset name (default: `wikitext` - WikiText-2 dataset)
- `--config`: Dataset configuration (default: `wikitext-2-raw-v1` - raw version of WikiText-2)
- `--max_samples`: Maximum samples to load (default: 1000)
- `--epochs`: Number of training epochs (default: 5)
- `--batch_size`: Batch size (default: 16)
- `--d_model`: Model dimension (default: 128)
- `--n_heads`: Number of attention heads (default: 4)
- `--n_layers`: Number of transformer layers (default: 3)
- `--lr`: Learning rate (default: 1e-4)
- `--device`: Device to use (`auto`, `cpu`, `cuda`, `mps`) (default: `auto`)
- `--output_dir`: Output directory for results (default: `./outputs`)
- `--skip_baseline`: Skip baseline model training
- `--skip_complex`: Skip complex model training

### Example: Quick Test Run

```bash
# Small test run (fast, ~5 minutes on M3 Max)
python train.py \
    --max_samples 500 \
    --epochs 3 \
    --batch_size 8 \
    --d_model 64 \
    --n_layers 2
```

## 📊 Understanding the Results

After training, check the `outputs/` directory for results. Example outputs from a baseline run are also available in [`docs/examples/`](docs/examples/) for reference.

### 0. Dataset Statistics

![Dataset Statistics](docs/examples/dataset_statistics.png)

Shows information about the dataset used:
- **Token Count Distribution**: Histogram of tokens per sample
- **Word Count Distribution**: Histogram of words per sample
- **Character Count Distribution**: Histogram of characters per sample
- **Dataset Info**: Total samples, tokens, words, and percentage of full dataset used

**What to look for**:
- Understand the scale of data being used
- See if you're using a small subset (default: 1,000 samples) or the full dataset
- Check token/word distributions to understand sequence lengths

### 1. Training Curves

![Training Curves](docs/examples/training_curves.png)

Shows four plots:
- **Training Loss**: How loss decreases during training
- **Validation Loss**: Generalization performance
- **Validation Accuracy**: Prediction accuracy
- **Learning Rate**: LR schedule over epochs

**What to look for**: 
- Lower validation loss for complex model suggests better generalization
- Faster convergence indicates better learning dynamics

### 2. Phase Preservation

![Phase Preservation](docs/examples/phase_preservation.png)

Visualizes how the complex model preserves phase:
- **Magnitude Distribution**: Shows ReLU-like activation on magnitudes
- **Phase Distribution**: Shows preserved phase information
- **Complex Plane**: Scatter plot in complex plane (colored by magnitude)
- **Phase vs Magnitude**: Relationship between phase and magnitude

**What to look for**:
- Phase should be well-distributed (not collapsed)
- Magnitude should show ReLU-like distribution
- Complex plane should show rotational structure

### 3. Model Comparison

![Model Comparison](docs/examples/model_comparison.png)

Bar charts comparing:
- Test loss (lower is better)
- Test accuracy (higher is better)

### 4. Model Architecture Visualizations

![Baseline Architecture](docs/examples/baseline_model_architecture.png)

**Baseline Model Architecture**: Graph visualization showing the complete baseline transformer architecture, layer connections, and data flow through the network.

![Complex Architecture](docs/examples/complex_model_architecture.png)

**Complex Model Architecture**: Graph visualization showing the complete complex transformer architecture with modReLU activations.

### 5. Results JSON (`results.json`)

Contains numerical results:
```json
{
  "baseline": {
    "test_loss": 4.23,
    "test_accuracy": 0.15,
    "history": { ... }
  },
  "complex": {
    "test_loss": 4.18,
    "test_accuracy": 0.16,
    "history": { ... }
  }
}
```

## 🔬 Experimental Results

This section presents results from a baseline experiment comparing standard and complex-valued transformers on WikiText-2.

### Experimental Setup

- **Dataset**: WikiText-2 (raw, v1) - 1,000 samples (2.72% of full dataset)
- **Model Configuration**: 
  - `d_model=128`, `n_heads=4`, `n_layers=3`
  - Vocabulary size: 50,257 tokens
  - Sequence length: 128 tokens
  - Batch size: 16
- **Training**: 5 epochs, AdamW optimizer, cosine annealing LR schedule
- **Hardware**: Apple Silicon (MPS)

### Dataset Characteristics

The subset used contains:
- **1,000 samples** from WikiText-2 training set (full dataset: 36,718 samples)
- **111,395 total tokens** (mean: 111.4, median: 96.0 per sample)
- **96,509 total words** (mean: 96.5, median: 81.0 per sample)
- **516,888 total characters** (mean: 516.9, median: 447.0 per sample)

Token, word, and character distributions are right-skewed, with most samples containing 0-20 tokens/words, and a secondary peak around 80-120 tokens.

### Performance Comparison

#### Training Dynamics

Both models show similar learning trajectories:

- **Training Loss**: Baseline achieves lower training loss (5.95 vs 6.05 at epoch 5), indicating better fit to training data
- **Validation Loss**: Baseline maintains lower validation loss (6.3 vs 6.7 at epoch 5), suggesting better generalization in terms of loss
- **Validation Accuracy**: Complex model achieves slightly higher validation accuracy (0.3024 vs 0.3022 at epoch 5) despite higher loss, indicating different loss-accuracy trade-offs
- **Learning Rate**: Both models use identical cosine annealing schedule (9.5×10⁻⁵ → 1.0×10⁻⁵)

#### Final Test Performance

| Model | Test Loss | Test Accuracy |
|-------|-----------|--------------|
| Baseline | 6.57 | 0.3600 |
| Complex | 6.83 | 0.3600 |

**Key Findings**:
1. **Identical accuracy** despite different loss values suggests the complex model maintains competitive predictive performance
2. **Higher loss** for complex model may indicate different loss landscape or regularization effects from complex operations
3. **Similar convergence** patterns suggest both architectures learn effectively on this task

### Phase Preservation Analysis

The complex model's modReLU activation demonstrates expected behavior:

1. **Magnitude Distribution**: Right-skewed distribution peaking around 0.75-1.0, consistent with ReLU-like activation on magnitudes
2. **Phase Distribution**: Uniform distribution across [-π, π], confirming phase information is preserved throughout the network
3. **Complex Plane**: Points distributed across all quadrants, with magnitude-dependent coloring showing rotational structure
4. **Phase-Magnitude Independence**: Scatter plot shows no correlation between phase and magnitude, as expected for modReLU

These observations validate that the complex-valued activation successfully preserves phase information while applying nonlinearity to magnitude, a key design goal.

### Architecture Comparison

Both models share identical transformer architecture:
- **3 transformer blocks** with multi-head attention (4 heads) and feed-forward networks
- **Embedding layers**: Token and positional embeddings (128-dim)
- **Key Difference**: Baseline uses GELU in FFN; Complex uses modReLU in complex-valued FFN

The architecture visualizations confirm proper implementation of both variants and show the nested structure of transformer blocks.

### Discussion

**On Standard Text Tasks**: The results show that complex-valued activations can achieve comparable performance to standard transformers on language modeling. The slight accuracy advantage of the complex model, despite higher loss, suggests potential benefits in certain prediction scenarios.

**Limitations**: This is a small-scale experiment (1,000 samples, 5 epochs). Full evaluation would require:
- Larger datasets and longer training
- Tasks with explicit rotational/periodic structure
- More extensive hyperparameter tuning

**Future Directions**: The phase preservation demonstrated here suggests complex activations may be particularly beneficial for:
- Audio/signal processing tasks
- Quantum state modeling
- Tasks with inherent rotational symmetries
- Periodic pattern recognition

## 🧪 Running Tests

Test the model implementations:

```bash
# Run all tests
pytest test_models.py -v

# Run specific test
pytest test_models.py::test_modrelu_basic -v
```

Tests verify:
- modReLU phase preservation
- Model forward passes
- Gradient flow
- Shape consistency
- Parameter counts

## 📁 Project Structure

```
complex-value-activation/
├── models.py          # Model definitions (baseline & complex)
├── data.py            # Data loading from Hugging Face
├── train.py           # Training script
├── visualize.py       # Plotting utilities
├── test_models.py     # Test suite
├── requirements.txt   # Dependencies
├── README.md          # This file
├── docs/              # Documentation and example outputs
│   ├── README.md      # Documentation guide
│   └── examples/      # Example outputs from baseline run
│       ├── *.png      # Example visualizations
│       ├── *.json     # Example configs and results
│       └── *.pt       # Example trained models (one-time commit)
└── outputs/           # Generated outputs (created after training, gitignored)
    ├── config.json
    ├── results.json
    ├── dataset_statistics.png
    ├── baseline_model.pt
    ├── complex_model.pt
    └── ...            # Other training outputs
```

## 🔍 Technical Details

### modReLU Activation

The modReLU (modified ReLU) activation preserves phase while applying ReLU to magnitude:

```
modReLU(z) = ReLU(|z| + b) · e^(iθ)
```

Where:
- `z = re^(iθ)` is a complex number
- `|z|` is the magnitude
- `θ` is the phase
- `b` is a learnable bias (typically negative)

This ensures phase information is preserved through the network.

### Complex Feed-Forward Network

The ComplexFFN uses separate real and imaginary linear layers to approximate complex matrix multiplication:

```
(W_real + i·W_imag) · (x_real + i·x_imag) = 
    (W_real·x_real - W_imag·x_imag) + i·(W_real·x_imag + W_imag·x_real)
```

### Model Architecture

Both models use:
- Standard multi-head self-attention
- Layer normalization
- Residual connections
- Position embeddings

The key difference is in the feed-forward network:
- **Baseline**: Real-valued FFN with GELU
- **Complex**: Complex-valued FFN with modReLU

## 🎓 Expected Behavior

### On Standard Text Tasks

For general text modeling (like WikiText), you might see:
- **Similar performance**: Both models may perform similarly
- **Different learning dynamics**: Complex model might converge differently
- **Phase preservation**: Complex model maintains phase structure

### On Rotational/Periodic Tasks

For tasks with rotational patterns (future extension):
- **Better performance**: Complex model should outperform baseline
- **Faster convergence**: Phase preservation helps learning
- **Lower loss**: Better handling of periodic structures

## 🐛 Troubleshooting

### Out of Memory

Reduce model size:
```bash
python train.py --d_model 64 --n_layers 2 --batch_size 8
```

### Dataset Loading Issues

The script falls back to synthetic data if Hugging Face dataset fails. Check your internet connection or use:
```bash
python train.py --dataset <alternative-dataset>
```

**Note**: When using WikiText or other datasets, please cite the original papers. See the References section for proper citations.

### MPS (Apple Silicon) Issues

If you encounter MPS errors, use CPU:
```bash
python train.py --device cpu
```

## 📚 References

### Datasets

- **WikiText Dataset**: Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). Pointer Sentinel Mixture Models. *arXiv preprint arXiv:1609.07843*. Available at: https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext-2

### Papers

- **Deep Complex Networks**: Trabelsi, C., Bilaniuk, O., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., ... & Pal, C. (2018). Deep complex networks. *arXiv preprint arXiv:1705.09792*. https://arxiv.org/abs/1705.09792

- **Complex-Valued Neural Networks (Book)**: Hirose, A. (2012). *Complex-valued neural networks* (2nd ed.). Springer Science & Business Media. https://doi.org/10.1007/978-3-642-27632-3

- **Complex-Valued Neural Networks - Theory and Analysis**: Abdalla, R. (2023). Complex-Valued Neural Networks - Theory and Analysis. *arXiv preprint arXiv:2312.06087*. https://arxiv.org/abs/2312.06087

- **Rotary Position Embeddings**: Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*. https://arxiv.org/abs/2104.09864

### Related Work

- **Complex-Valued Transformers**: Various extensions of transformers using complex-valued operations
- **Phase-Preserving Activations**: Research on activations that preserve phase information in neural networks

