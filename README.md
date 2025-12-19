# Complex-Valued Activation Transformer

A toy project exploring the use of **complex-valued activations** (specifically modReLU) in transformer models. This project compares standard real-valued transformers with complex-valued variants that preserve phase information, which can be beneficial for tasks involving rotational or periodic patterns.

## 🎯 Project Overview

This project implements and compares two transformer models:

1. **Baseline Transformer**: Standard transformer with GELU activation
2. **Complex Transformer**: Transformer with modReLU activation in feed-forward layers, preserving phase information

The key insight is that standard activations like ReLU or GELU operate on real numbers and can distort phase/rotational structure. Complex activations like modReLU preserve phase while applying nonlinearity to magnitude, potentially improving performance on tasks with periodic or rotational patterns.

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

**Note**: The default dataset is WikiText-2 (Merity et al., 2016), a collection of over 100 million tokens extracted from Wikipedia articles. It's commonly used for language modeling benchmarks. See the References section for citation details.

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

After training, check the `outputs/` directory for:

### 1. Training Curves (`training_curves.png`)

Shows four plots:
- **Training Loss**: How loss decreases during training
- **Validation Loss**: Generalization performance
- **Validation Accuracy**: Prediction accuracy
- **Learning Rate**: LR schedule over epochs

**What to look for**: 
- Lower validation loss for complex model suggests better generalization
- Faster convergence indicates better learning dynamics

### 2. Phase Preservation (`phase_preservation.png`)

Visualizes how the complex model preserves phase:
- **Magnitude Distribution**: Shows ReLU-like activation on magnitudes
- **Phase Distribution**: Shows preserved phase information
- **Complex Plane**: Scatter plot in complex plane (colored by magnitude)
- **Phase vs Magnitude**: Relationship between phase and magnitude

**What to look for**:
- Phase should be well-distributed (not collapsed)
- Magnitude should show ReLU-like distribution
- Complex plane should show rotational structure

### 3. Model Comparison (`model_comparison.png`)

Bar charts comparing:
- Test loss (lower is better)
- Test accuracy (higher is better)

### 4. Results JSON (`results.json`)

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
└── outputs/           # Generated outputs (created after training)
    ├── config.json
    ├── results.json
    ├── baseline_model.pt
    ├── complex_model.pt
    ├── training_curves.png
    ├── phase_preservation.png
    └── model_comparison.png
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

- **WikiText Dataset**: Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). Pointer Sentinel Mixture Models. *arXiv preprint arXiv:1609.07843*. Available at: https://github.com/pytorch/examples/tree/main/word_language_model/data/wikitext

### Papers

- **Deep Complex Networks**: Trabelsi, C., Bilaniuk, O., Serdyuk, D., Subramanian, S., Santos, J. F., Mehri, S., ... & Pal, C. (2018). Deep complex networks. *arXiv preprint arXiv:1705.09792*. https://arxiv.org/abs/1705.09792

- **Complex-Valued Neural Networks**: Hirose, A. (2012). *Complex-valued neural networks*. Springer Science & Business Media.

- **Rotary Position Embeddings**: Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*. https://arxiv.org/abs/2104.09864

### Related Work

- **Complex-Valued Transformers**: Various extensions of transformers using complex-valued operations
- **Phase-Preserving Activations**: Research on activations that preserve phase information in neural networks

## 🤝 Contributing

This is a toy project for experimentation. Feel free to:
- Try different datasets
- Experiment with other complex activations
- Extend to other tasks (audio, quantum data, etc.)
- Improve visualizations

## 📝 License

This project is for educational/research purposes.

## 🙏 Acknowledgments

Based on the concept of complex-valued activations in transformers, exploring phase-preserving nonlinearities for better handling of rotational and periodic patterns in data.

---

**Happy Experimenting! 🚀**
