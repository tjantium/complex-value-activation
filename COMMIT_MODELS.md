# Committing Model Weights (One-Time)

This document explains how to commit model weights to the repository as a one-time operation for documentation purposes.

## Why Commit Model Weights?

Model weights are typically gitignored because they are large binary files. However, for this toy project, we include example trained models in `docs/examples/` to:
- Demonstrate the project works end-to-end
- Allow others to inspect trained models
- Provide reproducibility for the baseline experiment

## Files to Commit

The following files in `docs/examples/` are set up to be committed:
- `baseline_model.pt` (~52MB)
- `complex_model.pt` (~51MB)
- All visualization PNGs
- All JSON configuration and results files

## How to Commit

Run these commands to commit the model weights and documentation:

```bash
# Add the docs folder (model weights and examples)
git add docs/

# Add the updated .gitignore (allows docs/examples/*.pt)
git add .gitignore

# Commit with a descriptive message
git commit -m "docs: Add example outputs and trained model weights

- Add example visualizations (training curves, phase preservation, etc.)
- Include trained baseline and complex model weights for reproducibility
- Add docs/README.md explaining the example outputs
- Update .gitignore to allow model weights in docs/examples/"

# Push to repository
git push
```

## Important Notes

1. **One-Time Only**: Model weights are only committed in `docs/examples/`. Future training runs will still be gitignored in `outputs/`.

2. **Large Files**: These are ~100MB total. If using GitHub, ensure your repository can handle this size.

3. **Git LFS (Recommended)**: Model weights are tracked with Git LFS to handle files over 50MB. This is already set up:
   ```bash
   # Already configured - model weights in docs/examples/ are tracked by LFS
   git lfs track "docs/examples/*.pt"
   ```

4. **Alternative**: If you prefer not to commit model weights, you can:
   - Use GitHub Releases to attach model weights
   - Use a cloud storage service (Google Drive, Dropbox) and link in README
   - Use model hosting services (Hugging Face Model Hub)

## Current Status

The `.gitignore` file has been updated to:
- ✅ Ignore `*.pt` files globally
- ✅ Allow `docs/examples/*.pt` files (exception)
- ✅ Ignore `outputs/` directory (training outputs)
- ✅ Allow `docs/examples/*.png` and `docs/examples/*.json` (exceptions)

