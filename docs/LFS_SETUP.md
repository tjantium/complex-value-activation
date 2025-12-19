# Git LFS Setup for Model Weights

This repository uses **Git Large File Storage (LFS)** to handle model weight files that exceed GitHub's 50MB recommendation.

## Current Setup

Model weights in `docs/examples/` are tracked with Git LFS:
- `baseline_model.pt` (~52MB)
- `complex_model.pt` (~51MB)

## For Contributors

### Installing Git LFS

If you don't have Git LFS installed:

```bash
# macOS (using Homebrew)
brew install git-lfs

# Linux
sudo apt-get install git-lfs  # Debian/Ubuntu
sudo yum install git-lfs        # CentOS/RHEL

# Windows
# Download from https://git-lfs.github.com/
```

### Initial Setup (One-Time)

```bash
# Install Git LFS
git lfs install

# Pull LFS files
git lfs pull
```

### Cloning the Repository

When cloning this repository, Git LFS files are automatically downloaded:

```bash
git clone <repository-url>
cd complex-value-activation
# LFS files are automatically pulled
```

If you need to manually pull LFS files:

```bash
git lfs pull
```

## How It Works

- **Small files** (PNGs, JSONs): Stored normally in Git
- **Large files** (`.pt` model weights): Stored in Git LFS
- **Future outputs**: Files in `outputs/` remain gitignored (not tracked)

## Verifying LFS Files

Check which files are tracked by LFS:

```bash
git lfs ls-files
```

## Troubleshooting

If you see warnings about large files:

1. **Ensure Git LFS is installed**: `git lfs version`
2. **Re-initialize LFS**: `git lfs install`
3. **Re-track files**: 
   ```bash
   git rm --cached docs/examples/*.pt
   git add docs/examples/*.pt
   ```

## Benefits

- ✅ No GitHub warnings about large files
- ✅ Efficient storage and transfer
- ✅ Automatic handling for contributors
- ✅ Model weights remain accessible for documentation

