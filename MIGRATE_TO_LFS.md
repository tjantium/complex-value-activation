# Migrating Model Weights to Git LFS

## What Happened

GitHub warned that model weight files exceed the 50MB recommendation:
- `baseline_model.pt` (51.62 MB)
- `complex_model.pt` (50.88 MB)

## Solution: Git LFS

We've set up Git Large File Storage (LFS) to handle these files properly.

## Migration Steps

The files have been migrated to LFS. To complete the migration, commit and push:

```bash
# Stage all changes (LFS files, .gitattributes, documentation)
git add .

# Commit the migration
git commit -m "chore: Migrate model weights to Git LFS

- Set up Git LFS for docs/examples/*.pt files
- Migrate baseline_model.pt and complex_model.pt to LFS
- Add LFS setup documentation
- Update .gitignore and commit instructions

This resolves GitHub warnings about large files (>50MB)."

# Push to repository (LFS files will be uploaded automatically)
git push
```

## What Changed

1. **Created `.gitattributes`**: Tells Git to use LFS for model weights
2. **Migrated files**: Model weights are now tracked by LFS
3. **Added documentation**: `docs/LFS_SETUP.md` explains LFS usage
4. **Updated `.gitignore`**: Added note about LFS tracking

## After Migration

- ✅ No more GitHub warnings about large files
- ✅ Model weights stored efficiently in LFS
- ✅ Automatic handling for future contributors
- ✅ Files remain accessible and downloadable

## For Contributors

After cloning, LFS files are automatically downloaded. If needed:

```bash
git lfs pull
```

See `docs/LFS_SETUP.md` for detailed instructions.

