# SimCLR for ECG Arrhythmia Classification

Self-supervised contrastive learning implementation for ECG time-series classification using SimCLR.

## Overview

This project implements:
- **SimCLR pre-training** on MIT-BIH ECG data using NT-Xent (InfoNCE) loss
- **1D-ResNet encoder** for feature extraction
- **Signal augmentations**: time warping, Gaussian noise, amplitude scaling, time shift
- **Linear probe fine-tuning** with varying label fractions (1%, 10%, 50%, 100%)
- **Supervised baseline** for comparison

## Dataset

MIT-BIH Arrhythmia Database from Kaggle:
```bash
kaggle datasets download -d shmuelin/mitbih-dataset
```

Or use CSV version from:
- `mitbih_train.csv` and `mitbih_test.csv` (if available)

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Configure Kaggle API
# Place kaggle.json in ~/.kaggle/ or set environment variables
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_key"

# Run the notebook
jupyter notebook simclr_ecg_classification.ipynb
```

## Architecture

### 1D-ResNet Encoder
- 4 residual blocks with [64, 128, 256, 512] channels
- Projection head: 512 → 256 → 128 (for contrastive learning)

### Augmentations
- Time warping (cubic spline)
- Gaussian noise (configurable SNR)
- Amplitude scaling
- Time shift (circular)

### Loss Function
NT-Xent (Normalized Temperature-scaled Cross Entropy) with temperature=0.5

## Results

The notebook benchmarks label efficiency by comparing SimCLR fine-tuning against fully supervised baseline across different label fractions.

## Files

- `simclr_ecg_classification.ipynb` - Main implementation
- `requirements.txt` - Python dependencies
- `simclr_pretrained.pth` - Pre-trained encoder (generated)
- `results_comparison.png` - Performance plots (generated)
