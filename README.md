# CGMMD

Code for conditional generative modeling experiments using MMD-based training.

## Structure

```
├── MNIST Digit Generation/       # Class-conditional generation on MNIST
├── MNIST Denoising/              # Image denoising on MNIST
├── MNIST Super Resolution/       # Super resolution on MNIST
├── FMNIST inpainting/            # Inpainting on Fashion-MNIST
├── CelebHQ Denoising/            # Image denoising on CelebA-HQ
├── STL10 Super Resolution/       # Super resolution on STL-10
├── CNF Comparison/               # Comparison with normalizing flows (2D)
├── DDPM Comparison/              # Comparison with diffusion models (2D)
├── Conditional Bivariate Sampling/  # Conditional 2D sampling
└── Ablation/                     # Ablation studies
```

## Requirements

```
torch
torchvision
numpy
scikit-learn
matplotlib
tqdm
torch-ema
```

Some experiment directories contain their own `requirements.txt`.

## Usage

Each experiment is self-contained as a Jupyter notebook (`experiment.ipynb`) or runnable via:

```bash
python runner.py
```

from within the relevant experiment directory.
