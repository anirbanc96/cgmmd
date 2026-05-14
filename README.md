# One-shot Conditional Sampling: MMD meets Nearest Neighbors

[![Paper](https://img.shields.io/badge/arXiv-2510.11853-b31b1b.svg)](https://arxiv.org/abs/2509.25507)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the experimental code for the paper **[*One-shot Conditional Sampling: MMD meets Nearest Neighbors*](https://arxiv.org/abs/2509.25507)**.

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

## Core Requirements

```
torch
torchvision
numpy
scikit-learn
matplotlib
tqdm
torch-ema
```
Additional requirements and dependencies are specified within each folder/notebook. Some experiment directories contain their own `requirements.txt`.

## Usage

Each experiment is self-contained as a Jupyter notebook (`experiment.ipynb`) or runnable via:

```bash
python runner.py
```

from within the relevant experiment directory.
