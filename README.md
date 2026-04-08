# Generative Adversarial Networks (GANs)

## A PyTorch Implementation of Various GAN Architectures for Image Generation

![GANs](https://miro.medium.com/v2/resize:fit:1400/1*b13f_e_7i5f5s7_j5l_s_g.png)

This repository provides a comprehensive collection of Generative Adversarial Network (GAN) implementations using PyTorch. It aims to serve as a practical resource for researchers and practitioners interested in image generation, style transfer, and other generative tasks. Each GAN architecture is implemented with clarity, modularity, and reproducibility in mind, allowing for easy experimentation and extension.

## Features

- **Multiple GAN Architectures**: Implementations of popular GANs including DCGAN, WGAN, CycleGAN, StyleGAN, and more.
- **PyTorch Native**: Leverages PyTorch for dynamic computation graphs and GPU acceleration.
- **Modular Components**: Reusable generator and discriminator modules, loss functions, and training utilities.
- **Dataset Integration**: Examples for training on common image datasets (e.g., MNIST, CelebA, LSUN).
- **Visualization Tools**: Utilities for visualizing generated images and monitoring training progress.
- **Configuration Management**: Easy-to-use configuration files for managing hyperparameters and model settings.

## Installation

To get started with the GANs repository, clone it and install the required dependencies:

```bash
git clone https://github.com/Menth1996/generative-adversarial-networks.git
cd generative-adversarial-networks
pip install -r requirements.txt
```

## Usage

### Training a DCGAN on MNIST

```python
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.dcgan import Generator, Discriminator
from utils.train import train_gan

# Hyperparameters
latent_dim = 100
image_size = 64
num_epochs = 50
batch_size = 128
lr = 0.0002

# Data loading
transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
dataset = datasets.MNIST(root=".", train=True, download=True, transform=transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# Initialize models
generator = Generator(latent_dim, 1, 64)
discriminator = Discriminator(1, 64)

# Optimizers
optimizer_g = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
optimizer_d = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))

# Train the GAN
train_gan(generator, discriminator, dataloader, optimizer_g, optimizer_d, latent_dim, num_epochs)

print("DCGAN training complete!")
```

## Project Structure

```
generative-adversarial-networks/
├── models/
│   ├── __init__.py
│   ├── dcgan.py              # Deep Convolutional GAN implementation
│   ├── wgan.py               # Wasserstein GAN implementation
│   └── stylegan.py           # StyleGAN (simplified) implementation
├── data/
│   └── .gitkeep              # Placeholder for datasets
├── utils/
│   ├── __init__.py
│   ├── train.py              # Training loop and utility functions
│   └── visualize.py          # Image visualization tools
├── configs/
│   └── dcgan_config.yaml     # Configuration for DCGAN
├── results/
│   └── .gitkeep              # Placeholder for generated images
├── tests/
│   └── test_gans.py          # Unit tests for GAN components
├── requirements.txt          # Python dependencies
├── README.md                 # Project overview and documentation
└── LICENSE                   # License file
```

## Contributing

We welcome contributions! Please see `CONTRIBUTING.md` for guidelines on how to submit pull requests, report bugs, and suggest new features.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
