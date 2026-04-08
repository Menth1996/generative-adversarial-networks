import torch
import torch.nn as nn
import torch.nn.functional as F

class EqualizedLinear(nn.Module):
    def __init__(self, in_dim, out_dim, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim) / torch.sqrt(torch.tensor(in_dim, dtype=torch.float32)))
        self.bias = nn.Parameter(torch.zeros(out_dim)) if bias else None

    def forward(self, x):
        return F.linear(x, self.weight, self.bias)

class EqualizedConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size) / torch.sqrt(torch.tensor(in_channels * kernel_size * kernel_size, dtype=torch.float32)))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.stride = stride
        self.padding = padding

    def forward(self, x):
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding)

class GeneratorBlock(nn.Module):
    def __init__(self, in_channels, out_channels, latent_dim):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv1 = EqualizedConv2d(in_channels, out_channels, 3, padding=1)
        self.adain1 = AdaIN(out_channels, latent_dim)
        self.lrelu = nn.LeakyReLU(0.2)

    def forward(self, x, latent_w):
        x = self.upsample(x)
        x = self.conv1(x)
        x = self.adain1(x, latent_w)
        x = self.lrelu(x)
        return x

class AdaIN(nn.Module):
    def __init__(self, num_features, latent_dim):
        super().__init__()
        self.norm = nn.InstanceNorm2d(num_features)
        self.style_scale_transform = EqualizedLinear(latent_dim, num_features)
        self.style_bias_transform = EqualizedLinear(latent_dim, num_features)

    def forward(self, x, latent_w):
        normalized_x = self.norm(x)
        style_scale = self.style_scale_transform(latent_w).unsqueeze(2).unsqueeze(3)
        style_bias = self.style_bias_transform(latent_w).unsqueeze(2).unsqueeze(3)
        return style_scale * normalized_x + style_bias

class StyleGANGenerator(nn.Module):
    def __init__(self, latent_dim, num_channels, img_size, num_layers):
        super().__init__()
        self.latent_dim = latent_dim
        self.img_size = img_size

        self.mapping_network = nn.Sequential(
            EqualizedLinear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2),
            EqualizedLinear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2),
            EqualizedLinear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2),
            EqualizedLinear(latent_dim, latent_dim),
            nn.LeakyReLU(0.2),
        )

        self.initial_block = nn.Parameter(torch.randn(1, latent_dim, 4, 4))
        self.initial_adain = AdaIN(latent_dim, latent_dim)
        self.initial_conv = EqualizedConv2d(latent_dim, latent_dim, 3, padding=1)

        self.blocks = nn.ModuleList()
        in_channels = latent_dim
        for i in range(num_layers):
            out_channels = min(512, latent_dim * (2**(i+1)))
            self.blocks.append(GeneratorBlock(in_channels, out_channels, latent_dim))
            in_channels = out_channels

        self.to_rgb = EqualizedConv2d(in_channels, num_channels, 1)

    def forward(self, z):
        latent_w = self.mapping_network(z)

        x = self.initial_block.repeat(z.shape[0], 1, 1, 1)
        x = self.initial_adain(x, latent_w)
        x = self.initial_conv(x)
        x = F.leaky_relu(x, 0.2)

        for block in self.blocks:
            x = block(x, latent_w)

        return torch.tanh(self.to_rgb(x))
