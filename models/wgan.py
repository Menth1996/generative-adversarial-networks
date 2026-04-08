import torch.nn as nn

class Critic(nn.Module):
    def __init__(self, num_channels, feature_maps_d):
        super(Critic, self).__init__()
        self.main = nn.Sequential(
            # input is (num_channels) x 64 x 64
            nn.Conv2d(num_channels, feature_maps_d, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (feature_maps_d) x 32 x 32
            nn.Conv2d(feature_maps_d, feature_maps_d * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_d * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (feature_maps_d*2) x 16 x 16
            nn.Conv2d(feature_maps_d * 2, feature_maps_d * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_d * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (feature_maps_d*4) x 8 x 8
            nn.Conv2d(feature_maps_d * 4, feature_maps_d * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_d * 8),
            nn.LeakyReLU(0.2, inplace=True),
            # state size. (feature_maps_d*8) x 4 x 4
            nn.Conv2d(feature_maps_d * 8, 1, 4, 1, 0, bias=False),
            # nn.Sigmoid() # WGAN does not use sigmoid on output
        )

    def forward(self, input):
        return self.main(input).view(-1, 1).squeeze(1)

class GeneratorWGAN(nn.Module):
    def __init__(self, latent_dim, num_channels, feature_maps_g):
        super(GeneratorWGAN, self).__init__()
        self.main = nn.Sequential(
            # input is Z, going into a convolution
            nn.ConvTranspose2d(latent_dim, feature_maps_g * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(feature_maps_g * 8),
            nn.ReLU(True),
            # state size. (feature_maps_g*8) x 4 x 4
            nn.ConvTranspose2d(feature_maps_g * 8, feature_maps_g * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_g * 4),
            nn.ReLU(True),
            # state size. (feature_maps_g*4) x 8 x 8
            nn.ConvTranspose2d(feature_maps_g * 4, feature_maps_g * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_g * 2),
            nn.ReLU(True),
            # state size. (feature_maps_g*2) x 16 x 16
            nn.ConvTranspose2d(feature_maps_g * 2, feature_maps_g, 4, 2, 1, bias=False),
            nn.BatchNorm2d(feature_maps_g),
            nn.ReLU(True),
            # state size. (feature_maps_g) x 32 x 32
            nn.ConvTranspose2d(feature_maps_g, num_channels, 4, 2, 1, bias=False),
            nn.Tanh()
            # state size. (num_channels) x 64 x 64
        )

    def forward(self, input):
        return self.main(input)
