import torch
from torch import nn


class Autoencoder(nn.Module):
    """64x64 RGB -> latent vector -> 64x64 RGB."""
    def __init__(self, latent_dim=64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),   # 32 x 32 x 32
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),  # 64 x 16 x 16
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(), # 128 x 8 x 8
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),# 256 x 4 x 4
        )
        self.to_latent = nn.Linear(256 * 4 * 4, latent_dim)
        self.from_latent = nn.Linear(latent_dim, 256 * 4 * 4)
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )

    def encode(self, x):
        return self.to_latent(self.encoder_conv(x).flatten(1))

    def decode(self, z):
        x = torch.relu(self.from_latent(z)).reshape(-1, 256, 4, 4)
        return self.decoder_conv(x)

    def forward(self, x):
        return self.decode(self.encode(x))


if __name__ == '__main__':
    for latent in (16, 64, 256):
        model = Autoencoder(latent)
        x = torch.rand(2, 3, 64, 64)
        z = model.encode(x)
        y = model(x)
        print(f'latent={latent}: input={tuple(x.shape)}, latent={tuple(z.shape)}, output={tuple(y.shape)}, parameters={sum(p.numel() for p in model.parameters())}')
        assert y.shape == x.shape and z.shape == (2, latent)
