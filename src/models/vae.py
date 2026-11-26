"""Convolutional VAE: encoder, decoder, loss, and the ablation diagnostics
(active latent units, KL warm-up schedule). See docs/VAE Parameters -
Reference Notes for the concepts; this is the implementation.

Architecture (64x64x3 in/out, standard conv-stride-2 stack):
    encoder: 64 -> 32 -> 16 -> 8 -> 4 spatial, channels 32 -> 64 -> 128 -> 256,
             flatten, two linear heads -> mu, logvar (each length latent_size)
    decoder: linear z -> 256x4x4, four stride-2 transposed convs back to
             64x64x3, final sigmoid (images are scaled to [0, 1])

Likelihood / reconstruction term: we treat each pixel as an independent
Bernoulli (binary cross-entropy against images in [0,1]). This is the
standard choice for VAEs on [0,1]-scaled natural images; the alternative
(Gaussian likelihood / MSE) is equally defensible but changes the scale of
the reconstruction-vs-KL trade-off, so pick one and state it in the report.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

IMAGE_SIZE = 64
_ENCODER_CHANNELS = (32, 64, 128, 256)  # 64->32->16->8->4
_BOTTLENECK_SPATIAL = 4


@dataclass(frozen=True)
class VAEOutput:
    x_hat: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor


class Encoder(nn.Module):
    def __init__(self, latent_size: int, in_channels: int = 3):
        super().__init__()
        layers = []
        c_in = in_channels
        for c_out in _ENCODER_CHANNELS:
            layers += [
                nn.Conv2d(c_in, c_out, kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
            ]
            c_in = c_out
        self.conv = nn.Sequential(*layers)
        flat = _ENCODER_CHANNELS[-1] * _BOTTLENECK_SPATIAL * _BOTTLENECK_SPATIAL
        self.fc_mu = nn.Linear(flat, latent_size)
        self.fc_logvar = nn.Linear(flat, latent_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Mirrors the encoder exactly: 4 transposed-conv layers, each doubling the
    spatial size (4 -> 8 -> 16 -> 32 -> 64), matching the encoder's 4 halvings.
    """

    def __init__(self, latent_size: int, out_channels: int = 3):
        super().__init__()
        flat = _ENCODER_CHANNELS[-1] * _BOTTLENECK_SPATIAL * _BOTTLENECK_SPATIAL
        self.fc = nn.Linear(latent_size, flat)
        channels = list(reversed(_ENCODER_CHANNELS))  # e.g. 256, 128, 64, 32
        layers = []
        for i, c_in in enumerate(channels):
            is_last = i == len(channels) - 1
            c_out = out_channels if is_last else channels[i + 1]
            layers.append(nn.ConvTranspose2d(c_in, c_out, kernel_size=4, stride=2, padding=1))
            if not is_last:
                layers += [nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
        self.deconv = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, _ENCODER_CHANNELS[-1], _BOTTLENECK_SPATIAL, _BOTTLENECK_SPATIAL)
        return torch.sigmoid(self.deconv(h))


class ConvVAE(nn.Module):
    def __init__(self, latent_size: int = 32):
        super().__init__()
        self.latent_size = latent_size
        self.encoder = Encoder(latent_size)
        self.decoder = Decoder(latent_size)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> VAEOutput:
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return VAEOutput(x_hat=x_hat, mu=mu, logvar=logvar, z=z)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """Per-image KL( N(mu, exp(logvar)) || N(0, I) ), summed over latent dims.

    Closed form for two diagonal Gaussians: 0.5 * sum(mu^2 + var - 1 - logvar).
    Returns one value per image in the batch (mean it yourself for a scalar).
    """
    return 0.5 * torch.sum(mu.pow(2) + logvar.exp() - 1.0 - logvar, dim=1)


def reconstruction_loss(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
    """Per-image Bernoulli reconstruction loss (sum of per-pixel BCE), x in [0,1]."""
    return F.binary_cross_entropy(x_hat, x, reduction="none").flatten(1).sum(dim=1)


def vae_loss(x: torch.Tensor, out: VAEOutput, beta: float) -> dict[str, torch.Tensor]:
    """Mean-over-batch loss terms: recon, kl, elbo_beta1 (beta=1 always, for
    comparability across runs regardless of each run's own beta), and the
    training loss actually optimised (recon + beta * kl).
    """
    recon = reconstruction_loss(x, out.x_hat)
    kl = kl_divergence(out.mu, out.logvar)
    return {
        "recon": recon.mean(),
        "kl": kl.mean(),
        "elbo_beta1": (recon + kl).mean(),
        "loss": (recon + beta * kl).mean(),
    }


def kl_warmup_beta(step: int, target_beta: float, warmup_steps: int) -> float:
    """Linear ramp of the effective beta from 0 to target_beta over warmup_steps.

    warmup_steps <= 0 disables warm-up (beta is target_beta from step 0).
    """
    if warmup_steps <= 0:
        return target_beta
    return target_beta * min(1.0, step / warmup_steps)


@torch.no_grad()
def active_latent_units(mu: torch.Tensor, threshold: float = 0.01) -> dict:
    """Per the brief: a latent dimension is active if the variance of its
    posterior mean (mu) over the VAL images exceeds `threshold`.

    `mu` is (N, latent_size) -- the encoder's mu output for every VAL image.
    Returns the count, the total latent size, and the per-dimension variances
    (useful for debugging which dimensions collapsed).
    """
    var = mu.var(dim=0, unbiased=True)
    active = var > threshold
    return {
        "active_units": int(active.sum().item()),
        "latent_size": int(mu.shape[1]),
        "unit_variances": var.tolist(),
    }
