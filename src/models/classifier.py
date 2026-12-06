"""Encoder + classification head, shared by the fine-tuned model and the supervised baseline.

The encoder has exactly the layout of Marwan's autoencoder (autoencoder.py): four stride-2
convolutions then a linear layer to `latent_dim` values, with NO activation on the latent.
Layer names (`encoder_conv`, `to_latent`) match his checkpoint so the pretrained weights load
directly. Fine-tuning = `load_ae_encoder_weights(...)`; the supervised baseline = skip that
call (random init) and keep everything else identical.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

NUM_CLASSES = 10


class Encoder(nn.Module):
    def __init__(self, latent_dim: int = 256):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder_conv = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
        )
        self.to_latent = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.to_latent(self.encoder_conv(x).flatten(1))


def make_head(kind: str, latent_dim: int, hidden: int = 128, dropout: float = 0.0,
              num_classes: int = NUM_CLASSES) -> nn.Module:
    if kind == "linear":
        return nn.Linear(latent_dim, num_classes)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(latent_dim, hidden), nn.ReLU(),
                             nn.Dropout(dropout), nn.Linear(hidden, num_classes))
    raise ValueError(f"head must be 'linear' or 'mlp', got {kind!r}")


class EncoderClassifier(nn.Module):
    def __init__(self, latent_dim: int = 256, head: str = "mlp", hidden: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.head = make_head(head, latent_dim, hidden, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))


def load_ae_encoder_weights(model: EncoderClassifier, ckpt_path: Path | str,
                            map_location="cpu") -> int:
    """Copy the encoder weights out of an autoencoder checkpoint (decoder ignored).

    Returns the number of tensors loaded. Raises if the latent size does not match.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=True)
    state = ckpt["model_state_dict"]
    if ckpt.get("latent_dim") not in (None, model.encoder.latent_dim):
        raise ValueError(f"checkpoint latent_dim={ckpt['latent_dim']} but model has "
                         f"{model.encoder.latent_dim}")
    enc = {k: v for k, v in state.items() if k.startswith(("encoder_conv.", "to_latent."))}
    missing = model.encoder.load_state_dict(enc, strict=True)
    del missing
    return len(enc)
