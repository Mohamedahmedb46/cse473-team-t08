"""Augmentation shared by every image-trained classifier (agree the exact recipe with the team).

Works on a float tensor batch (B, 3, H, W) in [0, 1]: random horizontal flip plus a random
shift of up to `max_shift` pixels (reflect padding). Pass a torch.Generator to make it
reproducible.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def augment_batch(x: torch.Tensor, generator: torch.Generator | None = None,
                  max_shift: int = 4) -> torch.Tensor:
    b, _, h, w = x.shape
    flip = torch.rand(b, generator=generator) < 0.5
    x = torch.where(flip.view(b, 1, 1, 1).to(x.device), x.flip(3), x)
    if max_shift <= 0:
        return x
    padded = F.pad(x, (max_shift,) * 4, mode="reflect")
    dy = torch.randint(0, 2 * max_shift + 1, (b,), generator=generator)
    dx = torch.randint(0, 2 * max_shift + 1, (b,), generator=generator)
    out = torch.empty_like(x)
    for i in range(b):
        out[i] = padded[i, :, dy[i]:dy[i] + h, dx[i]:dx[i] + w]
    return out
