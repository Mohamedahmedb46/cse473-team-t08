"""Evaluator for 'vae' checkpoints, registered for scripts/evaluate_checkpoint.py.

Importing this module registers it: add
    import src.evaluation.vae_evaluator  # noqa: F401
to scripts/evaluate_checkpoint.py once you start registering checkpoints with
model type "vae".
"""
from __future__ import annotations

from pathlib import Path

import torch

from src.data.dataset import Subset
from src.evaluation.registry import register_evaluator
from src.models.vae import ConvVAE
from src.training.train_vae import evaluate_on_val


@register_evaluator("vae")
def evaluate_vae(checkpoint_path: Path, split: str, subset: Subset) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    latent_size = state["model"]["encoder.fc_mu.weight"].shape[0]
    model = ConvVAE(latent_size=latent_size).to(device)
    model.load_state_dict(state["model"])
    images, _ = subset.get(split)
    return evaluate_on_val(model, images, device)
