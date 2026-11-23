"""Seeding for reproducible runs."""
from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed python, numpy and (if installed) torch.

    deterministic=True also asks cuDNN for deterministic kernels. That can
    slow training down, so it is off by default; turn it on when you need a
    bit-for-bit reproducible number (e.g. for the oral assessment).
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
