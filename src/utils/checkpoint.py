"""Resumable checkpoints (Colab sessions can die at any time).

A checkpoint holds everything needed to continue training exactly where it
stopped: model weights, optimiser state, learning-rate-schedule state, the
epoch and step counters, and the RNG states. Writes are atomic (temp file +
rename) so a session killed mid-save never leaves a corrupt "latest" file.

torch is imported lazily so the rest of the repo works without it.
"""
from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np

_CKPT_RE = re.compile(r"step_(\d+)\.pt$")


def _torch():
    import torch

    return torch


def checkpoint_path(directory: Path | str, step: int) -> Path:
    return Path(directory) / f"step_{step:09d}.pt"


def save_checkpoint(
    directory: Path | str,
    *,
    model,
    optimizer=None,
    scheduler=None,
    epoch: int,
    step: int,
    extra: dict[str, Any] | None = None,
    keep_last: int = 2,
) -> Path:
    """Write directory/step_<step>.pt atomically and prune older ones."""
    torch = _torch()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "step": step,
        "extra": extra or {},
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    final = checkpoint_path(directory, step)
    tmp = final.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    os.replace(tmp, final)

    if keep_last > 0:
        for old in sorted(_list_checkpoints(directory))[:-keep_last]:
            old.unlink(missing_ok=True)
    return final


def _list_checkpoints(directory: Path) -> list[Path]:
    return [p for p in directory.glob("step_*.pt") if _CKPT_RE.search(p.name)]


def latest_checkpoint(directory: Path | str) -> Path | None:
    directory = Path(directory)
    if not directory.is_dir():
        return None
    found = _list_checkpoints(directory)
    if not found:
        return None
    return max(found, key=lambda p: int(_CKPT_RE.search(p.name).group(1)))


def load_checkpoint(
    path: Path | str,
    *,
    model,
    optimizer=None,
    scheduler=None,
    map_location="cpu",
    restore_rng: bool = True,
) -> dict[str, Any]:
    """Restore state in place and return the metadata (epoch, step, extra)."""
    torch = _torch()
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"])
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None and state.get("scheduler") is not None:
        scheduler.load_state_dict(state["scheduler"])
    if restore_rng and state.get("rng"):
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            # map_location may have moved these to the GPU; PyTorch needs them on the CPU
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])
    return {"epoch": state["epoch"], "step": state["step"], "extra": state["extra"]}


def resume_if_possible(directory: Path | str, **kwargs) -> dict[str, Any] | None:
    """Load the newest checkpoint in `directory` if there is one, else return None."""
    path = latest_checkpoint(directory)
    if path is None:
        return None
    return load_checkpoint(path, **kwargs)
