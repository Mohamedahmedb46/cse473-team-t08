"""Registry mapping a model type (the `model` column of results/checkpoints.csv)
to the function that evaluates a checkpoint of that type.

Each model family registers one evaluator next to its own code:

    from src.evaluation.registry import register_evaluator

    @register_evaluator("vae")
    def evaluate_vae(checkpoint_path, split, subset) -> dict[str, float]:
        ...  # load weights, run on `split` of the subset, return metrics

scripts/evaluate_checkpoint.py then evaluates any listed checkpoint with one
command, which is what the oral assessment may ask you to do.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.data.dataset import Subset

Evaluator = Callable[[Path, str, Subset], dict[str, Any]]

_EVALUATORS: dict[str, Evaluator] = {}


def register_evaluator(model_type: str) -> Callable[[Evaluator], Evaluator]:
    def deco(fn: Evaluator) -> Evaluator:
        _EVALUATORS[model_type] = fn
        return fn

    return deco


def get_evaluator(model_type: str) -> Evaluator:
    if model_type not in _EVALUATORS:
        known = ", ".join(sorted(_EVALUATORS)) or "none registered yet"
        raise KeyError(
            f"no evaluator registered for model type {model_type!r} (known: {known}). "
            "Register one with @register_evaluator and import its module in "
            "scripts/evaluate_checkpoint.py."
        )
    return _EVALUATORS[model_type]
