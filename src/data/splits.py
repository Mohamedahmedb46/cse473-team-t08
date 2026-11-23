"""Stratified TRAIN/VAL split logic.

Per the project brief: hold out a stratified 10% VAL split of the training
images of each class; the rest is TRAIN. The split is drawn with a fixed
seed so it is reproducible from the raw files.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class TrainValSplit:
    train_indices: list[int]
    val_indices: list[int]


def stratified_label_subset(labels, fraction: float, seed: int) -> list[int]:
    """Indices of a class-stratified `fraction` of `labels` (e.g. 10 % of TRAIN labels).

    Used for the label-efficiency experiments: draw it ONCE with a fixed seed,
    save it as an index file, and reuse the same file for every model and in
    Milestone 2. Each class contributes round(n_c * fraction) items (at least 1).
    """
    by_class: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        by_class.setdefault(int(c), []).append(i)

    chosen: list[int] = []
    for c in sorted(by_class):
        members = by_class[c]
        k = min(len(members), max(1, round(len(members) * fraction)))
        rng = random.Random(seed * 1000 + c)
        chosen.extend(rng.sample(members, k))
    return sorted(chosen)


def stratified_train_val_split(
    n_items: int,
    val_fraction: float,
    seed: int,
) -> TrainValSplit:
    """Split a list of n_items (all belonging to one class) into TRAIN/VAL.

    VAL gets round(n_items * val_fraction) items (at least 1 if n_items > 0
    and val_fraction > 0), chosen uniformly at random with a fixed seed.
    Call once per class to get a stratified split overall.
    """
    if n_items <= 0:
        return TrainValSplit([], [])

    rng = random.Random(seed)
    indices = list(range(n_items))
    rng.shuffle(indices)

    n_val = round(n_items * val_fraction)
    if val_fraction > 0:
        n_val = max(1, n_val)
    n_val = min(n_val, n_items)

    val_indices = sorted(indices[:n_val])
    train_indices = sorted(indices[n_val:])
    return TrainValSplit(train_indices=train_indices, val_indices=val_indices)
