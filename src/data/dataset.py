"""Loading the processed subset (images.npz) and per-split access.

images.npz is produced by src/data/build_subset.py and holds:
    images (N, 64, 64, 3) uint8, labels (N,) int64, split (N,) '<U5'
    with split in {"train", "val", "test"}.
Load it fully into memory (it is ~140 MB): do not read single files from Drive.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class Subset:
    images: np.ndarray  # (N, H, W, 3) uint8
    labels: np.ndarray  # (N,) int64
    split: np.ndarray  # (N,) str

    def rows(self, name: str) -> np.ndarray:
        """Row indices (into images.npz) of one split, in file order."""
        if name not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {name!r}")
        return np.flatnonzero(self.split == name)

    def get(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        idx = self.rows(name)
        return self.images[idx], self.labels[idx]

    def counts(self) -> dict[str, dict[int, int]]:
        """Images per class per split (Table 1.1)."""
        return {
            s: {int(c): int(((self.split == s) & (self.labels == c)).sum())
                for c in np.unique(self.labels)}
            for s in SPLITS
        }


def load_subset(npz_path: Path | str) -> Subset:
    with np.load(npz_path) as z:
        return Subset(images=z["images"], labels=z["labels"], split=z["split"])


def train_mean_std(subset: Subset) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean/std in [0, 1] units, fitted on TRAIN only.

    The protocol says everything that is fitted (normalisation included) must
    use TRAIN only.
    """
    x, _ = subset.get("train")
    x = x.astype(np.float64) / 255.0
    return x.mean(axis=(0, 1, 2)), x.std(axis=(0, 1, 2))


def load_class_names(classes_file: Path | str = "configs/classes.yaml") -> list[str]:
    """Class names ordered by label number (index == label)."""
    with open(classes_file) as f:
        classes = yaml.safe_load(f)["classes"]
    names = [""] * len(classes)
    for c in classes:
        names[c["label"]] = c["name"]
    return names
