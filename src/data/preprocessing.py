"""Image loading and preprocessing for the Team T08 ImageNet subset.

Resizing/cropping method (documented per the project brief's requirement to
"choose and document the resizing and cropping method"):

1. Convert to RGB (handles grayscale, CMYK and palette source images).
2. Resize so the shorter side equals `resize_shorter_to` (default 64),
   preserving aspect ratio, using a high-quality (Lanczos) filter.
3. Center-crop to exactly `size` x `size` (default 64x64).

This is the standard "resize-then-center-crop" recipe used for ImageNet
classifiers, adapted to a fixed 64x64 output. It keeps the full shorter
dimension (no content is squeezed) and crops symmetrically rather than
stretching the image to a square, which would distort aspect ratio.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


@dataclass(frozen=True)
class PreprocessResult:
    array: np.ndarray | None  # HxWx3 uint8, or None if the file was rejected
    rejected_reason: str | None = None


def load_and_preprocess(
    path: Path | str,
    size: int = 64,
    resize_shorter_to: int = 64,
) -> PreprocessResult:
    """Load one image file and convert it to a size x size x 3 uint8 array.

    Returns a PreprocessResult with array=None and a reason string if the
    file could not be read or decoded, so the caller can log it as a
    rejected file (see project brief, Table 1.1: "files converted or
    rejected and why").
    """
    path = Path(path)
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")  # handles grayscale ("L"), CMYK, palette, RGBA

            w, h = im.size
            if w == 0 or h == 0:
                return PreprocessResult(None, "zero-sized image")

            # Step 1: resize shorter side to `resize_shorter_to`, keep aspect ratio.
            if w <= h:
                new_w = resize_shorter_to
                new_h = max(resize_shorter_to, round(h * resize_shorter_to / w))
            else:
                new_h = resize_shorter_to
                new_w = max(resize_shorter_to, round(w * resize_shorter_to / h))
            im = im.resize((new_w, new_h), Image.LANCZOS)

            # Step 2: center-crop to size x size.
            left = (new_w - size) // 2
            top = (new_h - size) // 2
            im = im.crop((left, top, left + size, top + size))

            arr = np.asarray(im, dtype=np.uint8)
            if arr.shape != (size, size, 3):
                return PreprocessResult(None, f"unexpected shape {arr.shape} after crop")
            return PreprocessResult(arr)

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return PreprocessResult(None, f"{type(exc).__name__}: {exc}")
