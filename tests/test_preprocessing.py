import numpy as np
import pytest
from PIL import Image

from src.data.preprocessing import load_and_preprocess


def _save(tmp_path, name, mode, size):
    path = tmp_path / name
    img = Image.new(mode, size, color=0)
    img.save(path)
    return path


def test_rgb_square_image_resizes_to_target(tmp_path):
    path = _save(tmp_path, "square.png", "RGB", (200, 200))
    result = load_and_preprocess(path, size=64, resize_shorter_to=64)
    assert result.array is not None
    assert result.array.shape == (64, 64, 3)
    assert result.array.dtype == np.uint8


def test_grayscale_image_is_converted_to_rgb(tmp_path):
    path = _save(tmp_path, "gray.png", "L", (100, 150))
    result = load_and_preprocess(path, size=64, resize_shorter_to=64)
    assert result.array is not None
    assert result.array.shape == (64, 64, 3)


def test_cmyk_image_is_converted_to_rgb(tmp_path):
    path = _save(tmp_path, "cmyk.tif", "CMYK", (120, 90))
    result = load_and_preprocess(path, size=64, resize_shorter_to=64)
    assert result.array is not None
    assert result.array.shape == (64, 64, 3)


def test_non_square_image_center_crops_without_distortion(tmp_path):
    # A wide image: shorter side (height) gets resized to 64, width center-cropped.
    path = _save(tmp_path, "wide.png", "RGB", (300, 100))
    result = load_and_preprocess(path, size=64, resize_shorter_to=64)
    assert result.array is not None
    assert result.array.shape == (64, 64, 3)


def test_missing_file_is_rejected_with_reason(tmp_path):
    result = load_and_preprocess(tmp_path / "does_not_exist.jpeg", size=64, resize_shorter_to=64)
    assert result.array is None
    assert result.rejected_reason is not None


def test_corrupt_file_is_rejected_with_reason(tmp_path):
    path = tmp_path / "corrupt.jpeg"
    path.write_bytes(b"not actually an image")
    result = load_and_preprocess(path, size=64, resize_shorter_to=64)
    assert result.array is None
    assert result.rejected_reason is not None
