"""
Unit tests for se3d/data/images.py (RGBA loading with white compositing).

Run: python -m pytest se3d/tests/test_data_images.py -q
"""
import numpy as np
from PIL import Image

from se3d.data.images import load_rgba_white


def test_load_rgba_white_composites_on_white(tmp_path):
    a = np.zeros((2, 2, 4), np.uint8)
    a[0, 0] = [255, 0, 0, 255]  # opaque red
    a[0, 1] = [0, 0, 255, 0]    # fully transparent -> white
    a[1, 0] = [0, 0, 0, 255]    # opaque black
    Image.fromarray(a).save(tmp_path / "x.png")
    rgb, alpha = load_rgba_white(tmp_path / "x.png")
    assert rgb.shape == (2, 2, 3) and alpha.shape == (2, 2) and rgb.dtype == np.float32
    assert np.allclose(rgb[0, 0], [1, 0, 0]) and np.allclose(rgb[0, 1], [1, 1, 1]) and np.allclose(rgb[1, 0], 0)
    assert np.allclose(alpha, [[1, 0], [1, 0]])
