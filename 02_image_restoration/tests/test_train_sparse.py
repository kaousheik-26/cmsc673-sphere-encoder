"""
unit tests for splat/train_sparse.py: its learning rates and image reading.
the script needs gsplat, so these run only in the `gsplat` env:

usage:
    /path/to/envs/gsplat/bin/python -m pytest tests/test_train_sparse.py
"""

import numpy as np
import pytest
import torch
from PIL import Image

pytest.importorskip("gsplat")
pytest.importorskip("imageio")

from splat import train_sparse as ts  # noqa: E402
from splat.training import init_gaussians  # noqa: E402


def test_every_parameter_group_has_a_learning_rate():
    xyz = np.zeros((4, 3), np.float32) + np.arange(4)[:, None]  # four distinct points
    params = init_gaussians(xyz, np.zeros((4, 3), np.float32), "cpu")
    assert set(ts.LEARNING_RATES) == set(params.keys())


def test_read_rgb_drops_alpha_and_scales(tmp_path):
    arr = np.zeros((2, 3, 4), np.uint8)
    arr[..., 0] = 255
    arr[..., 3] = 7
    Image.fromarray(arr, "RGBA").save(tmp_path / "x.png")
    img = ts.read_rgb(str(tmp_path / "x.png"), "cpu")
    assert img.shape == (2, 3, 3)
    torch.testing.assert_close(img[0, 0], torch.tensor([1.0, 0.0, 0.0]))
