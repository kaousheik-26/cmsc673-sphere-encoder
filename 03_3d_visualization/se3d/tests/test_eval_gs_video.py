"""
Unit tests for se3d/eval/gs_video.py (visual-hull GS init points, side-by-side panel video).

Run: python -m pytest se3d/tests/test_eval_gs_video.py -q
"""
import numpy as np
import pytest
import torch

from se3d.eval import gs_video as G
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K


def _views(fill):
    w2cs = torch.tensor(np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90, 180, 270)]), dtype=torch.float32)
    return torch.full((4, 32, 32, 3), fill), w2cs, syncdreamer_K(32)


def test_white_views_give_no_points():
    imgs, w2cs, K = _views(1.0)
    xyz, rgb = G.visual_hull_points(imgs, w2cs, K, res=8)
    assert xyz.shape == (0, 3) and rgb.shape == (0, 3)


def test_dark_views_give_dark_points_inside_bound():
    imgs, w2cs, K = _views(0.0)
    res, bound = 8, 0.3
    xyz, rgb = G.visual_hull_points(imgs, w2cs, K, res=res, bound=bound)
    assert xyz.shape[0] > 0
    assert torch.allclose(rgb, torch.zeros_like(rgb))
    assert xyz.abs().max() <= bound + bound / res + 1e-6  # grid +- half a cell of jitter


def test_max_pts_caps_the_output():
    imgs, w2cs, K = _views(0.0)
    xyz, rgb = G.visual_hull_points(imgs, w2cs, K, res=8, bound=0.3, max_pts=10)
    assert xyz.shape == (10, 3) and rgb.shape == (10, 3)


def test_write_panels_writes_longest_clip(tmp_path):
    iio = pytest.importorskip("imageio.v2")
    pytest.importorskip("imageio_ffmpeg")
    path = str(tmp_path / "out.mp4")
    G.write_panels(path, [("a", torch.rand(3, 3, 16, 16)), ("b", torch.rand(1, 3, 16, 16))], fps=4)
    frames = iio.mimread(path)
    assert len(frames) == 3
    assert frames[0].shape == (16 + 24, 2 * 16 + 6, 3)
