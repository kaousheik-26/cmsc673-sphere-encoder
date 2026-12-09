"""
unit tests for splat/training.py: the view split, scene scale, initial
gaussians and the training loss pieces.

usage:
    python -m pytest tests/test_training.py
"""

import numpy as np
import pytest
import torch

from splat.training import SH_C0, camera_spread, init_gaussians, knn_dist, split_views, ssim, visible_points


def view(i, center=(0.0, 0.0, 0.0)):
    """a camera at a given center looking down z (identity rotation)"""
    m = np.eye(4)
    m[:3, 3] = -np.asarray(center)  # t = -R c
    return {"id": i, "viewmat": m}


def test_split_views_every_eighth_is_a_test_view():
    views = [view(i) for i in range(17)]
    test, train = split_views(views, "all")
    assert [v["id"] for v in test] == [0, 8, 16]
    assert len(train) == 14 and not {v["id"] for v in train} & {0, 8, 16}


def test_split_views_spreads_the_training_views():
    test, train = split_views([view(i) for i in range(17)], "3")
    # positions 0, 6 and 13 of the 14 left (1..7, 9..15): first, middle, last
    assert [v["id"] for v in train] == [1, 7, 15]


def test_camera_spread():
    views = [view(0, (0, 0, 0)), view(1, (2, 0, 0))]
    assert camera_spread(views) == pytest.approx(1.1)  # centers 1 from their mean
    assert camera_spread([view(0), view(1)]) == 1.0  # all in one place


def test_visible_points():
    mask = visible_points([{1, 2}, {3}, set(), {2}], {2, 5})
    assert mask.tolist() == [True, False, False, True]


def test_knn_dist_on_a_line():
    x = torch.arange(10.0)[:, None] * torch.tensor([[1.0, 0.0, 0.0]])
    d = knn_dist(x, k=2, chunk=3)
    assert d[0].item() == pytest.approx(1.5)  # neighbors at 1 and 2
    assert d[5].item() == pytest.approx(1.0)  # neighbors at 4 and 6


def test_init_gaussians():
    xyz = np.arange(15, dtype=np.float32).reshape(5, 3)
    rgb = np.full((5, 3), 0.75, np.float32)
    p = init_gaussians(xyz, rgb, "cpu")
    assert p["means"].shape == (5, 3) and p["scales"].shape == (5, 3)
    assert p["quats"].shape == (5, 4) and p["sh0"].shape == (5, 1, 3) and p["shN"].shape == (5, 15, 3)
    torch.testing.assert_close(torch.sigmoid(p["opacities"]), torch.full((5,), 0.1))
    torch.testing.assert_close(p["sh0"][:, 0] * SH_C0 + 0.5, torch.as_tensor(rgb))
    assert all(v.requires_grad for v in p.values())


def test_ssim_of_identical_images_is_one():
    a = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(0))
    assert ssim(a, a).item() == pytest.approx(1.0, abs=1e-5)


def test_ssim_drops_with_noise_and_is_differentiable():
    a = torch.rand((1, 3, 32, 32), generator=torch.Generator().manual_seed(0))
    b = (a + 0.2 * torch.randn(a.shape, generator=torch.Generator().manual_seed(1))).clamp(0, 1)
    b.requires_grad_(True)
    s = ssim(a, b)
    assert s.item() < 0.9
    s.backward()
    assert b.grad is not None and b.grad.abs().sum() > 0
