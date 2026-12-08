"""
Unit tests for se3d/gs/fit_gsplat.py (init helpers, RGB-D unprojection, tiny gsplat fit).
The fit / render test needs a GPU (gsplat CUDA kernels).

Run: python -m pytest se3d/tests/test_gs_fit_gsplat.py -q
"""
import math

import numpy as np
import pytest
import torch

from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.gs import fit_gsplat as G


def test_knn_scale_on_a_line():
    xyz = torch.tensor([[float(i), 0.0, 0.0] for i in range(6)])
    d = G._knn_scale(xyz, k=4)
    assert d[2].item() == pytest.approx(4 / 3)  # neighbours at 1, 1, 2
    assert d[0].item() == pytest.approx(2.0)  # neighbours at 1, 2, 3


def test_knn_scale_clamps_duplicates():
    assert (G._knn_scale(torch.zeros(5, 3)) == 1e-4).all()


def test_rgb_to_sh0_inverse():
    rgb = torch.rand(4, 3)
    assert torch.allclose(0.5 + 0.28209479177387814 * G._rgb_to_sh0(rgb), rgb, atol=1e-6)
    assert torch.allclose(G._rgb_to_sh0(torch.full((1, 3), 0.5)), torch.zeros(1, 3))


def test_axis_angle_to_R():
    R = G._axis_angle_to_R(torch.tensor([[0.0, 0.0, math.pi / 2], [0.0, 0.0, 0.0]]))
    assert torch.allclose(R[0], torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]), atol=1e-6)
    assert torch.allclose(R[1], torch.eye(3))


def test_gsmodel_n():
    assert G.GSModel({"means": torch.zeros(7, 3)}, 1).n == 7


def test_points_from_views_mask_and_stride():
    K, w2c = syncdreamer_K(8), torch.tensor(orbit_w2c(0, 20, 1.5), dtype=torch.float32)
    imgs = torch.rand(2, 8, 8, 3)
    depths = torch.full((2, 8, 8), 1.5)
    masks = torch.ones(2, 8, 8)
    masks[1] = 0
    xyz, rgb = G.points_from_views(imgs, depths, masks, w2c[None].repeat(2, 1, 1), K)
    assert xyz.shape == (64, 3) and torch.allclose(rgb, imgs[0].reshape(-1, 3))
    xyz, _ = G.points_from_views(imgs, depths, None, w2c[None].repeat(2, 1, 1), K, stride=2)
    assert xyz.shape == (2 * 16, 3)


@pytest.mark.gpu
def test_fit_and_render_tiny_scene():
    pytest.importorskip("gsplat")
    dev = "cuda"
    K = torch.tensor(syncdreamer_K(32), dtype=torch.float32, device=dev)
    w2cs = torch.tensor(np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90, 180, 270)]), dtype=torch.float32, device=dev)
    imgs = torch.ones(4, 32, 32, 3, device=dev)
    xyz = (torch.rand(200, 3, device=dev) - 0.5) * 0.2
    gs = G.fit_gs(imgs, w2cs, K, xyz, torch.full((200, 3), 0.3, device=dev), iters=20)
    rgb, alpha, depth, _ = G.render_gs(gs, w2cs[0], K, 32, 32)
    assert rgb.shape == (1, 32, 32, 3) and alpha.shape == (1, 32, 32) and depth.shape == (1, 32, 32)
    assert gs.fit_seconds > 0 and gs.pose_delta is None
