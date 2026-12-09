"""
Unit tests for se3d/geometry/warp.py (z-buffer splat, forward warp, mask hygiene, pre-fill modes).

Run: python -m pytest se3d/tests/test_geometry_warp.py -q
"""
import numpy as np
import pytest
import torch

from se3d.geometry import warp as Wp

K = np.array([[4.0, 0, 4], [0, 4.0, 4], [0, 0, 1]])
I4 = np.eye(4)


def _pt(u, v, z):
    """World point (identity camera) that projects to pixel centre (u, v) at depth z."""
    return [(u + 0.5 - 4) / 4 * z, (v + 0.5 - 4) / 4 * z, z]


def test_splat_nearest_depth_wins():
    xyz = torch.tensor([_pt(2, 3, 2.0), _pt(2, 3, 1.0)])
    cols = torch.tensor([[1.0], [2.0]])
    feat, known, depth = Wp.splat_points(xyz, cols, K, I4, 8, 8, splat_radius=0)
    assert known.sum() == 1 and known[3, 2]
    assert feat[3, 2, 0] == 2.0 and depth[3, 2] == pytest.approx(1.0)


def test_splat_radius_fills_cross_but_centres_win():
    xyz = torch.tensor([_pt(2, 3, 1.0), _pt(3, 3, 1.0)])
    cols = torch.tensor([[1.0], [2.0]])
    feat, known, _ = Wp.splat_points(xyz, cols, K, I4, 8, 8, splat_radius=1)
    assert known.sum() == 8  # two 5-pixel crosses that share 2 pixels
    assert feat[3, 2, 0] == 1.0 and feat[3, 3, 0] == 2.0


def test_splat_drops_points_behind_or_outside():
    xyz = torch.tensor([[0.0, 0.0, -1.0], [100.0, 0.0, 1.0]])
    _, known, _ = Wp.splat_points(xyz, torch.ones(2, 1), K, I4, 8, 8, splat_radius=1)
    assert not known.any()


def test_forward_warp_identity_camera():
    rgb = torch.rand(8, 8, 3)
    depth = torch.full((8, 8), 2.0)
    out, known, d = Wp.forward_warp(rgb, depth, K, I4, K, I4, 8, 8, splat_radius=0)
    assert known.all() and torch.allclose(out, rgb) and torch.allclose(d, depth)
    extra = torch.rand(8, 8, 2)
    res = Wp.forward_warp(rgb, depth, K, I4, K, I4, 8, 8, splat_radius=0, extra=extra)
    assert len(res) == 4 and torch.allclose(res[3], extra)


def test_np_passthrough():
    assert isinstance(Wp._np(torch.zeros(2)), np.ndarray)
    a = np.zeros(2)
    assert Wp._np(a) is a


def test_mask_hygiene_fills_small_holes_only():
    known = torch.ones(48, 48, dtype=torch.bool)
    known[4, 4] = False  # 1-px hole
    known[30:35, 30:35] = False  # big hole
    rgb = torch.full((48, 48, 3), 0.5)
    img, k, gen = Wp.mask_hygiene(rgb, known)
    assert k[4, 4] and not k[32, 32]
    # the unknown mask grows by 3 px per dilation x 5 iterations = 15 px
    assert gen[32, 32] and gen[30, 15] and not gen[30, 14] and not gen[4, 4]
    assert img.shape == (48, 48, 3) and img.dtype == torch.float32


def test_prefill_trivial_cases():
    rgb = torch.rand(4, 4, 3)
    assert Wp.prefill(rgb, torch.ones(4, 4, dtype=torch.bool)) is rgb
    assert torch.equal(Wp.prefill(rgb, torch.zeros(4, 4, dtype=torch.bool)), torch.full_like(rgb, 0.5))
    with pytest.raises(ValueError):
        Wp.prefill(rgb, torch.eye(4, dtype=torch.bool), mode="bogus")


def test_prefill_nn_copies_nearest_known_colour():
    rgb = torch.zeros(4, 8, 3)
    rgb[:, :4] = 1.0
    known = torch.zeros(4, 8, dtype=torch.bool)
    known[:, 0] = True
    known[:, 7] = True
    rgb[:, 7] = 0.0
    out = Wp.prefill(rgb, known, "nn")
    assert torch.allclose(out[:, 1:3], torch.ones(4, 2, 3))
    assert torch.allclose(out[:, 5:7], torch.zeros(4, 2, 3))


@pytest.mark.parametrize("mode", ["telea", "median", "blur"])
def test_prefill_other_modes_keep_known_pixels(mode):
    rgb = torch.rand(16, 16, 3)
    known = torch.ones(16, 16, dtype=torch.bool)
    known[5:9, 5:9] = False
    out = Wp.prefill(rgb, known, mode)
    q = (rgb.clamp(0, 1) * 255).to(torch.uint8).float() / 255
    assert torch.allclose(out[known], q[known])
    assert out.min() >= 0 and out.max() <= 1


def test_with_background_paints_far_pixels():
    rgb = torch.zeros(32, 32, 3)
    k = torch.zeros(32, 32, dtype=torch.bool)
    k[14:18, 14:18] = True
    out, known = Wp.with_background(rgb, k, bg=1.0, margin=4)
    assert known[0, 0] and (out[0, 0] == 1.0).all()
    assert not known[13, 13] and (out[13, 13] == 0.0).all()  # inside hull + margin
    out, known = Wp.with_background(rgb, torch.zeros_like(k))
    assert known.all() and (out == 1.0).all()


def test_prefill_object_outside_hull_is_background():
    rgb = torch.zeros(16, 16, 3)
    obj = torch.zeros(16, 16, dtype=torch.bool)
    obj[4:12, 4:12] = True
    known = obj.clone()
    known[7, 7] = False  # hole inside the hull
    out = Wp.prefill_object(rgb, known, obj, mode="nn", bg=1.0)
    assert torch.allclose(out[0, 0], torch.ones(3))
    assert torch.allclose(out[7, 7], torch.zeros(3))
