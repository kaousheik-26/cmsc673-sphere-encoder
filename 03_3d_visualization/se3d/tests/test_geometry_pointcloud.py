"""
Unit tests for se3d/geometry/pointcloud.py (flying-pixel edge filter, running point cloud).

Run: python -m pytest se3d/tests/test_geometry_pointcloud.py -q
"""
import torch

from se3d.geometry import pointcloud as P
from se3d.geometry.cameras import orbit_w2c, syncdreamer_K


def test_edge_filter_flat_depth_keeps_everything():
    mask = torch.ones(6, 6, dtype=torch.bool)
    assert P.edge_filter(torch.ones(6, 6), mask, erode=0).all()


def test_edge_filter_drops_both_sides_of_a_jump():
    d = torch.ones(6, 6)
    d[:, 3:] = 2.0
    keep = P.edge_filter(d, torch.ones(6, 6, dtype=torch.bool), erode=0)
    assert not keep[:, 2:4].any()
    assert keep[:, :2].all() and keep[:, 4:].all()


def test_edge_filter_erodes_mask_border():
    mask = torch.zeros(7, 7, dtype=torch.bool)
    mask[1:6, 1:6] = True
    keep = P.edge_filter(torch.ones(7, 7), mask, rel_thresh=1e9, erode=1)
    assert keep.sum() == 9 and keep[2:5, 2:5].all()


def test_add_view_then_render_from_same_camera():
    K, w2c = syncdreamer_K(8), orbit_w2c(0, 20, 1.5)
    rgb = torch.rand(8, 8, 3)
    depth = torch.full((8, 8), 1.5)
    mask = torch.ones(8, 8, dtype=torch.bool)
    mask[0, 0] = False
    pc = P.PointCloud(device="cpu")
    assert pc.add_view(rgb, depth, K, w2c, mask, view_id=3) == 63
    assert pc.n == 63 and (pc.view_id == 3).all()
    out, known, dep = pc.render(K, w2c, 8, 8, splat_radius=0)
    assert known.sum() == 63 and not known[0, 0]
    assert torch.allclose(out[known], rgb[known])
    assert torch.allclose(dep[known], depth[known], atol=1e-5)


def test_add_view_with_edge_filter_drops_points():
    K, w2c = syncdreamer_K(8), orbit_w2c(0, 20, 1.5)
    depth = torch.full((8, 8), 1.5)
    depth[:, 4:] = 3.0
    pc = P.PointCloud(device="cpu")
    n = pc.add_view(torch.rand(8, 8, 3), depth, K, w2c, torch.ones(8, 8, dtype=torch.bool), edge_thresh=0.04)
    assert n == 48  # the two columns at the jump are removed
