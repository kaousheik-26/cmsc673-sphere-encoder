"""
Unit tests for se3d/se2/sphere_ops.py (sphere geometry and token-grid helpers).

Run: python -m pytest se3d/tests/test_se2_sphere_ops.py -q
"""
import math

import pytest
import torch

from se3d.se2 import sphere_ops as so


def test_radius_global_and_local():
    z = torch.zeros(2, 4, 3)
    assert so.radius(z, "global") == pytest.approx(math.sqrt(12))
    assert so.radius(z, "local") == pytest.approx(math.sqrt(3))


def test_normalize_puts_points_on_the_sphere():
    z = torch.randn(2, 4, 3)
    assert torch.allclose(so.normalize(z).flatten(1).norm(dim=1), torch.full((2,), math.sqrt(12)))
    assert torch.allclose(so.normalize(z, "local").norm(dim=-1), torch.full((2, 4), math.sqrt(3)))


def test_angle_of_orthogonal_and_equal_points():
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = torch.tensor([[0.0, 3.0, 0.0]])
    assert so.angle_deg(a, b).item() == pytest.approx(90.0, abs=1e-4)
    assert so.angle_deg(a, 2 * a).item() == pytest.approx(0.0, abs=1e-2)
    assert so.cos_angle(a, -a).item() == pytest.approx(-1.0)


def test_slerp_end_points_and_midpoint():
    a, b = torch.randn(3, 8), torch.randn(3, 8)
    assert torch.allclose(so.slerp(a, b, 0.0), so.normalize(a), atol=1e-5)
    assert torch.allclose(so.slerp(a, b, 1.0), so.normalize(b), atol=1e-5)
    mid = so.slerp(a, b, 0.5)
    assert torch.allclose(so.angle_deg(a, mid), so.angle_deg(a, b) / 2, atol=1e-2)


def test_slerp_per_sample_t():
    a, b = torch.randn(2, 8), torch.randn(2, 8)
    out = so.slerp(a, b, torch.tensor([0.0, 1.0]))
    assert torch.allclose(out[0], so.normalize(a)[0], atol=1e-5)
    assert torch.allclose(out[1], so.normalize(b)[1], atol=1e-5)


def test_log_then_exp_map_returns_target():
    p, q = torch.randn(2, 5, 4), torch.randn(2, 5, 4)
    v = so.log_map(p, q)
    ang = torch.deg2rad(so.angle_deg(p, q))
    assert torch.allclose(v.flatten(1).norm(dim=1), ang * so.radius(p), atol=1e-4)
    assert torch.allclose(so.exp_map(p, v), so.normalize(q), atol=1e-4)


def test_log_map_of_same_point_is_zero_and_exp_of_zero_is_identity():
    p = torch.randn(1, 6)
    assert torch.allclose(so.log_map(p, p), torch.zeros_like(p), atol=1e-6)
    assert torch.allclose(so.exp_map(p, torch.zeros_like(p)), so.normalize(p))


def test_project_tangent_is_orthogonal_to_p():
    p, g = torch.randn(3, 7), torch.randn(3, 7)
    t = so.project_tangent(p, g)
    assert torch.allclose((t * p).sum(1), torch.zeros(3), atol=1e-5)


def test_token_norms_shape():
    assert so.token_norms(torch.ones(2, 4, 9)).tolist() == [[3.0] * 4] * 2


def test_grid_round_trip_and_layout():
    z = torch.randn(2, 16, 3)
    g = so.to_grid(z)
    assert g.shape == (2, 3, 4, 4)
    assert torch.equal(g[1, 2, 1, 3], z[1, 1 * 4 + 3, 2])
    assert torch.equal(so.from_grid(g), z)


def test_grid_hw_rejects_non_square():
    assert so.grid_hw(torch.zeros(1, 9, 2)) == (3, 3)
    with pytest.raises(AssertionError):
        so.grid_hw(torch.zeros(1, 8, 2))


def test_token_mask_min_and_mean():
    m = torch.ones(1, 1, 4, 4)
    m[0, 0, 0, 0] = 0
    assert so.token_mask_from_pixels(m, grid=2, mode="min").tolist() == [[0.0, 1.0, 1.0, 1.0]]
    assert so.token_mask_from_pixels(m, grid=2, mode="mean").tolist() == [[0.75, 1.0, 1.0, 1.0]]
    with pytest.raises(ValueError):
        so.token_mask_from_pixels(m, grid=2, mode="max")


def test_warp_tokens_identity_and_invalid():
    g = 4
    z = torch.randn(1, g * g, 3)
    c = (torch.arange(g) + 0.5) / g * 2 - 1
    ys, xs = torch.meshgrid(c, c, indexing="ij")
    src = torch.stack([xs, ys], -1)[None]
    valid = torch.ones(1, g, g, dtype=torch.bool)
    valid[0, 0, 0] = False
    out, v = so.warp_tokens_nearest(z, src, valid, grid=g)
    assert torch.equal(out[0, 1:], z[0, 1:])
    assert torch.equal(out[0, 0], torch.zeros(3))
    assert v.shape == (1, g * g) and not v[0, 0]
