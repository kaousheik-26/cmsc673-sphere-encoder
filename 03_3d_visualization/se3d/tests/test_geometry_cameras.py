"""
Unit tests for se3d/geometry/cameras.py (look-at / orbit cameras, intrinsics, projection, normalisation).

Run: python -m pytest se3d/tests/test_geometry_cameras.py -q
"""
import math

import numpy as np
import pytest
import torch

from se3d.geometry import cameras as C


def test_look_at_puts_target_on_optical_axis():
    w2c = C.look_at_w2c((2.0, 0.0, 0.0))
    p = w2c @ np.array([0.0, 0.0, 0.0, 1.0])
    assert np.allclose(p[:3], [0.0, 0.0, 2.0])
    assert np.allclose(w2c[:3, :3] @ w2c[:3, :3].T, np.eye(3))
    up_in_cam = w2c[:3, :3] @ np.array([0.0, 0.0, 1.0])
    assert up_in_cam[1] < 0  # world up points to image top (y down)


def test_look_at_straight_down_has_no_nan():
    w2c = C.look_at_w2c((0.0, 0.0, 3.0))
    assert np.isfinite(w2c).all()
    assert np.allclose(C.cam_center(w2c), [0.0, 0.0, 3.0])


def test_orbit_camera_centre():
    assert np.allclose(C.cam_center(C.orbit_w2c(90, 0, 2.0)), [0.0, 2.0, 0.0])
    c = C.cam_center(C.orbit_w2c(0, 30, 1.0, target=(1.0, 0.0, 0.0)))
    assert np.allclose(c, [1 + math.cos(math.radians(30)), 0.0, 0.5])


def test_intrinsics():
    K = C.intrinsics_from_fov(90, 100)
    assert np.allclose(K, [[50, 0, 50], [0, 50, 50], [0, 0, 1]])
    assert C.intrinsics_from_fov(90, 100, 60)[1, 2] == 30
    assert C.syncdreamer_K(256)[0, 0] == pytest.approx(280.0)


def test_relative_pose_maps_source_to_target_camera():
    a, b = C.orbit_w2c(0, 20, 1.5), C.orbit_w2c(40, 10, 1.5)
    assert np.allclose(C.relative_pose(a, a), np.eye(4))
    pw = np.array([0.1, -0.2, 0.3, 1.0])
    assert np.allclose(C.relative_pose(a, b) @ (a @ pw), b @ pw)


def test_opengl_proj_matches_pinhole():
    K = np.array([[30.0, 0, 20], [0, 40.0, 12], [0, 0, 1]])
    W, H, near, far = 40, 24, 0.1, 10.0
    P = C.opengl_proj(K, W, H, near, far)
    x, y, z = 0.3, -0.2, 2.0
    clip = P @ np.array([x, -y, -z, 1.0])
    ndc = clip[:3] / clip[3]
    assert (ndc[0] + 1) / 2 * W == pytest.approx(K[0, 0] * x / z + K[0, 2])
    assert (1 - ndc[1]) / 2 * H == pytest.approx(K[1, 1] * y / z + K[1, 2])
    for d, want in [(near, -1.0), (far, 1.0)]:
        c = P @ np.array([0.0, 0.0, -d, 1.0])
        assert c[2] / c[3] == pytest.approx(want)


def test_plucker_rays_shape_unit_and_orthogonal():
    w2c = C.orbit_w2c(30, 20, 1.5)
    r = C.plucker_rays(C.syncdreamer_K(8), w2c, 8, 8, stride=2)
    assert r.shape == (6, 4, 4)
    d, m = r[:3], r[3:]
    assert torch.allclose(d.norm(dim=0), torch.ones(4, 4), atol=1e-5)
    assert torch.allclose((d * m).sum(0), torch.zeros(4, 4), atol=1e-5)
    o = torch.tensor(C.cam_center(w2c), dtype=torch.float32)
    assert torch.allclose(m[:, 0, 0], torch.linalg.cross(o, d[:, 0, 0]), atol=1e-5)


def test_unproject_then_project_round_trip():
    K = C.syncdreamer_K(8)
    w2c = C.orbit_w2c(10, 25, 2.0)
    depth = torch.rand(8, 8) + 1.0
    depth[0, 0] = 0  # invalid pixel is skipped
    pw, valid = C.unproject_depth(depth, K, w2c)
    assert pw.shape == (63, 3) and not valid[0, 0]
    uv, z = C.project_points(pw, K, w2c)
    ys, xs = torch.nonzero(valid, as_tuple=True)
    assert torch.allclose(uv, torch.stack([xs, ys], -1).float() + 0.5, atol=1e-3)
    assert torch.allclose(z, depth[valid], atol=1e-5)


def test_unproject_respects_mask():
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[1, 2] = True
    pw, valid = C.unproject_depth(torch.ones(4, 4), np.eye(3), np.eye(4), mask)
    assert pw.shape == (1, 3) and valid.sum() == 1


def test_camera_scale_modes():
    ref = C.orbit_w2c(0, 0, 2.0)
    assert C.camera_scale(ref, mode="src_dist") == pytest.approx(0.5)
    others = [ref, C.orbit_w2c(180, 0, 2.0)]
    # relative to ref, the opposite camera centre is 4 units away on the optical axis
    assert C.camera_scale(ref, others, mode="all_views", bound=2.0) == pytest.approx(0.5)


def test_normalise_cameras():
    w2cs = np.stack([C.orbit_w2c(a, 0, 2.0) for a in (0, 180)])
    rel, s = C.normalise_cameras(w2cs, 0, bound=2.0)
    assert s == pytest.approx(0.5)
    assert np.allclose(rel[0], np.eye(4))
    assert np.allclose(np.linalg.norm(C.cam_center(rel[1])), 2.0)
