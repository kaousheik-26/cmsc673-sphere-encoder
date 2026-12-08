"""
Unit tests for the camera helpers of se3d/routes/r4_lvsm/render_traj.py (normalisation, rotation interpolation,
look-at, trajectories, reference frames, CLI defaults). Rendering itself needs a GPU and is not tested here.

Run: python -m pytest se3d/tests/test_r4_render_traj.py -q
"""
import math

import pytest
import torch

from se3d.routes.r4_lvsm import render_traj as RT
from se3d.routes.r4_lvsm.data import normalise_poses
from se3d.tests.test_r4_data import random_c2w

I3 = torch.eye(3, dtype=torch.float64)


def rot(axis, deg):
    return RT._exp_so3(torch.tensor(axis, dtype=torch.float64) * math.radians(deg))


def input_pair():
    """Two normalised input cameras: same height, 1 unit apart along x, the second yawed by 10 degrees."""
    ca = torch.eye(4, dtype=torch.float64)
    cb = torch.eye(4, dtype=torch.float64)
    cb[:3, :3] = rot([0, 1, 0], 10)
    cb[0, 3] = 1.0
    return ca, cb


def assert_rotations(Ms):
    R = Ms[:, :3, :3].double()
    assert torch.allclose(R @ R.transpose(1, 2), I3.expand_as(R), atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(len(R), dtype=torch.float64), atol=1e-5)


def test_norm_transform_and_apply_reproduce_normalise_poses():
    c2w = random_c2w(8)
    inv, s = RT.norm_transform(c2w)
    assert torch.allclose(RT.apply(inv, s, c2w), normalise_poses(c2w), atol=1e-6)


def test_norm_transform_applies_to_other_cameras():
    # cameras outside the reference set get the same transform as the reference cameras
    c2w = random_c2w(8)
    inv, s = RT.norm_transform(c2w[:6])
    assert torch.allclose(RT.apply(inv, s, c2w[6:]), RT.apply(inv, s, c2w)[6:], atol=1e-6)


def test_exp_log_roundtrip():
    w = torch.tensor([0.3, -0.5, 0.2], dtype=torch.float64)
    assert torch.allclose(RT._log_so3(RT._exp_so3(w)), w, atol=1e-9)


def test_exp_so3_zero_is_identity_and_log_identity_is_zero():
    assert torch.equal(RT._exp_so3(torch.zeros(3, dtype=torch.float64)), I3)
    assert torch.equal(RT._log_so3(I3), torch.zeros(3, dtype=torch.float64))


def test_slerp_endpoints_and_midpoint():
    R0, R1 = rot([0, 0, 1], 20), rot([0, 0, 1], 60)
    assert torch.allclose(RT.slerp_R(R0, R1, 0.0), R0, atol=1e-9)
    assert torch.allclose(RT.slerp_R(R0, R1, 1.0), R1, atol=1e-9)
    assert torch.allclose(RT.slerp_R(R0, R1, 0.5), rot([0, 0, 1], 40), atol=1e-9)


def test_look_at_points_at_target_and_is_orthonormal():
    pos, tgt = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64), torch.tensor([0.0, 0.5, 7.0], dtype=torch.float64)
    M = RT.look_at(pos, tgt, torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64))
    assert torch.allclose(M[:3, 2], (tgt - pos) / (tgt - pos).norm())
    assert torch.allclose(M[:3, 3], pos)
    assert_rotations(M[None])


def test_look_at_keeps_the_down_axis():
    down = torch.tensor([0.1, 1.0, -0.2], dtype=torch.float64)
    M = RT.look_at(torch.zeros(3, dtype=torch.float64), torch.tensor([0.3, 0.1, 1.0], dtype=torch.float64), down)
    assert abs(M[:3, 0] @ down) < 1e-9  # image x axis stays horizontal
    assert M[:3, 1] @ down > 0  # image y axis points down, not up


def test_trajectories_keys_and_shapes():
    tr = RT.trajectories(*input_pair(), T=12)
    assert list(tr) == ["path", "pan", "dolly", "orbit", "spiral"]
    assert all(v.shape == (12, 4, 4) and v.dtype == torch.float32 for v in tr.values())


def test_trajectory_rotations_are_orthonormal():
    for v in RT.trajectories(*input_pair(), T=12).values():
        assert_rotations(v)


def test_path_passes_through_both_inputs():
    ca, cb = input_pair()
    path = RT.trajectories(ca, cb, T=7)["path"]  # u = -0.25, 0, 0.25, ..., 1.25
    assert torch.allclose(path[1].double(), ca, atol=1e-6) and torch.allclose(path[5].double(), cb, atol=1e-6)


def test_path_extrapolates_a_quarter_past_the_inputs():
    ca, cb = input_pair()
    path = RT.trajectories(ca, cb, T=7)["path"]
    assert path[0, 0, 3].item() == pytest.approx(-0.25) and path[-1, 0, 3].item() == pytest.approx(1.25)


def test_pan_and_dolly_start_at_the_middle_camera():
    ca, cb = input_pair()
    tr = RT.trajectories(ca, cb, T=8)
    mid_R = RT.slerp_R(ca[:3, :3], cb[:3, :3], 0.5)
    for k in ("pan", "dolly"):
        assert torch.allclose(tr[k][0, :3, 3].double(), (ca[:3, 3] + cb[:3, 3]) / 2, atol=1e-6)
        assert torch.allclose(tr[k][:, :3, :3].double(), mid_R.expand(8, 3, 3), atol=1e-6)  # orientation fixed


def test_pan_moves_sideways_by_half_the_baseline():
    ca, cb = input_pair()
    pan = RT.trajectories(ca, cb, T=8)["pan"]
    right = RT.slerp_R(ca[:3, :3], cb[:3, :3], 0.5)[:, 0]
    offset = (pan[2, :3, 3].double() - pan[0, :3, 3].double())  # i = T/4: sin = 1
    assert torch.allclose(offset, 0.5 * right, atol=1e-6)


def test_orbit_keeps_distance_and_looks_at_the_target():
    ca, cb = input_pair()
    orbit = RT.trajectories(ca, cb, T=12)["orbit"].double()
    mid_R = RT.slerp_R(ca[:3, :3], cb[:3, :3], 0.5)
    tgt = (ca[:3, 3] + cb[:3, 3]) / 2 + 2 * 1.0 * mid_R[:, 2]
    dist = (orbit[:, :3, 3] - tgt).norm(dim=1)
    assert torch.allclose(dist, torch.full_like(dist, 2.0), atol=1e-5)
    to_tgt = torch.nn.functional.normalize(tgt - orbit[:, :3, 3], dim=1)
    assert torch.allclose(orbit[:, :3, 2], to_tgt, atol=1e-5)


def test_reference_frames_centred_with_six_between():
    ia, ib, ref = RT.reference_frames(N=100, gap=30)
    assert (ia, ib) == (35, 65) and ref[:2] == [35, 65] and len(ref) == 8
    assert all(ia < k < ib for k in ref[2:]) and ref[2:] == sorted(ref[2:])


def test_reference_frames_clip_short_scenes():
    ia, ib, _ = RT.reference_frames(N=20, gap=30)
    assert (ia, ib) == (0, 19)


def test_parser_defaults_are_unchanged():
    a = RT.build_parser().parse_args(["--run", "r", "--scenes", "s", "--out", "o"])
    assert (a.gap, a.frames, a.frame_stride) == (60, 48, 2)
