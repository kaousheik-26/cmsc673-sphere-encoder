"""
Unit tests for se3d/routes/r3_adapter/orbit_gs.py (camera rings and path, ground-truth mesh
choice, metric aggregation, SE2 projector, splat rendering).

Run:  python -m pytest se3d/tests/test_r3_orbit_gs.py -q
SE2 is replaced by the weight-free FakeSE2; LPIPS is replaced by a stand-in where only the
aggregation is tested. The splat-rendering test needs a CUDA GPU and gsplat (marked `gpu`).
"""
import numpy as np
import pytest
import torch

from se3d.geometry.cameras import cam_center
from se3d.routes.r3_adapter import orbit_gs
from se3d.routes.r3_adapter.orbit_gs import (
    RADIUS, build_parser, gt_mesh_source, path_cameras, path_metrics, ring_cameras, se2_project,
)
from se3d.tests.r3_fakes import FakeSE2


# ---------------------------------------------------------------- cameras
def test_ring_cameras_count_and_order():
    W = ring_cameras([0.0, 30.0], 90.0)
    assert len(W) == 2 * 4
    z = [cam_center(w)[2] for w in W]
    assert np.allclose(z[:4], 0, atol=1e-9) and np.allclose(z[4:], RADIUS * np.sin(np.radians(30)))  # ring by ring


def test_ring_cameras_on_the_sphere():
    for w in ring_cameras([-5.0, 55.0], 45.0):
        assert np.linalg.norm(cam_center(w)) == pytest.approx(RADIUS)


def test_path_cameras_even_spacing():
    azs, W = path_cameras(8, 25.0)
    assert np.allclose(azs, np.arange(0, 360, 45)) and len(W) == 8
    assert all(np.degrees(np.arcsin(cam_center(w)[2] / RADIUS)) == pytest.approx(25.0) for w in W)


# ---------------------------------------------------------------- ground-truth mesh
def _sd_mesh(tmp_path, obj):
    p = tmp_path / "sd" / obj / "meshes"
    p.mkdir(parents=True)
    (p / "model.obj").write_text("")
    return str(tmp_path / "sd")


def test_gt_mesh_source_prefers_aligned_syncdreamer_mesh(tmp_path):
    sd = _sd_mesh(tmp_path, "alarm")
    axis = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]
    path, ax = gt_mesh_source({"mesh": {"axis": axis}}, "alarm", sd_meshes=sd, gso_raw="/raw")
    assert path == f"{sd}/alarm/meshes/model.obj" and np.array_equal(ax, np.array(axis))


def test_gt_mesh_source_raw_mesh_without_mesh_entry(tmp_path):
    sd = _sd_mesh(tmp_path, "alarm")
    path, ax = gt_mesh_source({}, "alarm", sd_meshes=sd, gso_raw="/raw")
    assert path == "/raw/alarm/meshes/model.obj" and np.array_equal(ax, np.eye(3))


def test_gt_mesh_source_raw_mesh_for_training_render_names(tmp_path):
    path, _ = gt_mesh_source({"mesh": {"axis": np.eye(3).tolist()}}, "Toy_Car/sd", sd_meshes=str(tmp_path), gso_raw="/raw")
    assert path == "/raw/Toy_Car/meshes/model.obj"


# ---------------------------------------------------------------- metrics / projector
def test_path_metrics_averages_per_frame(monkeypatch):
    monkeypatch.setattr(orbit_gs, "lpips", lambda a, b: (a - b).abs().mean((1, 2, 3)))
    gt = torch.zeros(2, 3, 16, 16)
    x = gt.clone()
    x[1] += 0.1  # frame 0 exact, frame 1 off by 0.1 everywhere: PSNR 20 dB
    m = path_metrics(x, gt)
    assert m["lpips"] == pytest.approx(0.05)
    assert m["psnr"] == pytest.approx((100.0 + 20.0) / 2, rel=1e-4)  # exact frame -> 100 dB (MSE clamp 1e-10)
    assert m["ssim"] <= 1.0


def test_se2_project_shape_and_chunking():
    se2 = FakeSE2()
    x = torch.rand(5, 3, 8, 8)
    e = se2.sample_noise(1, torch.Generator().manual_seed(0))
    a = se2_project(se2, x, e, 30.0, chunk=8)
    b = se2_project(se2, x, e, 30.0, chunk=2)
    assert a.shape == (5, 3, 8, 8) and torch.allclose(a, b, atol=1e-6)


def test_se2_project_alpha0_is_reconstruction():
    se2 = FakeSE2()
    x = torch.rand(2, 3, 8, 8)
    e = se2.sample_noise(1)
    assert torch.allclose(se2_project(se2, x, e, 0.0), se2.to01(se2.decode(se2.encode(x * 2 - 1))), atol=1e-6)


def test_parser_defaults_are_unchanged():
    a = build_parser().parse_args(["--object", "o", "--adapter", "a.pt", "--out", "x"])
    assert (a.alpha, a.src_view, a.rings, a.az_step, a.path_elev, a.frames) == (10.0, 0, [0.0, 20.0, 40.0], 10.0, 25.0, 120)
    assert (a.gs_iters, a.sh_degree, a.gs_lpips, a.refine_alphas) == (6000, 1, 0.0, [])


@pytest.mark.gpu
def test_render_views_shape_and_white_background():
    pytest.importorskip("gsplat")
    from se3d.gs.fit_gsplat import GSModel
    dev = torch.device("cuda")
    n = 16
    params = {"means": torch.randn(n, 3, device=dev) * 0.05, "quats": torch.tensor([[1.0, 0, 0, 0]], device=dev).repeat(n, 1),
              "scales": torch.full((n, 3), -4.0, device=dev), "opacities": torch.zeros(n, device=dev),
              "sh0": torch.zeros(n, 1, 3, device=dev), "shN": torch.zeros(n, 0, 3, device=dev)}
    K = torch.tensor([[280.0, 0, 128], [0, 280.0, 128], [0, 0, 1]], device=dev)
    out = orbit_gs.render_views(GSModel(params, 0), ring_cameras([20.0], 120.0), K)
    assert out.shape == (3, 3, 256, 256) and out.min() >= 0 and out.max() <= 1
    assert out[:, :, 0, 0].eq(1).all()  # corners show the white background
