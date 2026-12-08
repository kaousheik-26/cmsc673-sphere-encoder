"""
Unit tests for se3d/geometry/depth.py (FOV from K, depth alignment, harmonic fill, depth fusion).
The MoGe-2 test needs a GPU and the model in the Hugging Face cache, else it is skipped.

Run: python -m pytest se3d/tests/test_geometry_depth.py -q
"""
import os
import os.path as osp

import pytest
import torch

from se3d.geometry import depth as D
from se3d.geometry.cameras import intrinsics_from_fov


def test_fov_x_from_K_inverts_intrinsics():
    assert D.fov_x_from_K(intrinsics_from_fov(50.0, 64), 64) == pytest.approx(50.0)


def test_align_scale_shift_recovers_affine():
    pred = torch.rand(16, 16) + 0.5
    ref = 2.0 * pred + 0.25
    s, t = D.align_scale_shift(pred, ref, torch.ones(16, 16, dtype=torch.bool))
    assert s == pytest.approx(2.0, abs=1e-6) and t == pytest.approx(0.25, abs=1e-6)


def test_align_scale_shift_too_few_pixels():
    mask = torch.zeros(4, 4, dtype=torch.bool)
    mask[0, :3] = True
    assert D.align_scale_shift(torch.ones(4, 4), torch.ones(4, 4), mask) == (1.0, 0.0)


def test_align_scale_median_ratio():
    pred = torch.ones(4, 4)
    ref = torch.full((4, 4), 3.0)
    ref[0, 0] = 100.0  # outlier does not move the median
    assert D.align_scale(pred, ref, torch.ones(4, 4, dtype=torch.bool)) == pytest.approx(3.0)
    assert D.align_scale(pred, ref, torch.zeros(4, 4, dtype=torch.bool)) == 1.0


def test_harmonic_fill_constant_boundary():
    v = torch.zeros(8, 8)
    known = torch.zeros(8, 8, dtype=torch.bool)
    known[0], known[-1], known[:, 0], known[:, -1] = True, True, True, True
    v[known] = 2.0
    out = D.harmonic_fill(v, known, torch.ones(8, 8, dtype=torch.bool), iters=50)
    assert torch.allclose(out, torch.full((8, 8), 2.0))


def test_harmonic_fill_keeps_outside_region_and_no_known():
    v = torch.arange(16.0).view(4, 4)
    known = torch.zeros(4, 4, dtype=torch.bool)
    assert D.harmonic_fill(v, known, ~known) is v
    known[0, 0] = True
    region = torch.zeros(4, 4, dtype=torch.bool)
    region[0, 1] = True
    out = D.harmonic_fill(v, known, region, iters=5)
    assert out[0, 0] == 0.0 and out[0, 1] == 0.0  # filled from the known pixel
    assert out[3, 3] == 0.0  # outside region: nearest-known initialisation, not updated


def test_fuse_depth_matches_reference_on_known_pixels():
    d_ref = torch.linspace(1.0, 2.0, 8).repeat(8, 1)
    d_mono = (d_ref - 0.1) / 3.0
    known = torch.zeros(8, 8, dtype=torch.bool)
    known[:, :4] = True
    out = D.fuse_depth(d_mono, d_ref, known, torch.ones(8, 8, dtype=torch.bool), iters=50)
    assert torch.allclose(out, d_ref, atol=1e-4)


def _moge_cached():
    hub = os.environ.get("HF_HUB_CACHE") or osp.join(
        os.environ.get("HF_HOME", osp.expanduser("~/.cache/huggingface")), "hub")
    return osp.isdir(osp.join(hub, "models--Ruicheng--moge-2-vitl-normal"))


@pytest.mark.gpu
@pytest.mark.skipif(not _moge_cached(), reason="MoGe-2 weights not in the Hugging Face cache")
def test_moge_depth_shapes():
    pytest.importorskip("moge")
    d, m = D.MoGeDepth()(torch.rand(3, 64, 64), 50.0)
    assert d.shape == (64, 64) and m.dtype == torch.bool
    assert (d[~m] == 0).all()
