"""Unit tests for se3d/routes/r5_se3d/gs_consistency.py (cameras, view picking, image rows; the 3DGS fit itself is a
GPU test). Run: python -m pytest se3d/tests/test_se3d_gs_consistency.py -q"""
import math

import numpy as np
import pytest
import torch
from PIL import Image

from se3d.routes.r5_se3d.gs_consistency import (CANON, K_, TE, TR, VIEWS, canon_cams, fit_views, nearest_view, orbit_cams,
                                                render_views, save_rows, true_cams)
from se3d.tests.se3d_fakes import make_object


def _centre(w2c):
    return -w2c[:3, :3].T @ w2c[:3, 3]


def test_fit_and_heldout_views_split_the_ring():
    assert sorted(TR + TE) == list(range(12)) and not set(TR) & set(TE)
    assert [30 * i for i in TE] == [60, 150, 240, 330] and VIEWS == list(range(27, 39))


def test_canon_cams_ring():
    W, el, rad = canon_cams()
    assert W.shape == (12, 4, 4) and (el, rad) == CANON
    for k in range(12):
        c = _centre(W[k])
        assert abs(np.linalg.norm(c) - CANON[1]) < 1e-5 and abs(c[2]) < 1e-6
        assert abs(math.degrees(math.atan2(c[1], c[0])) % 360 - (30 * k) % 360) < 1e-3 or k == 0


def test_true_cams_reads_cameras_json(tmp_path):
    d = make_object(tmp_path, views=[], elev=12.0, radius=2.5)
    W, el, rad = true_cams(d)
    assert W.shape == (12, 4, 4) and abs(el - 12.0) < 1e-4 and abs(rad - 2.5) < 1e-5


def test_nearest_view():
    assert nearest_view([0, 14, 16, 345, 359.9, 180]) == [0, 0, 1, 0, 0, 6]


def test_orbit_cams_shape():
    W = orbit_cams(np.arange(0, 360, 90.0), 10.0, 2.0, device="cpu")
    assert W.shape == (4, 4, 4) and W.dtype == torch.float32


def test_save_rows(tmp_path):
    p = str(tmp_path / "s.jpg")
    save_rows(p, (torch.zeros(3, 3, 8, 8), torch.ones(3, 3, 8, 8)))
    assert Image.open(p).size == (24, 16)


@pytest.mark.gpu
def test_fit_views_reproduces_a_consistent_object():
    from se3d.eval.metrics import psnr
    K = torch.tensor(K_, dtype=torch.float32, device="cuda")
    W = torch.tensor(canon_cams()[0], dtype=torch.float32, device="cuda")
    x = torch.ones(12, 3, 256, 256, device="cuda")
    yy, xx = torch.meshgrid(torch.arange(256), torch.arange(256), indexing="ij")
    disc = ((yy - 128) ** 2 + (xx - 128) ** 2 < 40 ** 2).cuda()  # a sphere looks like the same disc from every side
    x[:, :, disc] = 0.3
    g, hull = fit_views(x, W, K, TR, 300)
    assert hull >= 500
    with torch.no_grad():
        r = render_views(g, W, K)
    assert r.shape == (12, 3, 256, 256) and psnr(r[TE], x[TE]).mean().item() > 20
