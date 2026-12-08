"""
Unit tests for se3d/data/prep_co3d_dev.py (CO3D camera conversion, depth decoding,
rotation angle, object crop, frame filtering and view choice), on tiny synthetic files.

Run: python -m pytest se3d/tests/test_data_prep_co3d_dev.py -q
"""
import sys

import numpy as np
import pytest
from PIL import Image

from se3d.data import prep_co3d_dev as P


def _rot(axis, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    i, j = [k for k in range(3) if k != axis]
    R = np.eye(3)
    R[i, i], R[i, j], R[j, i], R[j, j] = c, -s, s, c
    return R


def _project(K, w2c, X):
    x = K @ (w2c[:3, :3] @ X + w2c[:3, 3])
    return x[:2] / x[2]


@pytest.mark.parametrize("fmt", ["ndc_norm_image_bounds", "ndc_isotropic"])
def test_opencv_camera_matches_pytorch3d_projection(fmt):
    H, W = 60, 80
    R = _rot(1, 20) @ _rot(0, -10)
    vp = {"R": R.tolist(), "T": [0.1, -0.2, 3.0], "focal_length": [1.7, 1.9], "principal_point": [0.05, -0.03],
          "intrinsics_format": fmt}
    K, w2c = P.opencv_camera(vp, H, W)
    X = np.array([0.3, -0.2, 0.4])
    Xc = X @ R + np.array(vp["T"])  # PyTorch3D: x left, y up, NDC
    ndc = np.array(vp["focal_length"]) * Xc[:2] / Xc[2] + np.array(vp["principal_point"])
    s = (W / 2, H / 2) if fmt == "ndc_norm_image_bounds" else (min(H, W) / 2,) * 2
    expect = np.array([W / 2 - ndc[0] * s[0], H / 2 - ndc[1] * s[1]])
    assert np.allclose(_project(K, w2c, X), expect)


def test_load_depth_decodes_float16_bits_and_zeroes_non_finite(tmp_path):
    d = np.array([[1.5, 2.25], [np.inf, 0.0]], dtype=np.float16)
    Image.fromarray(d.view(np.uint16)).save(tmp_path / "d.png")
    out = P.load_depth(str(tmp_path / "d.png"), 2.0)
    assert out.dtype == np.float32 and np.allclose(out, [[3.0, 4.5], [0.0, 0.0]])


def test_rot_angle_is_the_relative_rotation_in_degrees():
    a, b = np.eye(4), np.eye(4)
    b[:3, :3] = _rot(2, 40)
    assert P.rot_angle(a, b) == pytest.approx(40)
    assert P.rot_angle(b, b) == pytest.approx(0, abs=1e-4)


def _write_frame(root, h=60, w=80, rows=(10, 40), cols=(20, 50)):
    img = np.zeros((h, w, 3), np.uint8)
    img[..., 0] = 200
    mask = np.zeros((h, w), np.uint8)
    mask[rows[0]:rows[1], cols[0]:cols[1]] = 255
    depth = np.full((h, w), 2.0, np.float16)
    Image.fromarray(img).save(root / "im.png")
    Image.fromarray(mask).save(root / "m.png")
    Image.fromarray(depth.view(np.uint16)).save(root / "d.png")
    Image.fromarray(mask).save(root / "dm.png")
    return {"image": {"size": [h, w], "path": "im.png"}, "mask": {"path": "m.png"},
            "depth": {"path": "d.png", "scale_adjustment": 1.0, "mask_path": "dm.png"},
            "viewpoint": {"R": np.eye(3).tolist(), "T": [0, 0, 3], "focal_length": [2.0, 2.0],
                          "principal_point": [0.0, 0.0]}}


def test_crop_frame_square_crop_on_white(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", str(tmp_path))
    fr = _write_frame(tmp_path)
    rgb, m, d, Kc, w2c, frac = P.crop_frame(fr, size=16)
    assert rgb.shape == (16, 16, 3) and m.shape == (16, 16) and d.shape == (16, 16)
    assert frac == pytest.approx(30 * 30 / (60 * 80))
    assert np.allclose(rgb[0, 0], 1.0)  # background is white
    assert np.allclose(d[m > 0.5], 2.0) and (d[m <= 0.5] == 0).all()
    K, _ = P.opencv_camera(fr["viewpoint"], 60, 80)
    side = int(29 * 1.3)
    assert Kc[0, 0] == pytest.approx(K[0, 0] * 16 / side)


def test_crop_frame_rejects_small_masks(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "ROOT", str(tmp_path))
    assert P.crop_frame(_write_frame(tmp_path, rows=(10, 20), cols=(10, 20))) is None


def test_filter_by_mask_mass_drops_small_and_missing_masks():
    frames = [{"mask": {"mass": m}} for m in [100, 10, None, 90, 30]]
    kept = P.filter_by_mask_mass(frames)
    assert [f["mask"]["mass"] for f in kept] == [100, 90, 30]


def test_choose_views_prefers_first_half_then_closest_angle():
    angs = [0, 14, 29, 44, 16, 31, 15, 30]
    # half = 4: frame 1 (14 deg, first half) beats frame 6 (15 deg, second half); without 1 and 2 the closest win
    assert P.choose_views(angs, [15, 30], lambda i: True) == [0, 1, 2]
    assert P.choose_views(angs, [15, 30], lambda i: i not in (1, 2)) == [0, 6, 7]
    assert P.choose_views(angs, [90], lambda i: True) == [0]


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["prep_co3d_dev", "--help"])
    with pytest.raises(SystemExit) as e:
        P.main()
    assert e.value.code == 0
