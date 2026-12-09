"""
unit tests for splat/colmap.py: reading colmap's binary model files (written
here in colmap's format) and building the camera of every photo.

usage:
    python -m pytest tests/test_colmap.py
"""

import struct

import numpy as np
import pytest
from PIL import Image

from splat.colmap import intrinsics, load_scene, qvec_to_rot, read_cameras, read_images, read_points


def write_cameras(path, cams):
    """cameras.bin from {id: (model, width, height, params)}"""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid, (model, w, h, params) in cams.items():
            f.write(struct.pack("<iiQQ", cid, model, w, h))
            f.write(struct.pack("<" + "d" * len(params), *params))


def write_images(path, images):
    """images.bin from {id: (name, qvec, tvec, camera id, number of 2d points)}"""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(images)))
        for iid, (name, q, t, cid, n2d) in images.items():
            f.write(struct.pack("<idddddddi", iid, *q, *t, cid))
            f.write(name.encode() + b"\x00")
            f.write(struct.pack("<Q", n2d))
            for k in range(n2d):
                f.write(struct.pack("<ddq", 1.0 * k, 2.0 * k, -1))


def write_points(path, points):
    """points3D.bin from [(xyz, rgb, [image ids])]"""
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(points)))
        for pid, (xyz, rgb, seen) in enumerate(points):
            f.write(struct.pack("<QdddBBBd", pid, *xyz, *rgb, 0.5))
            f.write(struct.pack("<Q", len(seen)))
            for iid in seen:
                f.write(struct.pack("<ii", iid, 0))


@pytest.fixture
def scene(tmp_path):
    """a scene with one PINHOLE camera (200 x 100) and two photos at 1/4 size"""
    sparse = tmp_path / "sparse" / "0"
    sparse.mkdir(parents=True)
    (tmp_path / "images_4").mkdir()
    write_cameras(sparse / "cameras.bin", {1: (1, 200, 100, (150.0, 160.0, 100.0, 50.0))})
    write_images(sparse / "images.bin", {7: ("b.jpg", (1, 0, 0, 0), (1, 2, 3), 1, 3),
                                         3: ("a.jpg", (0, 0, 0, 1), (0, 0, 0), 1, 0)})
    write_points(sparse / "points3D.bin", [((0.5, 1.0, 2.0), (255, 0, 51), [3, 7]),
                                           ((3.0, 2.0, 1.0), (0, 0, 0), [7])])
    for name in ("a.jpg", "b.jpg"):
        Image.new("RGB", (50, 25)).save(tmp_path / "images_4" / name)
    return tmp_path


def test_read_cameras(scene):
    cams = read_cameras(str(scene / "sparse/0/cameras.bin"))
    assert cams == {1: (1, 200, 100, (150.0, 160.0, 100.0, 50.0))}


def test_read_images_skips_the_2d_points(scene):
    images = read_images(str(scene / "sparse/0/images.bin"))
    assert sorted(images) == [3, 7]
    name, q, t, cid = images[7]
    assert name == "b.jpg" and cid == 1
    np.testing.assert_array_equal(q, [1, 0, 0, 0])
    np.testing.assert_array_equal(t, [1, 2, 3])
    assert images[3][0] == "a.jpg"  # read correctly after the 3 points of image 7


def test_read_points(scene):
    xyz, rgb, seen = read_points(str(scene / "sparse/0/points3D.bin"))
    assert xyz.dtype == np.float32 and xyz.shape == (2, 3)
    np.testing.assert_allclose(rgb[0], [1.0, 0.0, 0.2])
    assert seen == [{3, 7}, {7}]


@pytest.mark.parametrize("q", [(1, 0, 0, 0), (0, 0, 0, 1), (0.5, 0.5, 0.5, 0.5)])
def test_qvec_to_rot_is_a_rotation(q):
    r = qvec_to_rot(np.array(q, dtype=float))
    np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(r) == pytest.approx(1.0)


def test_qvec_to_rot_half_turn_about_z():
    np.testing.assert_allclose(qvec_to_rot(np.array([0, 0, 0, 1.0])), np.diag([-1.0, -1.0, 1.0]), atol=1e-12)


def test_intrinsics_per_model():
    np.testing.assert_allclose(intrinsics(0, (100, 50, 40), 0.5), [[50, 0, 25], [0, 50, 20], [0, 0, 1]])
    np.testing.assert_allclose(intrinsics(4, (100, 80, 50, 40, 0.1, 0.2, 0, 0), 1.0),
                               [[100, 0, 50], [0, 80, 40], [0, 0, 1]])
    with pytest.raises(ValueError):
        intrinsics(5, (1,) * 8, 1.0)


def test_load_scene(scene):
    views = load_scene(str(scene))
    assert [v["name"] for v in views] == ["a.jpg", "b.jpg"]  # sorted by name
    b = views[1]
    assert b["id"] == 7 and b["hw"] == (25, 50)
    np.testing.assert_allclose(b["K"], [[37.5, 0, 25], [0, 40, 12.5], [0, 0, 1]])  # 200 -> 50 px: 1/4
    np.testing.assert_allclose(b["viewmat"][:3, 3], [1, 2, 3])
    np.testing.assert_allclose(b["viewmat"][3], [0, 0, 0, 1])
