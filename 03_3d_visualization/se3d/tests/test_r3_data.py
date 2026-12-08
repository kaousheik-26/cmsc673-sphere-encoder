"""
Unit tests for se3d/routes/r3_adapter/data.py (dataset and camera normalisation).

Run:  python -m pytest se3d/tests/test_r3_data.py -q
Objects are tiny synthetic render folders written to pytest's tmp_path.
"""
import json

import numpy as np
import pytest
import torch
from PIL import Image

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r3_adapter.data import (
    ObjaverseViews, camera_scale, held_out_views, list_objects, load_rgba_white, normalise_cameras,
)

K8 = [[8.0, 0, 4], [0, 8.0, 4], [0, 0, 1]]


def make_object(root, name, n_views=6, per_frame_K=False, radius=1.5):
    """Write <root>/<name>/{NN.png, cameras.json}; view k is a flat opaque image of grey level 10 k."""
    d = root / name
    d.mkdir(parents=True)
    frames = []
    for k in range(n_views):
        img = np.zeros((8, 8, 4), np.uint8)
        img[..., :3] = 10 * k
        img[..., 3] = 255
        Image.fromarray(img, "RGBA").save(d / f"{k:02d}.png")
        f = {"file": f"{k:02d}.png", "w2c": orbit_w2c(360.0 * k / n_views, 20.0, radius).tolist()}
        if per_frame_K:
            f["K"] = K8
        frames.append(f)
    meta = {"frames": frames} if per_frame_K else {"K": K8, "frames": frames}
    (d / "cameras.json").write_text(json.dumps(meta))
    return d


def view_ids(item):
    """Recover the view index of every image of an item from its grey level."""
    return [round(v * 255 / 10) for v in item["x"][:, 0, 0, 0].tolist()]


# ---------------------------------------------------------------- helpers
def test_list_objects_skips_folders_without_cameras(tmp_path):
    make_object(tmp_path, "b")
    make_object(tmp_path, "a")
    (tmp_path / "empty").mkdir()
    assert list_objects(tmp_path) == ["a", "b"]


def test_held_out_views():
    assert held_out_views(20) == [3, 10, 17]
    assert held_out_views(3) == []


def test_load_rgba_white_composites_on_white(tmp_path):
    img = np.zeros((2, 2, 4), np.uint8)
    img[0, 0] = [255, 0, 0, 255]   # opaque red
    img[0, 1] = [255, 0, 0, 0]     # transparent
    img[1, 0] = [0, 0, 0, 51]      # 20 % black
    Image.fromarray(img, "RGBA").save(tmp_path / "x.png")
    rgb, a = load_rgba_white(tmp_path / "x.png")
    assert rgb.shape == (2, 2, 3) and a.shape == (2, 2) and rgb.dtype == np.float32
    assert np.allclose(rgb[0, 0], [1, 0, 0])
    assert np.allclose(rgb[0, 1], [1, 1, 1])
    assert np.allclose(rgb[1, 0], 0.8, atol=1e-6)
    assert a[1, 0] == pytest.approx(0.2)


# ---------------------------------------------------------------- camera normalisation
def test_camera_scale_src_dist_is_inverse_distance():
    assert camera_scale(orbit_w2c(30, 20, 4.0), mode="src_dist") == pytest.approx(0.25)


def test_camera_scale_all_views_hand_value():
    # source at the origin looking down +z, second camera 3 units to the side: max |centre| = 3 -> 2/3
    ref = np.eye(4)
    other = np.eye(4)
    other[:3, 3] = [-3.0, 0, 0]  # centre = -R^T t = (3, 0, 0)
    assert camera_scale(ref, np.stack([ref, other]), "all_views") == pytest.approx(2 / 3)


def test_camera_scale_all_views_custom_bound():
    ref, other = np.eye(4), np.eye(4)
    other[:3, 3] = [0, 0, -4.0]
    assert camera_scale(ref, np.stack([ref, other]), "all_views", bound=1.0) == pytest.approx(0.25)


def test_normalise_cameras_reference_becomes_identity():
    W = np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90, 200)])
    rel, _ = normalise_cameras(W, 1, mode="src_dist")
    assert np.allclose(rel[1], np.eye(4))


def test_normalise_cameras_scales_translation_only():
    W = np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90, 200)])
    rel, s = normalise_cameras(W, 0, mode="src_dist")
    raw = np.stack([w @ np.linalg.inv(W[0]) for w in W])
    assert s == pytest.approx(1 / 1.5)
    assert np.allclose(rel[:, :3, :3], raw[:, :3, :3])
    assert np.allclose(rel[:, :3, 3], raw[:, :3, 3] * s)


def test_normalise_cameras_all_views_uses_given_camera_set():
    W = np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90)])
    far = np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 90, 180)])  # adds a camera 3 units from the source
    _, s_pair = normalise_cameras(W, 0)
    _, s_all = normalise_cameras(W, 0, far)
    assert s_all < s_pair


# ---------------------------------------------------------------- ObjaverseViews
def test_dataset_default_objects_and_length(tmp_path):
    make_object(tmp_path, "a")
    make_object(tmp_path, "b")
    ds = ObjaverseViews(str(tmp_path))
    assert ds.objs == ["a", "b"] and len(ds) == 2
    assert len(ObjaverseViews(str(tmp_path), length=7)) == 7


def test_item_shapes_and_types(tmp_path):
    make_object(tmp_path, "a")
    it = ObjaverseViews(str(tmp_path), n_src=1, n_tgt=3)[0]
    assert it["x"].shape == (4, 3, 8, 8) and it["alpha"].shape == (4, 8, 8)
    assert it["K"].shape == (4, 3, 3) and it["w2c"].shape == (4, 4, 4)
    assert all(it[k].dtype == torch.float32 for k in ("x", "alpha", "K", "w2c"))
    assert it["obj"] == "a" and it["x"].min() >= 0 and it["x"].max() <= 1


def test_item_first_camera_is_identity_and_views_distinct(tmp_path):
    make_object(tmp_path, "a")
    it = ObjaverseViews(str(tmp_path), n_src=1, n_tgt=3)[0]
    assert torch.allclose(it["w2c"][0], torch.eye(4), atol=1e-6)
    assert len(set(view_ids(it))) == 4


def test_item_src_dist_scale(tmp_path):
    make_object(tmp_path, "a", radius=2.5)
    it = ObjaverseViews(str(tmp_path), cam_norm="src_dist")[0]
    assert it["scale"] == pytest.approx(0.4)


def test_deterministic_items_repeat(tmp_path):
    make_object(tmp_path, "a", n_views=12)
    ds = ObjaverseViews(str(tmp_path), deterministic=True, seed=5)
    assert view_ids(ds[0]) == view_ids(ds[0])
    assert torch.equal(ds[3]["w2c"], ds[3]["w2c"])


def test_view_pools_are_respected(tmp_path):
    make_object(tmp_path, "a", n_views=12)
    ds = ObjaverseViews(str(tmp_path), n_src=1, n_tgt=2, src_views=[0, 1], tgt_views=[1, 5, 7, 40])
    for i in range(10):
        ids = view_ids(ds[i])
        assert ids[0] in (0, 1) and set(ids[1:]) <= {1, 5, 7} and ids[0] not in ids[1:]


def test_global_K_and_per_frame_K_agree(tmp_path):
    make_object(tmp_path, "g")
    make_object(tmp_path, "p", per_frame_K=True)
    for name in ("g", "p"):
        it = ObjaverseViews(str(tmp_path), [name])[0]
        assert torch.equal(it["K"], torch.tensor(K8).expand(4, 3, 3))


def test_index_wraps_over_objects(tmp_path):
    make_object(tmp_path, "a")
    make_object(tmp_path, "b")
    ds = ObjaverseViews(str(tmp_path), length=5)
    assert [ds[i]["obj"] for i in range(5)] == ["a", "b", "a", "b", "a"]
