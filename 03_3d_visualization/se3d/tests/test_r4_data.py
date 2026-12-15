"""
Unit tests for se3d/routes/r4_lvsm/data.py (DL3DV loading, pose normalisation, Plucker rays, view sampler).

Run: python -m pytest se3d/tests/test_r4_data.py -q
Uses only tiny synthetic scenes (random cameras, small images written to pytest's tmp_path); no real data.
"""
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from se3d.routes.r4_lvsm import data as D


# ---------- synthetic inputs (also used by test_r4_prep_dl3dv.py) ----------

def random_c2w(N, seed=0):
    """N random rigid cameras [N,4,4] float64 (random rotations, centres in a 4-unit box)."""
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(N, 3, 3, dtype=torch.float64, generator=g))
    q = q * torch.linalg.det(q).sign()[:, None, None]  # proper rotations
    c2w = torch.eye(4, dtype=torch.float64).repeat(N, 1, 1)
    c2w[:, :3, :3] = q
    c2w[:, :3, 3] = torch.rand(N, 3, dtype=torch.float64, generator=g) * 4 - 2
    return c2w


def memory_scene(N, size=16, seed=0):
    """A loaded scene as returned by load_prepped(preload=True), with random frames."""
    return {"images": torch.randint(0, 256, (N, 3, size, size), dtype=torch.uint8),
            "K": torch.tensor([[20.0, 20.0, size / 2, size / 2]]).expand(N, 4).clone(), "c2w": random_c2w(N, seed)}


def make_dl3dv_scene(root, n=4, w=48, h=32, downscale=8):
    """Raw DL3DV-style scene: transforms.json (full-res intrinsics, OpenGL c2w) + images_8/*.png of size w x h."""
    (root / f"images_{downscale}").mkdir(parents=True)
    c2w = random_c2w(n, seed=1).numpy()
    frames = []
    for i in range(n):
        Image.fromarray(np.full((h, w, 3), 10 * i, dtype=np.uint8)).save(root / f"images_{downscale}" / f"frame_{i:05d}.png")
        frames.append({"file_path": f"images/frame_{i:05d}.png", "transform_matrix": c2w[i].tolist()})
    meta = {"fl_x": 400.0, "fl_y": 420.0, "cx": w * downscale / 2, "cy": h * downscale / 2, "frames": frames}
    (root / "transforms.json").write_text(json.dumps(meta))
    return meta, c2w


def make_prepped_scene(sdir, n=6, size=16, stride=1):
    """Scene in the prep_dl3dv.py layout: NNNNN.jpg + cams.json."""
    sdir.mkdir(parents=True)
    for i in range(n):
        Image.fromarray(np.full((size, size, 3), 20 * i, dtype=np.uint8)).save(sdir / f"{i:05d}.jpg", quality=95)
    cams = {"K": [20.0, 20.0, 8.0, 8.0], "c2w": random_c2w(n).tolist(), "stride": stride}
    (sdir / "cams.json").write_text(json.dumps(cams))
    return cams


# ---------- pose normalisation ----------

def test_normalise_poses_rotations_stay_orthonormal():
    R = D.normalise_poses(random_c2w(5))[:, :3, :3].double()
    assert torch.allclose(R @ R.transpose(1, 2), torch.eye(3, dtype=torch.float64).expand(5, 3, 3), atol=1e-5)


def test_normalise_poses_centres_at_origin_with_max_scale():
    out = D.normalise_poses(random_c2w(5))
    t = out[:, :3, 3]
    assert torch.allclose(t.mean(0), torch.zeros(3), atol=1e-5)
    assert torch.isclose(t.abs().max(), torch.tensor(1 / 1.35), atol=1e-6)


def test_normalise_poses_mean_axes_become_identity():
    # the mean camera's forward / down axes map to +z / +y
    out = D.normalise_poses(random_c2w(5)).double()
    fwd = torch.nn.functional.normalize(out[:, :3, 2].mean(0), dim=0)
    assert torch.allclose(fwd, torch.tensor([0, 0, 1.0], dtype=torch.float64), atol=1e-5)
    assert abs(out[:, :3, 1].mean(0)[0]) < 1e-5  # mean down has no x component


def test_normalise_poses_ignores_world_rigid_transform_and_scale():
    c2w = random_c2w(5)
    W = random_c2w(1, seed=9)[0]
    moved = W @ c2w
    moved[:, :3, 3] *= 3.0  # also a global scale
    assert torch.allclose(D.normalise_poses(c2w), D.normalise_poses(moved), atol=1e-5)


# ---------- Plucker rays ----------

def test_plucker_shape():
    assert D.plucker(random_c2w(3).float(), torch.tensor([[20.0, 20.0, 8, 8]]).expand(3, 4), size=16).shape == (3, 6, 16, 16)


def test_plucker_directions_are_unit():
    rays = D.plucker(random_c2w(3).float(), torch.tensor([[20.0, 22.0, 7, 9]]).expand(3, 4), size=16)
    assert torch.allclose(rays[:, 3:].norm(dim=1), torch.ones(3, 16, 16), atol=1e-5)


def test_plucker_moment_is_origin_cross_direction():
    c2w = random_c2w(2).float()
    rays = D.plucker(c2w, torch.tensor([[20.0, 20.0, 8, 8]]).expand(2, 4), size=16)
    o = c2w[:, :3, 3, None, None].expand(2, 3, 16, 16)
    assert torch.allclose(rays[:, :3], torch.cross(o, rays[:, 3:], dim=1), atol=1e-5)


def test_plucker_identity_camera_direction_matches_pinhole():
    K = torch.tensor([[10.0, 20.0, 3.0, 5.0]])
    d = D.plucker(torch.eye(4)[None], K, size=8)[0, 3:]  # [3,8,8]
    i, j = 6, 2  # row, column
    expect = torch.tensor([(j + 0.5 - 3.0) / 10.0, (i + 0.5 - 5.0) / 20.0, 1.0])
    assert torch.allclose(d[:, i, j], expect / expect.norm(), atol=1e-6)


# ---------- view sampling ----------

def test_is_heldout_rule():
    assert [i for i in range(20) if D.is_heldout(i, 8)] == [4, 12]


def test_sample_views_train_rules():
    rng = random.Random(0)
    for _ in range(200):
        idx = D.sample_views(80, rng, 4, 15, 30)
        a, b, tgt = idx[0], idx[1], idx[2:]
        assert 15 <= b - a <= 30
        assert not D.is_heldout(a) and not D.is_heldout(b)
        assert len(tgt) == 4 and tgt == sorted(tgt) and len(set(tgt)) == 4
        assert all(a < k < b and not D.is_heldout(k) for k in tgt)


def test_sample_views_heldout_targets_are_heldout_frames():
    rng = random.Random(1)
    for _ in range(200):
        a, b, *tgt = D.sample_views(80, rng, 6, 30, 30, split="heldout")
        assert b - a == 30 and not D.is_heldout(a) and not D.is_heldout(b)
        assert 1 <= len(tgt) <= 6 and all(a < k < b and D.is_heldout(k) for k in tgt)


def test_sample_views_gap_capped_by_scene_length():
    rng = random.Random(2)
    for _ in range(50):
        a, b, *_ = D.sample_views(20, rng, 2, 15, 30)
        assert 0 <= a < b <= 19


def test_sample_views_is_deterministic_for_a_seed():
    assert D.sample_views(80, random.Random(5), 4, 15, 30) == D.sample_views(80, random.Random(5), 4, 15, 30)


def test_sample_views_raises_when_no_sample_exists():
    with pytest.raises(RuntimeError):
        D.sample_views(4, random.Random(0), 6, 2, 3)  # at most 2 frames between the inputs, 6 needed


def test_nearer_input():
    fr = torch.tensor([10, 20, 11, 15, 19, 14, 16])
    assert D.nearer_input(fr).tolist() == [0, 0, 1, 0, 1]  # a tie (15) goes to the first input


def test_sceneviews_item_shapes_and_ranges():
    ds = D.SceneViews([memory_scene(70)], n_tgt=6, min_gap=15, max_gap=30, seed=3)
    it = ds[0]
    # rays are always built at the model resolution (256 px, plucker's default); real frames are 256 px too
    assert it["x"].shape == (8, 3, 16, 16) and it["rays"].shape == (8, 6, 256, 256) and it["frames"].shape == (8,)
    assert 0 <= it["x"].min() and it["x"].max() <= 1
    assert it["scene"] == 0


def test_sceneviews_seeded_items_are_fixed_and_cycle_scenes():
    scenes = [memory_scene(70, seed=0), memory_scene(70, seed=1), memory_scene(70, seed=2)]
    ds = D.SceneViews(scenes, n_tgt=6, min_gap=15, max_gap=30, seed=7)
    assert [ds[i]["scene"] for i in range(6)] == [0, 1, 2, 0, 1, 2]
    assert torch.equal(ds[4]["frames"], ds[4]["frames"]) and torch.equal(ds[4]["rays"], ds[4]["rays"])


def test_sceneviews_rays_use_poses_normalised_over_the_sample():
    sc = memory_scene(70)
    it = D.SceneViews([sc], n_tgt=6, min_gap=15, max_gap=30, seed=1)[0]
    c2w = D.normalise_poses(sc["c2w"][it["frames"].tolist()])
    assert torch.allclose(it["rays"], D.plucker(c2w, sc["K"][it["frames"]]))


def test_sceneviews_held_matches_is_heldout():
    ds = D.SceneViews([memory_scene(70)], holdout_every=6)
    assert [i for i in range(12) if ds.held(i)] == [3, 9]


# ---------- loading ----------

def test_list_scenes_needs_transforms_json(tmp_path):
    (tmp_path / "1K" / "b").mkdir(parents=True)
    (tmp_path / "1K" / "b" / "transforms.json").write_text("{}")
    (tmp_path / "1K" / "a").mkdir()  # incomplete: no transforms.json
    (tmp_path / "2K" / "c").mkdir(parents=True)
    (tmp_path / "2K" / "c" / "transforms.json").write_text("{}")
    assert D.list_scenes(str(tmp_path)) == ["1K/b", "2K/c"]


def test_load_scene_resizes_crops_and_fixes_intrinsics(tmp_path):
    meta, c2w = make_dl3dv_scene(tmp_path, n=3, w=48, h=32)
    sc = D.load_scene(str(tmp_path), size=16, patch=8)
    assert sc["images"].shape == (3, 3, 16, 16) and sc["images"].dtype == torch.uint8
    # 48x32 -> width round(16/32*48/8)*8 = 24, height 16; crop 4 px on the left
    fx, fy, cx, cy = sc["K"][0].tolist()
    assert fx == pytest.approx(400 / 8 * 24 / 48) and fy == pytest.approx(420 / 8 * 16 / 32)
    assert cx == pytest.approx(meta["cx"] / 8 * 24 / 48 - 4) and cy == pytest.approx(meta["cy"] / 8 * 16 / 32)


def test_load_scene_converts_opengl_to_opencv(tmp_path):
    _, c2w = make_dl3dv_scene(tmp_path, n=2)
    out = D.load_scene(str(tmp_path), size=16, patch=8)["c2w"].numpy()
    assert np.allclose(out[:, :3, 0], c2w[:, :3, 0]) and np.allclose(out[:, :3, 3], c2w[:, :3, 3])
    assert np.allclose(out[:, :3, 1], -c2w[:, :3, 1]) and np.allclose(out[:, :3, 2], -c2w[:, :3, 2])


def test_load_prepped_reads_frames_and_cameras(tmp_path):
    cams = make_prepped_scene(tmp_path / "s", n=6)
    sc = D.load_prepped(str(tmp_path / "s"))
    assert sc["images"].shape == (6, 3, 16, 16) and sc["K"].shape == (6, 4)
    assert torch.allclose(sc["c2w"], torch.tensor(cams["c2w"], dtype=torch.float64))


def test_load_prepped_extra_stride_subsamples(tmp_path):
    cams = make_prepped_scene(tmp_path / "s", n=6, stride=1)
    sc = D.load_prepped(str(tmp_path / "s"), preload=False, stride=2)
    assert "images" not in sc and [f[-9:] for f in sc["files"]] == ["00000.jpg", "00002.jpg", "00004.jpg"]
    assert torch.allclose(sc["c2w"], torch.tensor(cams["c2w"], dtype=torch.float64)[::2])


def test_load_prepped_rejects_incompatible_stride(tmp_path):
    make_prepped_scene(tmp_path / "s", n=6, stride=2)
    with pytest.raises(AssertionError):
        D.load_prepped(str(tmp_path / "s"), stride=3)


def test_frames_from_disk_equal_preloaded(tmp_path):
    make_prepped_scene(tmp_path / "s", n=5)
    a, b = D.load_prepped(str(tmp_path / "s")), D.load_prepped(str(tmp_path / "s"), preload=False)
    assert torch.equal(D.frames(a, [4, 1]), D.frames(b, [4, 1]))


def test_prepped_scenes_keeps_order_and_skips_incomplete(tmp_path):
    for s in ("1K/x", "1K/z"):
        make_prepped_scene(tmp_path / s, n=2)
    (tmp_path / "scenes.txt").write_text("1K/z\n1K/y\n1K/x\n2K/w\n")
    assert D.prepped_scenes(3, root=str(tmp_path)) == ["1K/z", "1K/x"]
