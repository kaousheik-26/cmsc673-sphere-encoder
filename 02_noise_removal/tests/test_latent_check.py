"""
unit tests for splat/latent_check.py: pairing renders with photos, the
leave-one-scene-out fix and the summaries it writes.

usage:
    python -m pytest tests/test_latent_check.py
"""

import math

import pytest
import torch
from PIL import Image

from sphere_ir.latents import corrected
from splat import latent_check as lc


def test_pair_paths(tmp_path):
    splat, data = tmp_path / "splat", tmp_path / "data"
    for scene, names in [("garden", ["DSC1", "DSC9"]), ("bonsai", ["DSC2"])]:
        (splat / scene / "6" / "renders").mkdir(parents=True)
        (data / scene / "images_4").mkdir(parents=True)
        for n in names:
            Image.new("RGB", (4, 4)).save(splat / scene / "6" / "renders" / f"{n}.png")
            Image.new("RGB", (4, 4)).save(data / scene / "images_4" / f"{n}.JPG")
    renders, scenes, names, photos = lc.pair_paths(str(splat), str(data), "6")
    assert scenes == ["bonsai", "garden", "garden"] and names == ["DSC2", "DSC1", "DSC9"]
    assert photos[1].endswith("garden/images_4/DSC1.JPG")
    assert lc.pair_paths(str(splat), str(data), "12")[0] == []


def test_leave_scene_out_fix_uses_only_other_scenes():
    z = torch.randn((4, 5, 2), generator=torch.Generator().manual_seed(0))
    shift = torch.randn((4, 5, 2), generator=torch.Generator().manual_seed(1))
    scenes = ["a", "b", "a", "c"]
    fixed = lc.leave_scene_out_fix(lambda x: x * 10, z, shift, scenes)
    d_a = shift[[1, 3]].mean(0, keepdim=True)  # from b and c only
    torch.testing.assert_close(fixed[[0, 2]], 10 * corrected(z[[0, 2]], d_a, 1.0))
    d_b = shift[[0, 2, 3]].mean(0, keepdim=True)
    torch.testing.assert_close(fixed[1:2], 10 * corrected(z[1:2], d_b, 1.0))


def scores_for(n):
    """psnr, ssim, lpips per image for one image set"""
    return (torch.arange(n, dtype=torch.float32) + 20, torch.zeros(n), torch.full((n,), 0.25))


def test_summarize_setting():
    scenes = ["a", "a", "b"]
    res = lc.summarize_setting(scenes, torch.tensor([1.0, 3.0, 2.0]), torch.tensor([0.1, 0.3, 0.5]),
                               torch.tensor([0.9, 0.7, float("nan")]), {"fix": scores_for(3)})
    assert res["n"] == 3 and res["scenes"] == ["a", "b"] and res["angle"] == 2.0
    assert res["cross_scene"] == pytest.approx(0.3)
    assert res["same_scene"] == pytest.approx(0.8)  # nan ignored
    assert res["cross_scene_by_scene"] == pytest.approx({"a": 0.2, "b": 0.5})
    assert res["fix"] == {"psnr": 21.0, "lpips": 0.25}


def test_per_image_rows():
    rows = lc.per_image_rows("6", ["a", "b"], ["x", "y"], torch.tensor([1.23456, 2.0]),
                             torch.tensor([0.123456, 0.2]), torch.tensor([0.5, float("nan")]),
                             {"render": scores_for(2)})
    assert rows[0] == {"setting": "6", "scene": "a", "image": "x", "angle": 1.235, "cross_scene": 0.1235,
                       "same_scene": 0.5, "render_psnr": 20.0, "render_lpips": 0.25}
    assert math.isnan(rows[1]["same_scene"])


def test_median_angle_between_groups_skips_same_group_pairs():
    z = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert lc.median_angle_between_groups(z, ["a", "a", "b"]) == pytest.approx(90.0)


def test_references_are_known_damages():
    from sphere_ir.tasks import DAMAGES
    assert all(task in DAMAGES for _, task, _, _ in lc.REFERENCES)
