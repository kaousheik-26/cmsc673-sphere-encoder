"""
Unit tests for se3d/gs/gt_ceiling.py (CLI defaults, view loading, per-object averaging).
The GS fit itself needs a GPU and the GSO renders and is not tested here.

Run: python -m pytest se3d/tests/test_gs_gt_ceiling.py -q
"""
import json
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from se3d.gs import gt_ceiling as G


def test_parser_defaults_are_unchanged():
    a = G.build_parser().parse_args([])
    assert (a.objects, a.iters, a.lpips_weight) == (None, 2000, 0.0)
    assert a.out == "/fs/nexus-scratch/vinayakg/se3d/results/0a_gs_gt_ceiling"


def test_mean_over_objects():
    m = lambda p: {"psnr": p, "lpips_vgg": p / 100}
    rows = {"a": {"fit_s": 1.0, "train": m(10.0), "interleaved": m(20.0), "extrapolated": m(30.0)},
            "b": {"fit_s": 3.0, "train": m(12.0), "interleaved": m(22.0), "extrapolated": m(34.0)}}
    agg = G.mean_over_objects(rows, "a")
    assert agg["fit_s"] == 2.0
    assert agg["train"] == {"psnr": 11.0, "lpips_vgg": pytest.approx(0.11)}
    assert agg["extrapolated"]["psnr"] == 32.0


def test_load_views(tmp_path):
    frames = []
    for i in range(3):
        rgba = np.zeros((4, 4, 4), np.uint8)
        rgba[..., 3] = 255 * (i % 2)
        Image.fromarray(rgba).save(tmp_path / f"{i:03d}.png")
        if i != 2:  # view 2 has no depth file -> zeros
            np.save(tmp_path / f"{i:03d}_depth.npy", np.full((4, 4), i + 1.0, np.float32))
        frames.append({"file": f"{i:03d}.png", "depth": f"{i:03d}_depth.npy", "w2c": np.eye(4).tolist()})
    json.dump({"K": np.eye(3).tolist(), "frames": frames}, open(tmp_path / "cameras.json", "w"))
    v = G.load_views(str(tmp_path), [1, 2], device="cpu")
    assert v["rgb"].shape == (2, 4, 4, 3) and v["w2c"].shape == (2, 4, 4) and v["K"].shape == (3, 3)
    assert v["alpha"][0].min() == 1.0 and v["alpha"][1].max() == 0.0
    assert v["depth"][0].min() == 2.0 and v["depth"][1].max() == 0.0
    assert [f["file"] for f in v["frames"]] == ["001.png", "002.png"]
    assert G.load_views(str(tmp_path), device="cpu")["rgb"].shape[0] == 3


def test_help_exits_zero():
    r = subprocess.run([sys.executable, "-m", "se3d.gs.gt_ceiling", "--help"], capture_output=True)
    assert r.returncode == 0
