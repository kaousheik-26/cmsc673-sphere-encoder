"""Unit tests for the helpers of se3d/routes/r5_se3d/scoreboard.py (masked PSNR, sharding, folder names). CPU.
Run: python -m pytest se3d/tests/test_se3d_scoreboard.py -q"""
import math

import torch

from se3d.routes.r5_se3d.scoreboard import method_name, mpsnr, shard_indices


def test_mpsnr_counts_object_pixels_only():
    gt = torch.ones(1, 3, 32, 32); gt[:, :, 12:20, 12:20] = 0.5
    pred = gt.clone(); pred[:, :, 12:20, 12:20] = 0.6  # error 0.1 on the object only
    m = mpsnr(pred, gt).item()
    from se3d.eval.metrics import psnr
    assert m < psnr(pred, gt).item()  # the white background gives plain PSNR a bonus
    fg = torch.nn.functional.max_pool2d(((gt.amin(1, keepdim=True) < 0.97)).float(), 11, 1, 5).sum().item()
    assert abs(m - (-10 * math.log10(0.01 * 64 / fg))) < 1e-3
    assert mpsnr(gt, gt).item() == 100.0  # identical images hit the 1e-10 floor


def test_shard_indices():
    assert shard_indices(10, 0, 1) == list(range(10))
    assert shard_indices(10, 1, 4) == [1, 5, 9]
    assert sorted(sum((shard_indices(10, k, 4) for k in range(4)), [])) == list(range(10))


def test_method_name():
    assert method_name("cond:3:A", "clean60k") == "clean60k__cond_3_A"
    assert method_name("cfg:A") == "cfg_A"
    assert method_name("from:/x/run/row/", "t") == "t__row_m"
    assert method_name("real", "", 2, 4) == "real_sh2of4"
