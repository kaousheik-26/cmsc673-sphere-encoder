"""
Unit tests for se3d/eval/metrics.py (PSNR, SSIM, LPIPS, all_metrics).
LPIPS tests run only when the VGG16 backbone weights are already in the torch hub cache.

Run: python -m pytest se3d/tests/test_eval_metrics.py -q
"""
import math
import os.path as osp

import pytest
import torch

from se3d.eval import metrics as M

_VGG = osp.join(torch.hub.get_dir(), "checkpoints", "vgg16-397923af.pth")
needs_vgg = pytest.mark.skipif(not osp.exists(_VGG), reason="VGG16 weights not in the torch hub cache")


def test_batch_and_mask_shapes():
    assert M._b(torch.zeros(3, 4, 4)).shape == (1, 3, 4, 4)
    assert M._m(torch.ones(4, 4)).shape == (1, 1, 4, 4)
    assert M._m(torch.ones(2, 4, 4)).shape == (2, 1, 4, 4)
    assert M._m(torch.ones(2, 1, 4, 4, dtype=torch.bool)).dtype == torch.float32


def test_psnr_known_values():
    gt = torch.zeros(2, 3, 4, 4)
    assert M.psnr(gt, gt).tolist() == pytest.approx([100.0, 100.0])
    assert M.psnr(gt + 0.1, gt).tolist() == pytest.approx([20.0, 20.0], abs=1e-4)
    assert M.psnr(torch.zeros(3, 4, 4), torch.zeros(3, 4, 4)).shape == (1,)


def test_psnr_mask_ignores_outside_pixels():
    gt = torch.zeros(1, 3, 4, 4)
    pred = gt.clone()
    pred[..., 2:] = 1.0  # wrong only in the right half
    mask = torch.zeros(4, 4)
    mask[:, :2] = 1
    assert M.psnr(pred, gt, mask).item() == pytest.approx(100.0)
    assert M.psnr(pred, gt).item() == pytest.approx(-10 * math.log10(0.5), abs=1e-4)


def test_gauss_window_is_normalised():
    w = M._gauss()
    assert w.shape == (3, 1, 11, 11)
    assert torch.allclose(w.sum((1, 2, 3)), torch.ones(3))


def test_ssim_identical_and_different():
    x = torch.rand(2, 3, 16, 16)
    assert torch.allclose(M.ssim(x, x), torch.ones(2), atol=1e-5)
    assert (M.ssim(x, 1 - x) < 0.5).all()
    mask = torch.ones(2, 16, 16)
    assert torch.allclose(M.ssim(x, 1 - x, mask), M.ssim(x, 1 - x), atol=1e-6)


@needs_vgg
def test_lpips_identical_is_zero_and_masked_composites_white():
    x = torch.rand(1, 3, 32, 32)
    assert M.lpips(x, x).item() == pytest.approx(0.0, abs=1e-6)
    zero = torch.zeros(1, 32, 32)
    assert M.lpips(x, torch.rand(1, 3, 32, 32), mask=zero).item() == pytest.approx(0.0, abs=1e-6)


@needs_vgg
def test_all_metrics_keys():
    x = torch.rand(1, 3, 32, 32)
    out = M.all_metrics(x, x)
    assert set(out) == {"psnr", "ssim", "lpips_vgg"}
    out = M.all_metrics(x, x, torch.ones(1, 32, 32))
    assert {"psnr_masked", "ssim_masked", "lpips_vgg_masked"} <= set(out)
    assert all(isinstance(v, float) for v in out.values())
