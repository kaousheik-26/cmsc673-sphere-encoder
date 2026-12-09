"""
unit tests for sphere_ir/metrics.py: psnr, the Metrics bundle and computing
them a batch at a time.

usage:
    python -m pytest tests/test_metrics.py
"""

import os.path as osp

import pytest
import torch

from sphere_ir.metrics import Metrics, batched_metrics, psnr

ALEXNET = osp.expanduser("~/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth")


def test_psnr_known_value():
    x = torch.zeros(2, 3, 4, 4)
    ref = torch.full_like(x, 0.1)  # mse 0.01 -> 20 dB
    torch.testing.assert_close(psnr(x, ref), torch.tensor([20.0, 20.0]))


def test_psnr_of_identical_images_is_capped():
    x = torch.rand(1, 3, 4, 4)
    assert psnr(x, x).item() == pytest.approx(100.0)


def test_batched_metrics_matches_one_big_batch(metrics):
    x = torch.rand((10, 3, 4, 4), generator=torch.Generator().manual_seed(0))
    ref = torch.rand((10, 3, 4, 4), generator=torch.Generator().manual_seed(1))
    whole = metrics(x, ref)
    for got, want in zip(batched_metrics(metrics, x, ref, bs=3), whole):
        torch.testing.assert_close(got, want)


@pytest.mark.skipif(not osp.exists(ALEXNET), reason="lpips' AlexNet weights are not downloaded")
def test_metrics_on_identical_and_different_images():
    m = Metrics("cpu")
    x = torch.rand((2, 3, 64, 64), generator=torch.Generator().manual_seed(0))
    p, s, lp = m(x, x)
    assert p.shape == s.shape == lp.shape == (2,)
    assert torch.all(s > 0.99) and torch.all(lp < 1e-4)
    _, s2, lp2 = m(x, 1 - x)
    assert torch.all(s2 < s) and torch.all(lp2 > lp)
