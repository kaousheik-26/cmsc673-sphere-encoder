"""
unit tests for inverse/shift_direct.py: decoding latents and scoring them.

usage:
    python -m pytest tests/test_shift_direct.py
"""

import pytest
import torch

import shift_direct as sd
from sphere_ir.model import encode_raw, null_labels

F32 = torch.float32


def test_mean_scores_of_unchanged_latents(fake_model, metrics):
    clean = torch.rand((10, 3, 8, 8), generator=torch.Generator().manual_seed(0))
    null = null_labels(fake_model, 8, "cpu")
    means, decoded = sd.mean_scores(fake_model, F32, metrics, null, encode_raw(fake_model, clean, F32), clean)
    torch.testing.assert_close(decoded, clean)
    assert means["psnr"] > 60 and means["lpips"] < 1e-5


def test_mean_scores_averages_over_all_images(fake_model, metrics):
    clean = torch.full((10, 3, 8, 8), 0.5)
    z = torch.zeros(10, 64, 3)  # decodes to mid gray: the clean image
    z[:8] = 0.2  # decodes to 0.6: mse 0.01, 20 dB
    means, _ = sd.mean_scores(fake_model, F32, metrics, null_labels(fake_model, 8, "cpu"), z, clean)
    assert means["psnr"] == pytest.approx((8 * 20.0 + 2 * 100.0) / 10, rel=1e-5)
