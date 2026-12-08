"""
unit tests for inverse/latent_shift.py: scoring a fixed latent through the
restoration loop, and the model's reconstruction ceiling (FakeModel).

usage:
    python -m pytest tests/test_latent_shift.py
"""

import pytest
import torch

import latent_shift as ls
from sphere_ir.degradations import Operator
from sphere_ir.model import null_labels
from sphere_ir.restoration import encode_damaged, restore_from_latent

F32 = torch.float32


@pytest.fixture
def setup(fake_model):
    """16 clean images, their patchy-haze damage and latents"""
    clean = torch.rand((16, 3, 8, 8), generator=torch.Generator().manual_seed(0))
    op = Operator("dehaze", 0.3, 8, "cpu", 0.02, "patchy")
    data = encode_damaged(fake_model, F32, clean, op, seed=0)
    return clean, op, data, null_labels(fake_model, 8, "cpu")


def test_score_matches_the_loop_batch_by_batch(fake_model, metrics, setup):
    clean, op, data, null = setup
    got = ls.score(fake_model, F32, metrics, null, data["z_in"], data, clean, op, 25.0, 2, seed=1)
    ps = []
    for b in (0, 8):
        op.t = data["t"][b // 8]
        torch.manual_seed(1 * 100003 + b)
        x = restore_from_latent(fake_model, data["z_in"][b:b + 8], data["y"][b:b + 8], null, op, 25.0, 2, F32)
        ps.append(metrics(x, clean[b:b + 8])[0])
    assert got["psnr"] == pytest.approx(torch.cat(ps).mean().item())
    assert set(got) == {"psnr", "lpips"}


def test_score_is_reproducible(fake_model, metrics, setup):
    clean, op, data, null = setup
    a = ls.score(fake_model, F32, metrics, null, data["z_in"], data, clean, op, 0.0, 1, seed=2)
    b = ls.score(fake_model, F32, metrics, null, data["z_in"], data, clean, op, 0.0, 1, seed=2)
    assert a == b


def test_ceiling_of_a_perfect_model(fake_model, metrics, setup):
    clean, _, _, null = setup
    assert ls.ceiling(fake_model, F32, metrics, null, clean)["psnr"] > 60
