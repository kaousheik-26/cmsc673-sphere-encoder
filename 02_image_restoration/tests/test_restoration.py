"""
unit tests for sphere_ir/restoration.py: noise schedules, the restoration
loop, the one-step fix and encoding damaged images (with the FakeModel).

usage:
    python -m pytest tests/test_restoration.py
"""

import pytest
import torch

from sphere_ir.degradations import Operator
from sphere_ir.latents import corrected
from sphere_ir.model import decode, encode_raw, latent, null_labels
from sphere_ir.restoration import (PASS_ANGLE, encode_damaged, one_step_fix, parse_schedule, restore,
                                   restore_from_latent)

F32 = torch.float32


@pytest.mark.parametrize("spec, angles", [("30", [30.0]), ("10x3", [10.0, 10.0, 10.0]),
                                          ("60-15x4", [60.0, 45.0, 30.0, 15.0]), ("0", [0.0]),
                                          ("20-10x1", [20.0])])
def test_parse_schedule(spec, angles):
    assert parse_schedule(spec) == pytest.approx(angles)


def test_restore_runs_one_pass_per_angle_and_keeps_asked_steps(fake_model, images):
    op = Operator("denoise", 0.1, 8, "cpu")
    x, kept = restore(fake_model, images, null_labels(fake_model, 4, "cpu"), [0.0] * 5, op, 0.0, "y", F32,
                      keep_steps=(1, 3))
    assert fake_model.calls["encode"] == 5
    assert sorted(kept) == [1, 3]
    torch.testing.assert_close(x, images)  # the fake model without noise changes nothing


def test_restore_anchor_pulls_toward_the_measurement(fake_model, images):
    op = Operator("denoise", 0.1, 8, "cpu")
    y = (images + 0.1).clamp(0, 1)
    labels = null_labels(fake_model, 4, "cpu")
    torch.manual_seed(0)
    free, _ = restore(fake_model, y, labels, [30.0] * 2, op, 0.0, "y", F32)
    torch.manual_seed(0)
    anchored, _ = restore(fake_model, y, labels, [30.0] * 2, op, 100.0, "y", F32)
    assert (anchored - y).abs().mean() < (free - y).abs().mean()


@pytest.mark.parametrize("mu", [0.0, 25.0])
def test_restore_from_latent_of_init_equals_restore(fake_model, images, mu):
    op = Operator("deblur", 1.0, 8, "cpu")
    y = op.forward(images)
    labels = null_labels(fake_model, 4, "cpu")
    torch.manual_seed(1)
    a, _ = restore(fake_model, y, labels, [PASS_ANGLE] * 3, op, mu, "adjoint", F32)
    torch.manual_seed(1)
    z = encode_raw(fake_model, op.init(y, "adjoint"), F32)
    b = restore_from_latent(fake_model, z, y, labels, op, mu, 3, F32)
    torch.testing.assert_close(a, b)


def test_one_step_fix_without_direction_reconstructs(fake_model, images):
    labels = null_labels(fake_model, 4, "cpu")
    torch.testing.assert_close(one_step_fix(fake_model, images, torch.zeros(1, 64, 3), labels, F32), images)


def test_one_step_fix_subtracts_alpha_times_the_direction(fake_model, images):
    labels = null_labels(fake_model, 4, "cpu")
    d = 0.05 * torch.randn(1, 64, 3, generator=torch.Generator().manual_seed(0))
    expected = decode(fake_model, corrected(encode_raw(fake_model, images, F32), d, 2.0), labels, F32)
    torch.testing.assert_close(one_step_fix(fake_model, images, d, labels, F32, alpha=2.0), expected)


def test_encode_damaged_outputs(fake_model):
    clean = torch.rand((10, 3, 8, 8), generator=torch.Generator().manual_seed(0))
    op = Operator("dehaze", 0.3, 8, "cpu", meas_noise=0.02, haze_map="patchy")
    out = encode_damaged(fake_model, F32, clean, op, seed=0, bs=4)
    assert out["y"].shape == clean.shape
    assert out["z_clean"].shape == out["z_in"].shape == (10, 64, 3)
    assert [t.shape[0] for t in out["t"]] == [4, 4, 2]  # one haze map per batch
    torch.testing.assert_close(out["z_clean"], latent(fake_model, clean, F32))
    torch.testing.assert_close(out["z_in"], encode_raw(fake_model, op.init(out["y"], "adjoint"), F32))


def test_encode_damaged_is_reproducible_and_can_encode_y(fake_model):
    clean = torch.rand((6, 3, 8, 8), generator=torch.Generator().manual_seed(0))
    op = Operator("deblur", 1.0, 8, "cpu", meas_noise=0.05)
    a = encode_damaged(fake_model, F32, clean, op, seed=3)
    b = encode_damaged(fake_model, F32, clean, op, seed=3, encode="damaged")
    assert torch.equal(a["y"], b["y"])
    torch.testing.assert_close(b["z_in"], encode_raw(fake_model, b["y"], F32))
    assert not torch.allclose(a["z_in"], b["z_in"])  # init(y) is A^T y, not y
