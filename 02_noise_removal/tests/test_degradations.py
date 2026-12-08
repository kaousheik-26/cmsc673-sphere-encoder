"""
unit tests for sphere_ir/degradations.py: the damage operators, their exact
anchor step, and drawing damaged images.

usage:
    python -m pytest tests/test_degradations.py
"""

import pytest
import torch

from sphere_ir.degradations import (HAZE_AIRLIGHT, Operator, degrade_each, gaussian_otf, random_levels,
                                    sample_levels)
from sphere_ir.tasks import DAMAGES

SIZE = 16
LINEAR = [("denoise", 0.2), ("deblur", 2.0), ("dehaze", 0.3), ("underexpose", 0.1)]


def rand(*shape, seed=0):
    """reproducible uniform noise"""
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


def op(task, level, **kw):
    """an operator on SIZE x SIZE images on the cpu"""
    return Operator(task, level, SIZE, "cpu", **kw)


def test_gaussian_otf_keeps_brightness_and_is_real():
    otf = gaussian_otf(2.0, SIZE, "cpu")
    assert otf.shape == (SIZE, SIZE)
    assert torch.isclose(otf[0, 0].real, torch.tensor(1.0))  # kernel sums to 1
    assert otf.imag.abs().max() < 1e-5  # centered, symmetric kernel


def test_blur_keeps_a_flat_image_and_its_mean():
    blur = op("deblur", 2.0)
    flat = torch.full((1, 3, SIZE, SIZE), 0.3)
    torch.testing.assert_close(blur.forward(flat), flat)
    x = rand(2, 3, SIZE, SIZE)
    torch.testing.assert_close(blur.forward(x).mean((2, 3)), x.mean((2, 3)))


def test_blur_smooths():
    x = rand(1, 3, SIZE, SIZE)
    assert op("deblur", 2.0).forward(x).std() < x.std()


def test_denoise_forward_is_identity():
    x = rand(1, 3, SIZE, SIZE)
    assert torch.equal(op("denoise", 0.3).forward(x), x)


def test_overexpose_forward_clips():
    x = torch.tensor([0.1, 0.4]).view(1, 1, 1, 2)
    torch.testing.assert_close(op("overexpose", 4.0).forward(x), torch.tensor([0.4, 1.0]).view(1, 1, 1, 2))


@pytest.mark.parametrize("task, level", LINEAR)
def test_adjoint_matches_forward(task, level):
    """<A x - A 0, r> == <x, A^T r> for the linear part of A"""
    a = op(task, level)
    x, r = rand(1, 3, SIZE, SIZE, seed=1), rand(1, 3, SIZE, SIZE, seed=2)
    lhs = ((a.forward(x) - a.forward(torch.zeros_like(x))) * r).sum()
    rhs = (x * a.adjoint(r)).sum()
    torch.testing.assert_close(lhs, rhs, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("task, level", LINEAR)
@pytest.mark.parametrize("mu", [0.5, 25.0])
def test_prox_solves_the_anchor_problem(task, level, mu):
    """the gradient of mu ||A x - y||^2 + ||x - z||^2 vanishes at prox(z, y, mu)"""
    a = op(task, level)
    z, y = rand(1, 3, SIZE, SIZE, seed=3), rand(1, 3, SIZE, SIZE, seed=4)
    x = a.prox(z, y, mu)
    grad = mu * a.adjoint(a.forward(x) - y) + (x - z)
    assert grad.abs().max() < 1e-4


@pytest.mark.parametrize("task", list(DAMAGES))
def test_prox_without_weight_returns_z(task):
    z = rand(1, 3, SIZE, SIZE)
    assert op(task, DAMAGES[task].levels[0]).prox(z, z * 0.5, 0.0) is z


def test_overexpose_prox_per_pixel_case():
    k, mu = 2.0, 10.0
    a = op("overexpose", k)
    y = torch.tensor([1.0, 1.0, 0.5]).view(1, 1, 1, 3)  # clipped, clipped, not clipped
    z = torch.tensor([0.8, 0.2, 0.3]).view(1, 1, 1, 3)
    x = a.prox(z, y, mu).flatten()
    assert x[0] == pytest.approx(0.8)  # already bright enough: kept
    assert x[1] == pytest.approx((mu * k + 0.2) / (mu * k * k + 1))  # pulled toward the clip point
    assert x[2] == pytest.approx((mu * k * 0.5 + 0.3) / (mu * k * k + 1))  # linear anchor


def test_undo_reverses_haze_and_exposure():
    x = rand(1, 3, SIZE, SIZE) * 0.2 + 0.1
    for task, level in [("dehaze", 0.3), ("underexpose", 0.1), ("overexpose", 2.0)]:
        a = op(task, level)
        torch.testing.assert_close(a.undo(a.forward(x)), x, atol=1e-6, rtol=0)


def test_undo_is_none_without_a_formula():
    y = rand(1, 3, SIZE, SIZE)
    assert op("deblur", 2.0).undo(y) is None
    assert op("denoise", 0.2).undo(y) is None


def test_init_modes():
    y = rand(1, 3, SIZE, SIZE)
    assert op("deblur", 2.0).init(y, "y") is y
    torch.testing.assert_close(op("deblur", 2.0).init(y, "adjoint"), op("deblur", 2.0).adjoint(y).clamp(0, 1))
    assert op("dehaze", 0.3).init(y, "adjoint") is y  # A^T y would only darken it
    torch.testing.assert_close(op("underexpose", 0.5).init(y * 0.5, "adjoint"), y)


def test_degrade_is_reproducible_and_in_range():
    x = rand(2, 3, SIZE, SIZE)
    a = op("denoise", 0.3)
    y1 = a.degrade(x, torch.Generator().manual_seed(7))
    y2 = a.degrade(x, torch.Generator().manual_seed(7))
    assert torch.equal(y1, y2)
    assert y1.min() >= 0 and y1.max() <= 1
    assert not torch.equal(y1, a.degrade(x, torch.Generator().manual_seed(8)))


def test_degrade_noise_has_the_given_std():
    x = torch.full((1, 3, 64, 64), 0.5)
    y = Operator("denoise", 0.05, 64, "cpu").degrade(x, torch.Generator().manual_seed(0))
    assert (y - x).std().item() == pytest.approx(0.05, rel=0.05)


def test_degrade_without_noise_is_forward():
    x = rand(1, 3, SIZE, SIZE)
    a = op("deblur", 2.0)
    torch.testing.assert_close(a.degrade(x, torch.Generator().manual_seed(0)), a.forward(x).clamp(0, 1))


def test_patchy_haze_map_spans_level_to_one():
    a = op("dehaze", 0.2, haze_map="patchy")
    a.degrade(rand(3, 3, SIZE, SIZE), torch.Generator().manual_seed(0))
    assert a.t.shape == (3, 1, SIZE, SIZE)
    for t in a.t:
        assert t.min().item() == pytest.approx(0.2) and t.max().item() == pytest.approx(1.0)


def test_uniform_haze_mixes_toward_the_airlight():
    x = torch.zeros(1, 3, SIZE, SIZE)
    y = op("dehaze", 0.25).degrade(x, torch.Generator().manual_seed(0))
    torch.testing.assert_close(y, torch.full_like(x, HAZE_AIRLIGHT * 0.75))


def test_overexpose_clips_after_noise():
    x = torch.full((1, 3, 32, 32), 0.6)
    y = Operator("overexpose", 2.0, 32, "cpu", meas_noise=0.01).degrade(x, torch.Generator().manual_seed(0))
    assert torch.all(y == 1.0)  # 1.2 plus noise far below 0.2, clipped to 1


def test_sample_levels_range_and_seed():
    lv = sample_levels(1.5, 4.0, 100, seed=3)
    assert len(lv) == 100 and min(lv) >= 1.5 and max(lv) <= 4.0
    assert lv == sample_levels(1.5, 4.0, 100, seed=3)
    assert lv != sample_levels(1.5, 4.0, 100, seed=4)


@pytest.mark.parametrize("task", list(DAMAGES))
def test_random_levels_stay_in_the_analysis_range(task):
    lv = random_levels(task, 50, seed=0)
    assert min(DAMAGES[task].levels) <= min(lv) and max(lv) <= max(DAMAGES[task].levels)


def test_degrade_each_in_chunks_matches_all_at_once():
    x = rand(5, 3, SIZE, SIZE)
    levels = [0.1, 0.3, 0.2, 0.4, 0.5]
    whole = degrade_each("dehaze", x, levels, SIZE, "cpu", 0.02, seed=1)
    parts = torch.cat([degrade_each("dehaze", x[:2], levels[:2], SIZE, "cpu", 0.02, seed=1, offset=0),
                       degrade_each("dehaze", x[2:], levels[2:], SIZE, "cpu", 0.02, seed=1, offset=2)])
    assert torch.equal(whole, parts)


def test_degrade_each_uses_each_strength():
    x = torch.full((2, 3, SIZE, SIZE), 0.5)
    y = degrade_each("underexpose", x, [0.1, 0.5], SIZE, "cpu", 0.0, seed=0)
    torch.testing.assert_close(y.mean((1, 2, 3)), torch.tensor([0.05, 0.25]))
