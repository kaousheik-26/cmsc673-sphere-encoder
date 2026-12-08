"""
unit tests for sphere_ir/latents.py: unit latents, the damage direction, the
one-step correction, angles and consistency scores.

usage:
    python -m pytest tests/test_latents.py
"""

import math

import pytest
import torch

from sphere_ir.latents import (ALPHA_GRID, angle_deg, consistency_by_group, consistency_with_others,
                               corrected, mean_shift, pearson, unit)


def randn(*shape, seed=0):
    """reproducible gaussian noise"""
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def test_alpha_grid_starts_at_no_fix_and_includes_one():
    assert ALPHA_GRID[0] == 0.0 and 1.0 in ALPHA_GRID
    assert list(ALPHA_GRID) == sorted(ALPHA_GRID)


@pytest.mark.parametrize("shape", [(3, 5), (3, 4, 6), (2, 3, 4, 5)])
def test_unit_norms_each_latent(shape):
    z = unit(randn(*shape))
    torch.testing.assert_close(z.flatten(1).norm(dim=1), torch.ones(shape[0]))


def test_mean_shift_is_zero_for_rescaled_clean_latents():
    clean = unit(randn(4, 6, 3))
    d = mean_shift(clean * torch.tensor([2.0, 3.0, 0.5, 7.0]).view(4, 1, 1), clean)
    assert d.shape == (1, 6, 3)
    assert d.abs().max() < 1e-6


def test_mean_shift_averages_the_unit_differences():
    clean = unit(randn(4, 6, 3, seed=1))
    damaged = randn(4, 6, 3, seed=2)
    expected = (unit(damaged) - clean).mean(0, keepdim=True)
    torch.testing.assert_close(mean_shift(damaged, clean), expected)


def test_corrected_without_alpha_is_unchanged():
    z = randn(2, 6, 3)
    assert torch.equal(corrected(z, randn(1, 6, 3, seed=1), 0.0), z)


def test_corrected_scales_the_direction_by_each_norm():
    z, d = randn(2, 6, 3), randn(1, 6, 3, seed=1)
    norms = z.flatten(1).norm(dim=1).view(2, 1, 1)
    torch.testing.assert_close(corrected(z, d, 1.5), z - 1.5 * norms * d)


def test_corrected_with_an_images_own_shift_gives_its_clean_latent():
    """one image: the direction is its own shift, so subtracting it is exact"""
    clean = unit(randn(1, 6, 3))
    damaged = 4.0 * unit(randn(1, 6, 3, seed=1))  # any raw norm
    fixed = corrected(damaged, mean_shift(damaged, clean), 1.0)
    torch.testing.assert_close(fixed, 4.0 * clean)


def test_corrected_with_a_shared_shift_moves_toward_clean():
    """several images damaged the same way: the fix shrinks their angle to clean"""
    clean, d = unit(randn(3, 6, 3)), 0.05 * randn(1, 6, 3, seed=1)
    damaged = 2.0 * unit(clean + d)
    before = angle_deg(damaged.flatten(1), clean.flatten(1), 1)
    after = angle_deg(corrected(damaged, mean_shift(damaged, clean), 1.0).flatten(1), clean.flatten(1), 1)
    assert torch.all(after < before / 3)


@pytest.mark.parametrize("deg", [0.001, 1.0, 45.0, 90.0, 179.0])
def test_angle_deg_known_angles(deg):
    r = math.radians(deg)
    a = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    b = torch.tensor([[math.cos(r), math.sin(r)]], dtype=torch.float64)
    assert angle_deg(a, b, 1).item() == pytest.approx(deg, rel=1e-6, abs=1e-9)


def test_angle_deg_ignores_scale():
    a, b = randn(3, 8), randn(3, 8, seed=1)
    torch.testing.assert_close(angle_deg(a, b, 1), angle_deg(5 * a, 0.1 * b, 1))


def test_pearson():
    a = randn(2, 50)
    torch.testing.assert_close(pearson(a, 3 * a + 1), torch.ones(2))
    torch.testing.assert_close(pearson(a, -a), -torch.ones(2))
    assert pearson(randn(1, 10000), randn(1, 10000, seed=1)).abs().item() < 0.05


def test_consistency_with_others_is_one_for_a_shared_shift():
    shift = randn(1, 10).repeat(5, 1)
    torch.testing.assert_close(consistency_with_others(shift), torch.ones(5))


def test_consistency_with_others_leaves_each_image_out():
    shift = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    # image 0 vs the mean of 1 and 2: orthogonal. image 1 vs mean of 0 and 2: 45 deg
    torch.testing.assert_close(consistency_with_others(shift),
                               torch.tensor([0.0, math.sqrt(0.5), math.sqrt(0.5)]))


def test_consistency_by_group():
    shift = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    cross, same = consistency_by_group(shift, ["a", "a", "b"])
    # a's images vs b's mean shift: orthogonal. b's vs a's: orthogonal
    torch.testing.assert_close(cross, torch.zeros(3))
    torch.testing.assert_close(same[:2], torch.ones(2))  # the two a's agree
    assert math.isnan(same[2].item())  # b has one image
