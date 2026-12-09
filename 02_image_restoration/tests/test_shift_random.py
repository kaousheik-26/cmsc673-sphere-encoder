"""
unit tests for inverse/shift_random.py and inverse/shift_random_ntrain.py:
per-group means and the reported training set sizes.

usage:
    python -m pytest tests/test_shift_random.py
"""

import pytest
import torch

import shift_random as sr
import shift_random_ntrain as srn
from sphere_ir.tasks import DAMAGES, strength_groups


def test_every_method_has_a_column_name():
    assert set(sr.METHODS) <= set(sr.COLUMN_NAMES) and "damaged" in sr.COLUMN_NAMES


def test_group_means():
    levels = [0.1, 0.5, 0.3]
    groups = strength_groups("denoise", levels)  # mild 0, medium 2, heavy 1
    scores = {"none": (torch.tensor([30.0, 10.0, 20.0]), None, torch.tensor([0.1, 0.5, 0.3]))}
    out = sr.group_means(scores, groups, levels, DAMAGES["denoise"].label_fine)
    assert out["all"]["n"] == 3 and out["all"]["strength"] is None
    assert out["all"]["none"]["psnr"] == pytest.approx(20.0)
    assert out["heavy"]["none"] == pytest.approx({"psnr": 10.0, "lpips": 0.5})
    assert out["mild"]["strength"] == ["0.10", "0.10"]


@pytest.mark.parametrize("total, expected", [(4096, [64, 256, 1024, 4096]),
                                             (7169, [64, 256, 1024, 4096, 7169]),
                                             (100, [64, 100]), (64, [64])])
def test_checkpoints_for(total, expected):
    assert srn.checkpoints_for(total) == expected


def test_ntrain_sizes_are_whole_chunks():
    assert all(n % srn.CHUNK == 0 for n in srn.NTRAIN)
