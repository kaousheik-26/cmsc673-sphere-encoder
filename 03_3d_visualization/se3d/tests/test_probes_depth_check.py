"""
Unit tests for se3d/probes/depth_check.py (per-view depth error statistics).
The probe itself needs a GPU and the MoGe-2 weights and is not run here.

Run: python -m pytest se3d/tests/test_probes_depth_check.py -q
"""
import sys

import pytest
import torch

from se3d.probes import depth_check as D


def _masks():
    m = torch.zeros(16, 16, dtype=torch.bool)
    m[2:14, 2:14] = True
    return m


def test_perfect_depth_has_zero_error():
    m = _masks()
    gt = torch.where(m, torch.tensor(2.0), torch.tensor(0.0))
    s = D.view_depth_stats(gt.clone(), gt, m, m)
    assert s["absrel"] == 0 and s["d105"] == 1 and s["absrel_edge"] == 0 and s["mask_iou_moge"] == 1


def test_edge_error_is_separated_from_interior():
    m = _masks()
    gt = torch.where(m, torch.tensor(2.0), torch.tensor(0.0))
    da = gt.clone()
    da[2, 2:14] = 2.2  # 10 % error on the top silhouette row only
    s = D.view_depth_stats(da, gt, m, m)
    assert s["absrel_edge"] > 0 and s["absrel_interior"] == 0
    assert s["d105"] == pytest.approx(1 - 12 / 144)


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["depth_check", "--help"])
    with pytest.raises(SystemExit) as e:
        D.main()
    assert e.value.code == 0
