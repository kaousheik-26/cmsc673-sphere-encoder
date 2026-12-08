"""
Unit tests for se3d/probes/scale_check.py (candidate depth-scale rules on a synthetic plane).
The probe itself needs a GPU and the MoGe-2 weights and is not run here.

Run: python -m pytest se3d/tests/test_probes_scale_check.py -q
"""
import math
import sys

import pytest
import torch

from se3d.geometry.cameras import orbit_w2c
from se3d.probes import scale_check as S


def test_rules_on_a_fronto_parallel_square():
    H = W = 32
    K = torch.tensor([[32.0, 0, 16], [0, 32.0, 16], [0, 0, 1]])
    w2c = torch.tensor(orbit_w2c(0.0, 0.0, 1.5), dtype=torch.float32)
    m = torch.zeros(H, W, dtype=torch.bool)
    m[8:24, 8:24] = True
    d = torch.full((H, W), 0.75)  # half the true distance: every depth rule should give s = 2
    r = S.rules(d, m, K, w2c)
    for k in ("q50", "q75", "q90", "q95", "mean"):
        assert r[k] == pytest.approx(2.0)
    assert r["geo_q90_aabb"] == pytest.approx(math.sqrt(r["q90"] * r["aabb_unit"]))
    assert r["centre_k1"] < r["centre_k0.5"]  # thicker object -> centre farther -> smaller scale
    # the square is 16 px wide at f=32 and depth 0.75 -> lateral side ~0.375
    assert 1 / r["lateral_unit"] == pytest.approx(15 / 32 * 0.75, rel=1e-4)


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["scale_check", "--help"])
    with pytest.raises(SystemExit) as e:
        S.main()
    assert e.value.code == 0
