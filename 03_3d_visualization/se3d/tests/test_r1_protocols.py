"""
Unit tests for se3d/routes/r1_protocols.py: alternating target order, orbit radius from camera
axes, metric summary and the command line. The protocol runs need a GPU and data.

Run: python -m pytest se3d/tests/test_r1_protocols.py -q
"""
import numpy as np
import pytest
import torch

from se3d.geometry.cameras import orbit_w2c
from se3d.routes import r1_protocols as RP


def test_alt_order_alternates_sides():
    assert RP.alt_order(16)[:5] == [1, 15, 2, 14, 3]
    assert sorted(RP.alt_order(16)) == list(range(1, 16))
    assert RP.alt_order(4) == [1, 3, 2]


def test_orbit_radius_from_axes_on_a_circle():
    w2c = torch.tensor(np.stack([orbit_w2c(a, 20.0, 2.5) for a in (0, 40, 80, 120)]), dtype=torch.float32)
    assert RP.orbit_radius_from_axes(w2c) == pytest.approx(2.5, abs=1e-4)


def test_summarize_means_float_metrics_only():
    per = {"a": {"psnr": 10.0, "lpips": 0.2, "angles": [1, 2]}, "b": {"psnr": 20.0, "lpips": 0.4, "angles": [3]}}
    assert RP.summarize(per) == pytest.approx({"psnr": 15.0, "lpips": 0.3})


def test_parser():
    p = RP.build_parser()
    a = p.parse_args(["--protocol", "co3d", "--out", "o", "--lam", "0.5"])
    assert a.protocol == "co3d" and a.objects is None and a.lam == 0.5 and a.schedule is None
    with pytest.raises(SystemExit):
        p.parse_args(["--protocol", "sv3d21", "--out", "o"])
