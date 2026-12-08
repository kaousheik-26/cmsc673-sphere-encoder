"""
Unit tests for se3d/probes/p5_projection.py (the warp + hygiene + pre-fill input builder, on CPU).
The SE2 projection loop needs a GPU and the SE2 / Inception weights and is not run here.

Run: python -m pytest se3d/tests/test_probes_p5_projection.py -q
"""
import sys

import pytest
import torch

from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.probes import p5_projection as P


def _views(az_tgt):
    rgb = torch.ones(2, 256, 256, 3)
    rgb[:, 96:160, 96:160] = torch.tensor([0.8, 0.2, 0.1])
    depth = torch.zeros(2, 256, 256)
    depth[:, 96:160, 96:160] = 1.5
    w2c = torch.stack([torch.tensor(orbit_w2c(a, 30.0, 1.5), dtype=torch.float32) for a in (0.0, az_tgt)])
    return {"rgb": rgb, "depth": depth, "w2c": w2c, "K": torch.tensor(syncdreamer_K(256), dtype=torch.float32)}


def test_warped_inputs_identity_warp_keeps_the_object():
    x, known, gen = P.warped_inputs(_views(0.0), 1)
    assert x.shape == (256, 256, 3) and known.shape == (256, 256) and gen.shape == (256, 256)
    assert torch.allclose(x[110:150, 110:150], torch.tensor([0.8, 0.2, 0.1]), atol=1e-2)
    assert torch.allclose(x[5, 5], torch.ones(3))  # far background is white and known
    assert bool(known[110:150, 110:150].all()) and bool(known[5, 5])


def test_warped_inputs_side_view_has_unknown_pixels():
    _, known, gen = P.warped_inputs(_views(60.0), 1)
    assert (~known).any() and gen.any()


def test_help_exits_cleanly(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["p5_projection", "--help"])
    with pytest.raises(SystemExit) as e:
        P.main()
    assert e.value.code == 0
