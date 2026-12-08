"""
unit tests for inverse/latent_analysis.py: its helpers, and the analysis and
plot of one damage type run on the FakeModel.

usage:
    python -m pytest tests/test_latent_analysis.py
"""

from types import SimpleNamespace

import torch

import latent_analysis as la
from sphere_ir.model import null_labels
from sphere_ir.tasks import DAMAGES


def test_quartiles():
    assert la.quartiles(torch.arange(5.0)) == [1.0, 2.0, 3.0]


def test_setting_text():
    assert la.setting_text(DAMAGES["deblur"]) == "anchor weight 1000, 3 passes"
    assert la.setting_text(DAMAGES["denoise"]) == "no anchor, 1 pass"


def test_analyze_and_plot(fake_model, tmp_path):
    clean = torch.rand((8, 3, 8, 8), generator=torch.Generator().manual_seed(0))
    cfg = SimpleNamespace(image_size=8, patch_size=1)  # the fake model has one token per pixel
    null = null_labels(fake_model, 8, "cpu")
    res, coords, maps = la.analyze(fake_model, cfg, torch.float32, clean, null, "denoise",
                                   SimpleNamespace(seed=0))
    levels = DAMAGES["denoise"].levels
    assert [r["level"] for r in res["levels"]] == list(levels)
    angles = [r["angle"][1] for r in res["levels"]]
    assert angles == sorted(angles)  # more noise, larger shift
    assert res["refs"]["through_model"] < 1e-2  # the fake model reconstructs exactly
    # the fake latent is the image, so token angle follows the pixel change
    assert all(r["token_pixel_corr"] > 0.5 for r in res["levels"])
    assert coords.shape == (len(levels) + 1, 8, 2)
    assert maps["y"].shape == (len(la.EXAMPLES), 3, 8, 8)

    path = tmp_path / "latent_denoise.png"
    la.plot("denoise", res, coords, maps, clean, str(path))
    assert path.stat().st_size > 0
