"""Unit tests for se3d/routes/r5_se3d/sample.py (sampling loop, guidance, selection helpers). CPU, tiny model.
Run: python -m pytest se3d/tests/test_se3d_sample.py -q"""
import math

import numpy as np
import torch
import torch.nn.functional as F

from se3d.routes.r5_se3d.sample import (CONFIGS, FV, config, config_name, fg_fraction, generate, guidance_schedule,
                                        select_diverse, strip)
from se3d.tests.se3d_fakes import TINY, tiny_se3d


def test_configs_by_letter():
    assert config_name("A") == "A 85x4 (current)" and config("A") == ([85, 85, 85, 85], False)
    assert config(" J") == ([85, 85, 85, 85], True)
    assert len({k[0] for k in CONFIGS}) == len(CONFIGS) and FV == [0, 3, 6, 9]


def test_guidance_schedule():
    assert guidance_schedule(3.0, 4) == [3.0] * 4
    assert guidance_schedule([5.0, 2.0], 4) == [5.0, 2.0, 2.0, 2.0]


def test_generate_shape_sphere_and_seed_determinism():
    m = tiny_se3d()
    out = generate(m, [1, 2], [85, 85], False, TINY["K"])
    assert out.shape == (2, TINY["K"], TINY["N"], TINY["C_in"]) and out.dtype == torch.float32
    assert torch.allclose(out.flatten(2).norm(dim=2), torch.full((2, TINY["K"]), math.sqrt(TINY["N"] * TINY["C_in"])), atol=1e-3)
    one = generate(m, [2], [85, 85], False, TINY["K"])
    assert torch.allclose(out[1], one[0], atol=1e-5)  # a sample depends only on its own seed
    assert not torch.allclose(out[0], out[1])


def test_generate_guidance_and_clean_step():
    m = tiny_se3d(cond_dim=5)
    torch.nn.init.normal_(m.null)
    c = torch.randn(1, 5)
    plain = generate(m, [0], [85], False, TINY["K"], c=c, w=1.0)
    guided = generate(m, [0], [85], False, TINY["K"], c=c, w=3.0)
    assert not torch.allclose(plain, guided)
    with torch.no_grad():  # w = 1 with a caption = one conditional decode of the same starting noise
        g = torch.Generator().manual_seed(0)
        from se3d.routes.r5_se3d.model import sph
        z0 = sph(torch.randn(1, m.n_lat, m.C_lat, generator=g))
        assert torch.allclose(plain, m.decode(z0, torch.full((1,), 85.0), c), atol=1e-5)
    assert generate(m, [0], [85], True, TINY["K"]).shape == plain.shape


def test_fg_fraction():
    x = torch.ones(2, 3, 3, 4, 4)
    x[0, :, :, :2] = 0.0  # top half of every view dark
    assert torch.allclose(fg_fraction(x), torch.tensor([0.5, 0.0]))


def test_select_diverse_rules():
    fts = F.normalize(torch.tensor([[1.0, 0], [1.0, 0.01], [0, 1.0], [0.7, 0.7], [0.0, -1.0]]), dim=1)
    sims = np.array([0.9, 0.8, 0.7, 0.6, 0.95])
    nns = np.array([0, 1, 2, 2, 3])
    fgs = np.array([0.5, 0.5, 0.5, 0.5, 0.01])  # sample 4 is nearly empty
    # 4: empty; 0: chosen; 1: near-duplicate of 0; 2: chosen; 3: same nearest object as 2
    assert select_diverse(sims, nns, fgs, fts, 10) == [0, 2]
    assert select_diverse(sims, nns, fgs, fts, 1) == [0]


def test_strip_layout():
    im = strip([torch.zeros(3, 3, 4, 5), torch.ones(3, 3, 4, 5)])
    assert im.size == (15, 8)
    a = np.asarray(im)
    assert a[0, 0, 0] == 0 and a[-1, -1, 0] == 255
