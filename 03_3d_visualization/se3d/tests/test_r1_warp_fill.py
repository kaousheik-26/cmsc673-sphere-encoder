"""
Unit tests for se3d/routes/r1_warp_fill.py: image helpers (non-white mask, colour match, feather
paste, hull mask), depth scale rule, target order, the HQS projector loop with a fake SE2, held-out
camera split and the command line. The full pipeline needs a GPU, SE2 and MoGe-2 and is not tested.

Run: python -m pytest se3d/tests/test_r1_warp_fill.py -q
"""
import math

import numpy as np
import pytest
import torch

from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.routes import r1_warp_fill as W


class FakeSE2:
    """Identity encoder / decoder: D(E(x)) = x, so the projector output is easy to predict."""

    def encode(self, x):
        return x

    def rotate(self, z, e, a):
        return z

    def decode(self, z, y, a):
        return z

    def to01(self, x):
        return x * 0.5 + 0.5


def make_r1(**cfg):
    r = object.__new__(W.R1)  # skip __init__: it loads SE2 and MoGe-2
    r.cfg = W.R1Config(**cfg)
    r.se2 = FakeSE2()
    return r


def test_nonwhite_finds_dark_square_and_drops_single_pixels():
    x = torch.ones(16, 16, 3)
    x[4:10, 4:10] = 0.2
    x[0, 15] = 0.0  # isolated pixel: removed by the 3x3 opening
    m = W.nonwhite(x, 0.08)
    assert m[4:10, 4:10].all() and m.sum() == 36 and not m[0, 15]


def test_color_match_recovers_affine_colour_map():
    ref = torch.rand(3, 12, 12) * 0.5 + 0.25
    gen = (ref - 0.2) / 0.8  # ref = 0.8 gen + 0.2: affine, and takes white to white
    mask = torch.ones(12, 12, dtype=torch.bool)
    out = W.color_match(gen, ref, mask)
    assert torch.allclose(out, ref.clamp(0, 1), atol=1e-4)


def test_feather_paste_hard_and_soft():
    x, xw = torch.zeros(3, 40, 40), torch.ones(3, 40, 40)
    known = torch.zeros(40, 40, dtype=torch.bool)
    known[:, :20] = True
    hard = W.feather_paste(x, xw, known, 0)
    assert torch.equal(hard[:, :, :20], xw[:, :, :20]) and torch.equal(hard[:, :, 20:], x[:, :, 20:])
    soft = W.feather_paste(x, xw, known, 1.0)  # erodes the known side by 2 px, then blurs
    assert soft.min() >= 0 and soft.max() <= 1
    assert soft[0, 20, 8] > 0.99 and soft[0, 20, 30] < 0.01 and 0.01 < soft[0, 20, 18] < 0.99


def test_hull_mask_fills_convex_hull_and_dilates():
    k = torch.zeros(20, 20, dtype=torch.bool)
    k[5, 5] = k[5, 14] = k[14, 5] = k[14, 14] = True
    h = W.hull_mask(k, 0)
    assert h[5:15, 5:15].all() and h.sum() == 100
    assert W.hull_mask(k, 2).sum() > 100
    assert not W.hull_mask(torch.zeros(8, 8, dtype=torch.bool), 3).any()


def test_orbit_unitbox_scale_is_one_for_a_correct_unit_box():
    # flat square of side 1 facing the camera at distance r: limb rule ~ r/q90 and box rule = 1
    r = 1.5
    K = torch.tensor(syncdreamer_K(64), dtype=torch.float32)
    w2c = torch.tensor(orbit_w2c(0.0, 0.0, r), dtype=torch.float32)
    d = torch.full((64, 64), r)
    m = torch.zeros(64, 64, dtype=torch.bool)
    from se3d.geometry.cameras import unproject_depth
    pts, _ = unproject_depth(d, K, w2c, torch.ones(64, 64, dtype=torch.bool))
    side_full = (pts.max(0).values - pts.min(0).values).max().item()
    m[:] = True
    s = W.orbit_unitbox_scale(d, m, K, w2c, r)
    assert s == pytest.approx(math.sqrt(1.0 * (1.0 / side_full)), rel=1e-5)


def test_target_order_alternates_or_goes_one_side_first():
    azs = [-30.0, -15.0, 15.0, 30.0]
    assert make_r1(order="alternate").target_order(azs) == [15.0, -15.0, 30.0, -30.0]
    assert make_r1(order="one_sided").target_order(azs) == [15.0, 30.0, -15.0, -30.0]


def test_project_hqs_averages_known_pixels_and_keeps_unknown():
    r = make_r1()
    x_warp, x_init = torch.ones(3, 4, 4), torch.zeros(3, 4, 4)
    m = torch.zeros(4, 4)
    m[:2] = 1.0
    out = r.project(x_warp, m, x_init, None, None, [30], lam=1.0)
    assert torch.allclose(out[:, :2], torch.full((3, 2, 4), 0.5)) and torch.equal(out[:, 2:], x_init[:, 2:])


def test_project_hard_paste_copies_known_pixels():
    r = make_r1(hard_paste=True)
    x_warp, x_init = torch.ones(3, 4, 4), torch.zeros(3, 4, 4)
    m = torch.zeros(4, 4)
    m[:, :1] = 1.0
    out = r.project(x_warp, m, x_init, None, None, [75, 45], lam=1.0)
    assert torch.equal(out[:, :, :1], x_warp[:, :, :1]) and torch.equal(out[:, :, 1:], x_init[:, :, 1:])


def test_fit_needs_a_point_cloud():
    views = [{"rgb": torch.zeros(4, 4, 3), "w2c": torch.eye(4), "K": torch.eye(3)}]
    with pytest.raises(ValueError):
        make_r1().fit(views, torch.eye(3), None)


def test_target_azimuths_skip_the_source():
    t = W.target_azimuths(45.0, 15.0)
    assert [float(a) for a in t] == [-45.0, -30.0, -15.0, 15.0, 30.0, 45.0]


def test_split_ring_inside_and_outside_the_arc():
    r_az = [-120.0, -60.0, -15.0, 0.0, 7.0, 60.0, 90.0, 150.0]
    inside, outside = W.split_ring(r_az, 90.0, [-15.0, 15.0, 60.0])
    assert inside == [1, 4] and outside == [0, 7]


def test_parser_defaults_and_config_flags():
    p = W.build_parser()
    a = p.parse_args(["--out", "o"])
    assert a.max_az == 90.0 and not a.video and a.objects[0] == "bell"
    assert W.config_from_args(a) == W.R1Config()
    a = p.parse_args(["--out", "o", "--schedule", "75", "25", "--hard_paste", "true", "--lam", "2", "--prefill", "white"])
    cfg = W.config_from_args(a)
    assert cfg.schedule == [75.0, 25.0] and cfg.hard_paste is True and cfg.lam == 2.0 and cfg.prefill == "white"
    assert cfg.step_deg == 15.0  # untouched fields keep the defaults
