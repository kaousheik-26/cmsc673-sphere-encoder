"""
Unit tests for se3d/routes/r3_adapter/eval.py (pair selection, middle camera, scoring helpers,
cycle refinement).

Run:  python -m pytest se3d/tests/test_r3_eval.py -q
SE2 is replaced by the weight-free FakeSE2 (se3d/tests/r3_fakes.py); no GPU is needed.
"""
import numpy as np
import pytest
import torch

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r3_adapter.eval import (
    best_variant, build_parser, cycle_refine, middle_camera_centre, relative_w2c, source_target_pairs, summarise,
)
from se3d.tests.r3_fakes import FakeSE2, tiny_adapter, tiny_K


# ---------------------------------------------------------------- source / target pairs
def test_pairs_targets_are_held_out_views():
    pairs = source_target_pairs(20, 4)
    assert sorted({t for _, t in pairs}) == [3, 10, 17]


def test_pairs_sources_are_distinct_training_views():
    pairs = source_target_pairs(20, 4)
    for t in (3, 10, 17):
        src = [s for s, tt in pairs if tt == t]
        assert len(src) == len(set(src)) == 4
        assert all(s % 7 != 3 for s in src)


def test_pairs_count_and_types():
    pairs = source_target_pairs(32, 3)
    assert len(pairs) == 5 * 3  # held-out views 3, 10, 17, 24, 31
    assert all(isinstance(s, int) and isinstance(t, int) for s, t in pairs)


def test_pairs_are_deterministic():
    assert source_target_pairs(32, 4) == source_target_pairs(32, 4)


def test_pairs_max_view_limits_both_sides():
    pairs = source_target_pairs(32, 2, max_view=16)
    assert all(s < 16 and t < 16 for s, t in pairs)
    assert pairs == source_target_pairs(16, 2)


# ---------------------------------------------------------------- middle camera
def test_middle_camera_on_the_arc():
    cm = middle_camera_centre(np.array([2.0, 0, 0]), np.array([0, 2.0, 0]))
    assert np.allclose(cm, [np.sqrt(2), np.sqrt(2), 0])


def test_middle_camera_radius_is_the_mean_radius():
    cm = middle_camera_centre(np.array([1.0, 0, 0]), np.array([0, 3.0, 0]))
    assert np.linalg.norm(cm) == pytest.approx(2.0)


def test_middle_camera_none_for_opposite_cameras():
    assert middle_camera_centre(np.array([1.0, 0, 0]), np.array([-1.0, 0.01, 0])) is None


# ---------------------------------------------------------------- relative cameras
def test_relative_w2c_of_reference_is_identity():
    W = np.stack([orbit_w2c(a, 20, 1.5) for a in (0, 120)])
    assert np.allclose(relative_w2c(W[1], W[1], W, "all_views"), np.eye(4))


def test_relative_w2c_src_dist_scale():
    W = np.stack([orbit_w2c(a, 20, 2.0) for a in (0, 120)])
    raw = W[1] @ np.linalg.inv(W[0])
    r = relative_w2c(W[0], W[1], W, "src_dist")
    assert np.allclose(r[:3, :3], raw[:3, :3]) and np.allclose(r[:3, 3], raw[:3, 3] / 2.0)


# ---------------------------------------------------------------- scoring
def test_summarise_means_per_metric():
    res = {"a0": {"psnr": [10.0, 20.0], "lpips": [0.1, 0.3]}}
    assert summarise(res) == {"a0": {"psnr": 15.0, "lpips": pytest.approx(0.2)}}


def test_best_variant_ignores_baselines_and_chain():
    summ = {"copy_src": {"lpips": 0.01}, "ceiling": {"lpips": 0.02}, "chain_latent": {"lpips": 0.03},
            "a0": {"lpips": 0.2}, "a10_loop1@20": {"lpips": 0.15}}
    assert best_variant(summ) == "a10_loop1@20"


def test_parser_defaults_are_unchanged():
    a = build_parser().parse_args(["--root", "r", "--object", "o", "--adapter", "a.pt", "--out", "x"])
    assert (a.width, a.depth, a.heads, a.n_sources, a.cycle_steps, a.loop_alphas, a.max_view) == (512, 8, 8, 4, 0, [20, 40], 0)
    assert not a.chain and a.decoder_ckpt is None


# ---------------------------------------------------------------- cycle refinement
def _cycle_inputs():
    se2, net = FakeSE2(), tiny_adapter().requires_grad_(False)
    torch.nn.init.normal_(net.head.weight, std=0.1)
    tok_src = se2.encode_tokens(torch.rand(1, 3, 8, 8) * 2 - 1)
    z = se2.spherify(torch.randn(1, 4, 8))
    w2c = torch.tensor(orbit_w2c(40, 20, 1.5) @ np.linalg.inv(orbit_w2c(0, 20, 1.5)), dtype=torch.float32)
    return se2, net, z, tok_src, tiny_K()[None], w2c


def test_cycle_refine_zero_steps_returns_spherified_init():
    se2, net, z, tok_src, K, w2c = _cycle_inputs()
    assert torch.allclose(cycle_refine(se2, net, z, tok_src, K, K, w2c, steps=0), se2.spherify(z))


def test_cycle_refine_moves_latent_and_stays_on_sphere():
    se2, net, z, tok_src, K, w2c = _cycle_inputs()
    out = cycle_refine(se2, net, z, tok_src, K, K, w2c, steps=3, lr=0.1)
    assert out.shape == z.shape and out.device == z.device and not out.requires_grad
    assert not torch.allclose(out, z)
    assert torch.allclose(out.norm(dim=-1), torch.full((1, 4), 8 ** 0.5), atol=1e-5)
