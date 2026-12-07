"""
Unit tests for se3d/routes/r3_adapter/model.py (camera adapter networks).

Run:  python -m pytest se3d/tests/test_r3_model.py -q
All tests run on CPU with tiny synthetic inputs; the checkpoint test is skipped when the
best checkpoint is not on disk.
"""
import json
import os

import pytest
import torch

from se3d.routes.r3_adapter.model import (
    Block, LatentAdapter, LatentMLP, MixerBlock, PRoPEAttention, apply_rope, build_adapter,
    load_train_args, ndc_projection, plucker_patches, rope_2d,
)
from se3d.tests.r3_fakes import orbit_cams, tiny_adapter, tiny_K

BEST = "/fs/nexus-scratch/vinayakg/se3d/ckpt/BEST_adapter60M_s2/adapter_best.pt"


def _random_rigid(n, gen=None):
    """[n,4,4] random rotations + translations."""
    q, _ = torch.linalg.qr(torch.randn(n, 3, 3, generator=gen))
    q = q * torch.sign(torch.linalg.det(q))[:, None, None]  # proper rotations
    M = torch.eye(4).repeat(n, 1, 1)
    M[:, :3, :3] = q
    M[:, :3, 3] = torch.randn(n, 3, generator=gen)
    return M


# ---------------------------------------------------------------- ndc_projection
def test_ndc_projection_principal_point_maps_to_centre():
    P = ndc_projection(tiny_K(8, 8.0), torch.eye(4), 8, 8)
    p = P @ torch.tensor([0.0, 0.0, 1.0, 1.0])
    assert torch.allclose(p[:2] / p[2], torch.zeros(2))


def test_ndc_projection_hand_value():
    # x = 1, z = 1 with f = 8 on an 8-px image: u = 8 + 4 = 12 px -> u_ndc = 2 * 12 / 8 - 1 = 2
    P = ndc_projection(tiny_K(8, 8.0), torch.eye(4), 8, 8)
    p = P @ torch.tensor([1.0, 0.0, 1.0, 1.0])
    assert p[0] / p[2] == pytest.approx(2.0)
    assert p[1] / p[2] == pytest.approx(0.0)


def test_ndc_projection_last_row_and_batch_shape():
    P = ndc_projection(tiny_K()[None].repeat(3, 1, 1), orbit_cams([0, 90, 180]), 8, 8)
    assert P.shape == (3, 4, 4)
    assert torch.equal(P[:, 3], torch.tensor([0.0, 0, 0, 1]).expand(3, 4))


def test_ndc_projection_does_not_modify_K():
    K = tiny_K()
    K0 = K.clone()
    ndc_projection(K, torch.eye(4), 8, 8)
    assert torch.equal(K, K0)


# ---------------------------------------------------------------- plucker_patches
def test_plucker_patches_shape():
    r = plucker_patches(tiny_K()[None].repeat(2, 1, 1), orbit_cams([0, 45]), 8, 8, 4)
    assert r.shape == (2, 4, 6 * 4 * 4)


def _rays(K, w2c, H, p):
    """[B, n_patches, 6, p, p] view of plucker_patches (channel-major inside a patch)."""
    return plucker_patches(K, w2c, H, H, p).view(K.shape[0], -1, 6, p, p)


def test_plucker_directions_are_unit():
    r = _rays(tiny_K()[None], orbit_cams([30]), 8, 4)
    assert torch.allclose(r[:, :, :3].norm(dim=2), torch.ones(1, 4, 4, 4), atol=1e-5)


def test_plucker_moment_orthogonal_to_direction():
    r = _rays(tiny_K()[None], orbit_cams([30]), 8, 4)
    dot = (r[:, :, :3] * r[:, :, 3:]).sum(2)
    assert dot.abs().max() < 1e-5


def test_plucker_identity_camera_has_zero_moment():
    r = _rays(tiny_K()[None], torch.eye(4)[None], 8, 4)
    assert r[:, :, 3:].abs().max() == 0


def test_plucker_centre_pixel_looks_along_optical_axis():
    # 3x3 image, principal point at the centre pixel: its ray is the camera's +z axis in world space
    K = torch.tensor([[3.0, 0, 1.5], [0, 3.0, 1.5], [0, 0, 1]])[None]
    w2c = orbit_cams([60])
    r = _rays(K, w2c, 3, 3)
    assert torch.allclose(r[0, 0, :3, 1, 1], w2c[0, 2, :3], atol=1e-6)  # third row of R = optical axis


# ---------------------------------------------------------------- rope
def test_rope_2d_shapes_and_unit_circle():
    cos, sin = rope_2d(8, 4, "cpu")
    assert cos.shape == sin.shape == (16, 8)
    assert torch.allclose(cos ** 2 + sin ** 2, torch.ones(16, 8))


def test_rope_2d_origin_is_identity():
    cos, sin = rope_2d(8, 4, "cpu")
    assert torch.equal(cos[0], torch.ones(8)) and torch.equal(sin[0], torch.zeros(8))


def test_apply_rope_preserves_norm():
    cos, sin = rope_2d(8, 4, "cpu")
    x = torch.randn(16, 8)
    assert torch.allclose(apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_apply_rope_scores_depend_on_offset_only():
    cos, sin = rope_2d(8, 4, "cpu")
    q, k = torch.randn(8), torch.randn(8)
    rq = lambda i: apply_rope(q, cos[i], sin[i])
    rk = lambda i: apply_rope(k, cos[i], sin[i])
    # same row, column offset 1: grid cells (0,0)-(0,1) and (2,1)-(2,2) (row-major index = 4 row + col)
    assert torch.dot(rq(0), rk(1)) == pytest.approx(torch.dot(rq(9), rk(10)).item(), abs=1e-5)


# ---------------------------------------------------------------- PRoPEAttention / Block
def _per_token(P, n):
    """[V,4,4] per-view matrices -> [1, V*n, 4, 4] per-token matrices."""
    return P[:, None].expand(-1, n, 4, 4).reshape(1, -1, 4, 4)


def test_prope_attention_output_shape():
    attn = PRoPEAttention(16, 2)
    P = torch.eye(4).expand(1, 6, 4, 4)
    cos, sin = rope_2d(4, 1, "cpu")
    out = attn(torch.randn(1, 6, 16), P, P, cos.repeat(6, 1), sin.repeat(6, 1))
    assert out.shape == (1, 6, 16)


def test_prope_attention_rejects_bad_head_dim():
    with pytest.raises(AssertionError):
        PRoPEAttention(12, 2)  # head dim 6 is not a multiple of 8


def test_prope_attention_invariant_to_world_frame():
    """Scores and outputs depend on P_i P_j^-1 only, so moving the world (w2c -> w2c G) changes nothing."""
    g = torch.Generator().manual_seed(0)
    attn = PRoPEAttention(16, 2).double()
    V, n = 3, 4
    K, w2c = tiny_K()[None].repeat(V, 1, 1), _random_rigid(V, g)
    G = _random_rigid(1, g)[0]
    cos, sin = rope_2d(4, 2, "cpu")
    cos, sin = cos.repeat(V, 1).double(), sin.repeat(V, 1).double()
    x = torch.randn(1, V * n, 16, generator=g).double()
    outs = []
    for W in (w2c, w2c @ G):
        P = ndc_projection(K.double(), W.double(), 8, 8)
        outs.append(attn(x, _per_token(P, n), _per_token(torch.linalg.inv(P), n), cos, sin))
    assert torch.allclose(outs[0], outs[1], atol=1e-8)


def test_block_is_identity_when_residual_branches_are_zero():
    blk = Block(16, 2)
    for lin in (blk.attn.proj, blk.mlp[2]):
        torch.nn.init.zeros_(lin.weight)
        torch.nn.init.zeros_(lin.bias)
    x = torch.randn(1, 4, 16)
    P = torch.eye(4).expand(1, 4, 4, 4)
    cos, sin = rope_2d(4, 2, "cpu")
    assert torch.equal(blk(x, P, P, cos, sin), x)


# ---------------------------------------------------------------- LatentAdapter
def _cams(B, V):
    K = tiny_K()[None, None].expand(B, V, 3, 3)
    w2c = orbit_cams([30 * v for v in range(V)])[None].expand(B, V, 4, 4)
    return K, w2c


def test_latent_adapter_identity_at_init():
    net = tiny_adapter()
    src = torch.randn(2, 1, 4, 8)
    K, w2c = _cams(2, 4)
    out = net(src, K[:, :1], w2c[:, :1], K[:, 1:], w2c[:, 1:])
    assert torch.equal(out, src[:, :1].expand(2, 3, 4, 8))


def test_latent_adapter_output_shape_with_two_sources():
    net = tiny_adapter()
    torch.nn.init.normal_(net.head.weight)
    K, w2c = _cams(1, 5)
    out = net(torch.randn(1, 2, 4, 8), K[:, :2], w2c[:, :2], K[:, 2:], w2c[:, 2:])
    assert out.shape == (1, 3, 4, 8)


def test_latent_adapter_without_prope_runs():
    net = tiny_adapter(use_prope=False)
    torch.nn.init.normal_(net.head.weight)
    K, w2c = _cams(1, 2)
    out = net(torch.randn(1, 1, 4, 8), K[:, :1], w2c[:, :1], K[:, 1:], w2c[:, 1:])
    assert torch.isfinite(out).all()


def test_latent_adapter_depends_on_target_camera():
    net = tiny_adapter()
    torch.nn.init.normal_(net.head.weight)
    src = torch.randn(1, 1, 4, 8)
    K, w2c = _cams(1, 3)
    a = net(src, K[:, :1], w2c[:, :1], K[:, 1:2], w2c[:, 1:2])
    b = net(src, K[:, :1], w2c[:, :1], K[:, 2:3], w2c[:, 2:3])
    assert not torch.allclose(a, b)


def test_latent_adapter_gradient_reaches_head():
    net = tiny_adapter()
    K, w2c = _cams(1, 2)
    net(torch.randn(1, 1, 4, 8), K[:, :1], w2c[:, :1], K[:, 1:], w2c[:, 1:]).square().sum().backward()
    assert net.head.weight.grad.abs().sum() > 0


# ---------------------------------------------------------------- MLP alternatives
def test_mixer_block_shape():
    assert MixerBlock(16, 4)(torch.randn(2, 4, 16)).shape == (2, 4, 16)


def test_mixer_block_token_only_has_no_token_mlp():
    assert not hasattr(MixerBlock(16, 4, token_mixing=False), "tok")


@pytest.mark.parametrize("kind", ["mixer", "token"])
def test_latent_mlp_identity_at_init(kind):
    net = LatentMLP(token_dim=8, width=16, depth=1, grid=2, image_size=8, kind=kind)
    src = torch.randn(1, 1, 4, 8)
    K, w2c = _cams(1, 3)
    out = net(src, K[:, :1], w2c[:, :1], K[:, 1:], w2c[:, 1:])
    assert torch.equal(out, src.expand(1, 2, 4, 8))


# ---------------------------------------------------------------- build / config
def test_build_adapter_defaults_to_transformer():
    with torch.device("meta"):
        net = build_adapter({})
    assert isinstance(net, LatentAdapter) and net.width == 512 and len(net.blocks) == 8 and net.use_prope


def test_build_adapter_no_prope_flag():
    with torch.device("meta"):
        assert not build_adapter({"no_prope": True}).use_prope


@pytest.mark.parametrize("arch", ["mixer", "token"])
def test_build_adapter_mlp_arch(arch):
    with torch.device("meta"):
        net = build_adapter({"arch": arch, "width": 32, "depth": 2})
    assert isinstance(net, LatentMLP) and len(net.blocks) == 2


def test_best_architecture_has_60_6M_parameters():
    with torch.device("meta"):
        net = build_adapter({"width": 640, "depth": 12, "heads": 10})
    n = sum(p.numel() for p in net.parameters())
    assert n == 60_564_736 and round(n / 1e6, 1) == 60.6


def test_load_train_args_reads_config(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"args": {"width": 640, "cam_norm": "src_dist"}}))
    assert load_train_args(str(tmp_path / "adapter_best.pt")) == {"width": 640, "cam_norm": "src_dist"}


def test_load_train_args_default_when_missing(tmp_path):
    assert load_train_args(str(tmp_path / "a.pt")) == {}
    assert load_train_args(str(tmp_path / "a.pt"), {"width": 8}) == {"width": 8}


@pytest.mark.skipif(not os.path.exists(BEST), reason="best checkpoint not on disk")
def test_best_checkpoint_loads_with_unchanged_keys():
    with torch.device("meta"):
        net = build_adapter(load_train_args(BEST))
    sd = torch.load(BEST, map_location="cpu", weights_only=True)
    res = net.load_state_dict(sd, assign=True)
    assert not res.missing_keys and not res.unexpected_keys
