"""
Unit tests for se3d/routes/r2_move_net.py: NDC projection, Plucker patches, 2D RoPE, PRoPE
attention invariance, and the identity start of LatentMoveNet / LatentMoveMLP (tiny sizes, CPU).

Run: python -m pytest se3d/tests/test_r2_move_net.py -q
"""
import numpy as np
import torch

from se3d.geometry.cameras import orbit_w2c, syncdreamer_K
from se3d.routes import r2_move_net as MN


def cams(B, n, size=16):
    K = torch.tensor(syncdreamer_K(size), dtype=torch.float32).expand(B, n, 3, 3).clone()
    W = torch.tensor(np.stack([orbit_w2c(30.0 * i, 20.0, 1.5) for i in range(n)]), dtype=torch.float32)
    return K, W.expand(B, n, 4, 4).clone()


def test_ndc_projection_maps_principal_point_to_zero():
    K = torch.tensor([[50.0, 0, 32], [0, 50.0, 32], [0, 0, 1]])
    P = MN.ndc_projection(K, torch.eye(4), 64, 64)
    x = P @ torch.tensor([0.0, 0.0, 2.0, 1.0])
    assert torch.allclose(x[:2] / x[2], torch.zeros(2)) and P[3, 3] == 1


def test_plucker_patches_shape_unit_dirs_and_moment():
    K, W = cams(1, 2)
    r = MN.plucker_patches(K[0], W[0], 16, 16, 4)
    assert r.shape == (2, 16, 6 * 16)
    ray = r.view(2, 4, 4, 6, 4, 4).permute(0, 1, 4, 2, 5, 3).reshape(2, -1, 6)
    d, m = ray[..., :3], ray[..., 3:]
    assert torch.allclose(d.norm(dim=-1), torch.ones(2, 256), atol=1e-5)
    assert (d * m).sum(-1).abs().max() < 1e-5  # moment is orthogonal to the direction


def test_rope_keeps_the_norm():
    cos, sin = MN.rope_2d(8, 4, "cpu")
    assert cos.shape == (16, 8)
    x = torch.randn(2, 16, 8)
    assert torch.allclose(MN.apply_rope(x, cos, sin).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_prope_attention_ignores_a_shared_change_of_world_frame():
    att = MN.PRoPEAttention(32, 2).eval()
    x = torch.randn(1, 6, 32)
    P = torch.linalg.matrix_exp(0.3 * torch.randn(1, 6, 4, 4))
    X = torch.linalg.matrix_exp(0.3 * torch.randn(4, 4))
    cos, sin = MN.rope_2d(8, 1, "cpu")
    cos, sin = cos.repeat(6, 1), sin.repeat(6, 1)
    a = att(x, P, torch.linalg.inv(P), cos, sin)
    PX = P @ X
    b = att(x, PX, torch.linalg.inv(PX), cos, sin)
    assert torch.allclose(a, b, atol=1e-4)


def test_latent_move_net_starts_as_copy_of_first_source():
    net = MN.LatentMoveNet(token_dim=8, width=32, depth=1, heads=2, grid=4, image_size=16)
    K, W = cams(2, 3)
    src = torch.randn(2, 1, 16, 8)
    out = net(src, K[:, :1], W[:, :1], K[:, 1:], W[:, 1:])
    assert out.shape == (2, 2, 16, 8) and torch.equal(out, src[:, :1].expand(2, 2, 16, 8))


def test_latent_move_mlp_starts_as_copy_and_build_move_net_picks_the_arch():
    net = MN.LatentMoveMLP(token_dim=8, width=16, depth=1, grid=4, image_size=16, kind="mixer")
    K, W = cams(1, 3)
    src = torch.randn(1, 1, 16, 8)
    assert torch.equal(net(src, K[:, :1], W[:, :1], K[:, 1:], W[:, 1:]), src.expand(1, 2, 16, 8))
    assert isinstance(MN.build_move_net({}), MN.LatentMoveNet)
    tok = MN.build_move_net({"arch": "token", "width": 32, "depth": 1})
    assert isinstance(tok, MN.LatentMoveMLP) and not tok.blocks[0].token_mixing
    assert not MN.build_move_net({"no_prope": True, "width": 64, "depth": 1}).use_prope
