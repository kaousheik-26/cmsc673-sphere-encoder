"""Unit tests for se3d/routes/r5_se3d/model.py (SE3D networks). CPU, tiny models.
Run: python -m pytest se3d/tests/test_se3d_model.py -q"""
import math

import torch

from se3d.routes.r5_se3d.model import MVDisc, Sphere3DQ, angle_features, anchor_w, build_se3d, fourier_basis, init_grown, load_se3d, sph
from se3d.tests.se3d_fakes import TINY, tiny_se3d


def _views(B=2):
    return sph(torch.randn(B * TINY["K"], TINY["N"], TINY["C_in"])).view(B, TINY["K"], TINY["N"], TINY["C_in"])


def test_sph_puts_every_sample_on_the_sphere():
    z = sph(torch.randn(3, 5, 7) * 4)
    assert z.shape == (3, 5, 7)
    assert torch.allclose(z.flatten(1).norm(dim=1), torch.full((3,), math.sqrt(35.0)), atol=1e-4)


def test_anchor_w_switches_at_the_cutoff():
    w = anchor_w(torch.tensor([0.0, 70.0, 90.0]))
    assert w[0] > 0.999 and abs(w[1] - 0.5) < 1e-6 and w[2] < 1e-6
    assert abs(anchor_w(torch.tensor([50.0]), c=50.0).item() - 0.5) < 1e-6


def test_fourier_basis_is_orthonormal():
    for K, H in [(12, 5), (12, 12), (8, 3)]:
        B = fourier_basis(K, H)
        assert B.shape == (H, K)
        assert torch.allclose(B @ B.T, torch.eye(H), atol=1e-5)
    assert torch.allclose(fourier_basis(12, 1)[0], torch.full((12,), 1 / math.sqrt(12)))


def test_angle_features_shape_and_zero_angle():
    f = angle_features(torch.tensor([0.0, 45.0]))
    assert f.shape == (2, 64)
    assert torch.allclose(f[0, :32], torch.zeros(32)) and torch.allclose(f[0, 32:], torch.ones(32))


def test_encode_decode_shapes_and_spheres():
    m = tiny_se3d()
    with torch.no_grad():
        z = m.encode(_views())
        out = m.decode(z, torch.tensor([0.0, 80.0]))
    assert z.shape == (2, m.n_lat, TINY["C_lat"]) and m.n_lat == TINY["K"] * TINY["N"]
    assert torch.allclose(z.flatten(1).norm(dim=1), torch.full((2,), math.sqrt(z[0].numel())), atol=1e-3)
    assert out.shape == (2, TINY["K"], TINY["N"], TINY["C_in"])
    assert torch.allclose(out.flatten(2).norm(dim=2), torch.full((2, TINY["K"]), math.sqrt(TINY["N"] * TINY["C_in"])), atol=1e-3)


def test_fourier_latent_has_n_harm_slots():
    m = tiny_se3d(n_harm=3)
    with torch.no_grad():
        z = m.encode(_views())
        out = m.decode(z, torch.zeros(2))
    assert z.shape == (2, 3 * TINY["N"], TINY["C_lat"]) and out.shape == (2, TINY["K"], TINY["N"], TINY["C_in"])


def test_caption_conditioning_and_null():
    m = tiny_se3d(cond_dim=5)
    torch.nn.init.normal_(m.null)
    z = m.encode(_views()).detach()
    a, c = torch.zeros(2), torch.randn(2, 5)
    with torch.no_grad():
        o_null, o_null2, o_cap = m.decode(z, a), m.decode(z, a, m.null.expand(2, -1)), m.decode(z, a, c)
    assert torch.allclose(o_null, o_null2, atol=1e-6)  # None means the learned null embedding
    assert not torch.allclose(o_null, o_cap)


def test_inject_is_zero_initialised():
    torch.manual_seed(0); a = tiny_se3d(cond_dim=5)
    torch.manual_seed(0); b = tiny_se3d(cond_dim=5, inject=True)
    b.load_state_dict(a.state_dict(), strict=False)
    z, t = a.encode(_views()).detach(), torch.tensor([10.0, 70.0])
    with torch.no_grad():
        assert torch.allclose(a.decode(z, t), b.decode(z, t), atol=1e-6)


def test_grown_decoder_starts_as_the_small_one():
    small = tiny_se3d()
    big = tiny_se3d(d_depth=4)
    r = big.load_state_dict(small.state_dict(), strict=False)
    assert init_grown(big, r.missing_keys) == [2, 3]
    z, t = small.encode(_views()).detach(), torch.tensor([0.0, 85.0])
    with torch.no_grad():
        assert torch.allclose(small.decode(z, t), big.decode(z, t), atol=1e-5)


def test_build_se3d_reads_model_cfg():
    m = build_se3d({"arch": "fourier", "n_harm": 5, "d_model": 32, "depth": 2, "heads": 2, "cond_dim": 7, "inject": True}, K=12)
    assert m.n_harm == 5 and m.cond_dim == 7 and m.inject and m.alt and len(m.d_blocks) == 2
    assert build_se3d(None, K=12).alt and build_se3d(None, K=12).n_harm == 0  # first runs: grid latent, alt attention
    assert build_se3d({"arch": "grid", "n_harm": 5, "d_model": 32, "depth": 2, "heads": 2}).n_harm == 0  # n_harm only for fourier


def test_load_se3d_roundtrip(tmp_path):
    cfg = {"arch": "fourier", "n_harm": 3, "d_model": 32, "depth": 2, "heads": 2}
    m = build_se3d(cfg, K=12)
    p = tmp_path / "ck.pt"
    torch.save({"ema": m.state_dict(), "views": list(range(27, 39)), "model_cfg": cfg, "step": 7}, p)
    m2, ck = load_se3d(str(p), device="cpu")
    assert ck["step"] == 7 and not m2.training
    for k, v in m.state_dict().items():
        assert torch.equal(v, m2.state_dict()[k])


def test_ablation_networks_shapes():
    q = Sphere3DQ(K=4, N=8, C_in=16, d=32, depth=2, heads=2, C_lat=6, M=5, pool_depth=1).eval()
    with torch.no_grad():
        z = q.encode(_views())
        assert z.shape == (2, 5, 6)
        assert q.decode(z, torch.zeros(2)).shape == (2, 4, 8, 16)
        assert MVDisc(K=4, N=8, C_in=16, d=32, depth=2, heads=2)(_views()).shape == (2,)
