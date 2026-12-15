"""Unit tests for spherevideo/frameflow_joint.py (tiny shapes, CPU)."""
import math

import torch

from spherevideo.frameflow_joint import FrameFlowJoint, orth, rotate, sample_angle, sph, sphere_noise

N, D, T = 8, 16, 4
torch.manual_seed(0)


def rms(z):
    return z.square().mean(dim=(-2, -1)).sqrt()


def clip(B=2):
    return sph(torch.randn(B, T, N, D))


def tiny(**kw):
    m = FrameFlowJoint(T=T, token_dim=D, n_tokens=N, width=32, depth=1, heads=4, **kw)
    for b in m.blocks:  # adaLN-zero would make every block the identity at init
        torch.nn.init.normal_(b.mod.weight, std=0.1)
    torch.nn.init.normal_(m.out_mod.weight, std=0.1)
    torch.nn.init.normal_(m.null_c, std=0.5)
    torch.nn.init.normal_(m.null_g, std=0.5)
    return m.eval()


def test_noise_is_orthogonal_on_sphere_and_correlated():
    z = clip(64)
    e = sphere_noise(z, 0.7)
    assert torch.allclose(rms(e), torch.ones_like(rms(e)), atol=1e-4)
    cos = (e * z).sum(dim=(-2, -1)) / (e.flatten(2).norm(dim=-1) * z.flatten(2).norm(dim=-1))
    assert cos.abs().max() < 1e-4
    c01 = (e[:, 0] * e[:, 1]).mean(dim=(-2, -1)).mean()
    assert abs(float(c01) - 0.49) < 0.06  # corr between frames = rho^2


def test_rotation_stays_on_sphere_and_endpoints():
    z = clip(8)
    e = sphere_noise(z, 0.7)
    for deg in (0, 17, 45, 73, 90):
        za = rotate(z, e, torch.full((8,), math.radians(deg)))
        assert torch.allclose(rms(za), torch.ones_like(rms(za)), atol=1e-4)
    assert torch.allclose(rotate(z, e, torch.zeros(8)), z, atol=1e-6)
    assert torch.allclose(rotate(z, e, torch.full((8,), math.pi / 2)), e, atol=1e-5)


def test_angle_distribution_median_and_range():
    a = sample_angle(200000, "cpu")
    assert 0 < float(a.min()) and float(a.max()) < math.pi / 2
    assert abs(math.degrees(float(a.median())) - 57.0) < 1.5


def test_forward_shape_and_batch_independence():
    m = tiny()
    z0, za, a = sph(torch.randn(3, N, D)), clip(3), torch.rand(3)
    y = m(z0, za, a)
    assert y.shape == (3, T, N, D) and y.dtype == torch.float32
    y1 = m(z0[:1], za[:1], a[:1])
    assert torch.allclose(y[:1], y1, atol=1e-5)


def test_output_depends_on_frame0_angle_and_noisy_frames():
    m = tiny()
    z0, za, a = sph(torch.randn(1, N, D)), clip(1), torch.tensor([0.7])
    y = m(z0, za, a)
    assert not torch.allclose(y, m(sph(torch.randn(1, N, D)), za, a))
    assert not torch.allclose(y, m(z0, za, torch.tensor([1.3])))
    za2 = za.clone()
    za2[:, -1] = sph(torch.randn(1, N, D))
    y2 = m(z0, za2, a)
    assert not torch.allclose(y[:, 0], y2[:, 0])  # last frame reaches frame 1 through temporal attention


def test_cfg_drop_removes_frame0_from_both_paths():
    m = tiny()
    za, a = clip(1), torch.tensor([0.7])
    d = torch.tensor([True])
    ya = m(sph(torch.randn(1, N, D)), za, a, d)
    yb = m(sph(torch.randn(1, N, D)), za, a, d)
    assert torch.allclose(ya, yb, atol=1e-6)  # with drop, frame 0 has no influence at all


class Oracle:
    """returns the true clean frames whatever the input (perfect x-prediction)."""

    def __init__(self, z):
        self.z = z

    def __call__(self, z0, za, a, drop=None):
        return self.z.repeat(za.shape[0] // self.z.shape[0], 1, 1, 1)


def test_sampler_with_oracle_returns_target_on_sphere():
    z = clip(2)
    m = tiny()
    m.forward = Oracle(z)  # type: ignore[method-assign]
    out = m.sample(sph(torch.randn(2, N, D)), steps=10, guidance=1.5)
    assert torch.allclose(out, z, atol=1e-4)
    assert torch.allclose(rms(out), torch.ones_like(rms(out)), atol=1e-4)


def test_sampler_outputs_on_sphere_and_seed_dependent():
    m = tiny()
    z0 = sph(torch.randn(2, N, D))
    o1 = m.sample(z0, steps=5, generator=torch.Generator().manual_seed(1))
    o2 = m.sample(z0, steps=5, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(rms(o1), torch.ones_like(rms(o1)), atol=1e-4)
    assert not torch.allclose(o1, o2)


def test_orth_removes_component():
    v, z = torch.randn(2, T, N, D), torch.randn(2, T, N, D)
    o = orth(v, z)
    assert ((o * z).sum(dim=(-2, -1))).abs().max() < 1e-3


def test_global_batch_sampler_is_world_size_independent_and_resumable():
    import os
    import sys
    sys.argv = ["x", "--out", "/tmp/unused"]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from train_ak_joint import GlobalBatchSampler

    def stream(world, b, steps, start=0):
        G = 16
        its = [iter(GlobalBatchSampler(50, r, world, b, G, 7, start)) for r in range(world)]
        accum = G // (world * b)
        out = []
        for _ in range(steps):
            step = []
            for _m in range(accum):
                for r in range(world):
                    step += next(its[r])
            out.append(sorted(step))
        return out

    a = stream(8, 2, 10)
    b = stream(4, 2, 10)  # accum 2
    c = stream(1, 4, 10)  # accum 4
    assert a == b == c
    assert stream(4, 2, 5, start=5 * 16) == a[5:]  # resume from samples_seen
    flat = [i for s in a[:3] for i in s]  # first epoch (48 of 50) has no repeats
    assert len(set(flat)) == len(flat)
