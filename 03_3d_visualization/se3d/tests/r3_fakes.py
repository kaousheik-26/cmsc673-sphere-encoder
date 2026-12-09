"""
Small CPU stand-ins shared by the camera-adapter tests (se3d/tests/test_r3_*.py).

- FakeSE2: same methods as se3d.se2.wrapper.SE2 that the adapter code calls, on 8x8 images
  and a 2x2 grid of 8-d tokens, with no weights to load. Encoding and decoding are fixed,
  differentiable maps, so gradients flow like in the real model.
- tiny_adapter(): a LatentAdapter sized for FakeSE2 (token_dim 8, grid 2, image 8x8).
- tiny_K(), orbit_cams(): intrinsics and cameras for 8x8 images.

Usage:  from se3d.tests.r3_fakes import FakeSE2, tiny_adapter, tiny_K, orbit_cams
"""
import numpy as np
import torch
import torch.nn.functional as F

from se3d.geometry.cameras import orbit_w2c
from se3d.routes.r3_adapter.model import LatentAdapter

IMG, GRID, DIM = 8, 2, 8


class FakeSE2:
    """Weight-free SE2 substitute: 8x8 image <-> [4, 8] tokens."""

    latent_shape = (GRID * GRID, DIM)
    device = torch.device("cpu")

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        self.enc = torch.randn(3, DIM, generator=g)  # per-token colour -> feature
        self.dec = torch.randn(DIM, 3, generator=g)
        self.model = None

    def encode_tokens(self, x, y=None):
        """x [B,3,8,8] in [-1,1] -> tokens [B,4,8]."""
        p = F.avg_pool2d(x, IMG // GRID)  # [B,3,2,2]
        return p.flatten(2).transpose(1, 2) @ self.enc

    def spherify(self, z, mode=None):
        """Every token rescaled to norm sqrt(D)."""
        z = z.float()
        return z / z.norm(dim=-1, keepdim=True).clamp_min(1e-8) * DIM ** 0.5

    def encode(self, x, y=None):
        return self.spherify(self.encode_tokens(x, y))

    def sample_noise(self, batch_size, generator=None):
        return self.spherify(torch.randn((batch_size, *self.latent_shape), generator=generator))

    @staticmethod
    def rotate(z, e, alpha_deg):
        a = torch.as_tensor(alpha_deg, dtype=torch.float32, device=z.device)
        a = torch.deg2rad(a).reshape(-1, *([1] * (z.ndim - 1)))
        return torch.cos(a) * z + torch.sin(a) * e

    def decode(self, z, y=None, alpha_deg=0.0):
        """tokens [B,4,8] -> image [B,3,8,8] in [-1,1]."""
        c = torch.tanh(z @ self.dec)  # [B,4,3]
        c = c.transpose(1, 2).reshape(-1, 3, GRID, GRID)
        return F.interpolate(c, scale_factor=IMG // GRID, mode="nearest")

    @staticmethod
    def to01(x):
        return (x * 0.5 + 0.5).clamp(0, 1)


def tiny_adapter(**kw):
    """LatentAdapter matching FakeSE2 (head zero-initialised, i.e. the identity map)."""
    cfg = dict(token_dim=DIM, width=16, depth=1, heads=2, grid=GRID, image_size=IMG)
    cfg.update(kw)
    return LatentAdapter(**cfg)


def tiny_K(size=IMG, f=8.0):
    """Pinhole intrinsics for a size x size image (principal point at the centre)."""
    return torch.tensor([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]])


def orbit_cams(azimuths, elev=20.0, radius=1.5):
    """[N,4,4] float32 w2c for cameras on an orbit around the origin."""
    return torch.tensor(np.stack([orbit_w2c(a, elev, radius) for a in azimuths]), dtype=torch.float32)
