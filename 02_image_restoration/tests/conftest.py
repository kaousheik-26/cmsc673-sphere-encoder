"""
shared setup for the unit tests.

every test runs on the cpu in a few seconds, with no checkpoint, dataset or
gpu: the sphere encoder is replaced by FakeModel, a stand-in whose latent is
the image itself, so encode then decode gives the input back exactly as far
as float rounding allows.

usage (from 02_image_restoration/, in the `sphere` env):
    python -m pytest            # everything
    python -m pytest tests/test_degradations.py -q
or from the repository root:
    python -m pytest 02_image_restoration
"""

import math
import os
import os.path as osp
import sys
from collections import Counter

import pytest
import torch

GROUP = osp.dirname(osp.dirname(osp.abspath(__file__)))  # 02_image_restoration
REPO = osp.dirname(GROUP)  # repository root, home of the shared sphere package
# the library and the packages (sphere_ir, baselines, splat) import from
# 02_image_restoration/, sphere from the repo root. the inverse/ scripts are plain
# files, imported by name
for path in (REPO, GROUP, osp.join(GROUP, "inverse")):
    if path not in sys.path:
        sys.path.insert(0, path)
os.environ.setdefault("MPLBACKEND", "Agg")  # no display needed for matplotlib


class FakeModel(torch.nn.Module):
    """a tiny stand-in for the sphere encoder with the same interface:

        encode(x)                 [B, 3, S, S] -> [B, S*S, 3], one token per pixel
        spherify(z, angle)        (z rotated angle degrees toward gaussian
                                  noise from torch's global generator, None)
        decoder(z, labels, alpha) the tokens back to [B, 3, S, S]
        num_classes               the "no class" label

    it counts the calls of each part in .calls"""

    num_classes = 102

    def __init__(self, size=8):
        """a model for size x size images"""
        super().__init__()
        self.size = size
        self.calls = Counter()

    def encode(self, x):
        """the image as tokens"""
        self.calls["encode"] += 1
        return x.flatten(2).transpose(1, 2)

    def spherify(self, z, angle):
        """rotate each latent toward noise of the same norm, keeping its norm"""
        self.calls["spherify"] += 1
        if angle == 0:
            return z, None
        n = torch.randn(z.shape, dtype=z.dtype)
        norm = z.flatten(1).norm(dim=1).view(-1, 1, 1)
        n = n * norm / n.flatten(1).norm(dim=1).view(-1, 1, 1)
        a = math.radians(angle)
        return math.cos(a) * z + math.sin(a) * n, None

    def decoder(self, z, labels, alpha=None):
        """the tokens back as an image"""
        self.calls["decoder"] += 1
        B, N, C = z.shape
        return z.transpose(1, 2).reshape(B, C, self.size, self.size)


@pytest.fixture
def fake_model():
    """a FakeModel for 8 x 8 images"""
    return FakeModel(size=8)


@pytest.fixture
def images():
    """four random 8 x 8 rgb images in [0, 1], the same in every test"""
    return torch.rand((4, 3, 8, 8), generator=torch.Generator().manual_seed(0))


def psnr_only_metrics(x, ref):
    """a Metrics stand-in: per-image psnr, ssim and lpips, where ssim is 0 and
    lpips is the mean absolute error (no network needed)"""
    mse = ((x - ref) ** 2).flatten(1).mean(1)
    psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-10))
    return psnr, torch.zeros(len(x)), (x - ref).abs().flatten(1).mean(1)


@pytest.fixture
def metrics():
    """the network-free metrics stand-in"""
    return psnr_only_metrics
