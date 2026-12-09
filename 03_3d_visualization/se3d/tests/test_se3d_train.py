"""Unit tests for the helpers of se3d/routes/r5_se3d/train.py (lr schedule, noise rotation, caption table, EMA,
command line). CPU. The full training loop needs GPUs + data and is not a unit test.
Run: python -m pytest se3d/tests/test_se3d_train.py -q"""
import math

import numpy as np
import torch

from se3d.routes.r5_se3d.model import sph
from se3d.routes.r5_se3d.train import build_cond_table, ema_decay, lr_at, parse_args, rotate_toward


def test_lr_warmup_then_cosine():
    kw = dict(lr=1e-4, min_lr=1e-5, warmup=10, steps=110)
    assert math.isclose(lr_at(0, **kw), 1e-5) and math.isclose(lr_at(9, **kw), 1e-4)
    assert math.isclose(lr_at(10, **kw), 1e-4)
    assert math.isclose(lr_at(60, **kw), 1e-5 + 0.5 * 9e-5)
    assert math.isclose(lr_at(110, **kw), 1e-5)
    assert all(lr_at(s, **kw) >= lr_at(s + 1, **kw) for s in range(10, 110))


def test_rotate_toward_endpoints_and_sphere():
    z, e = sph(torch.randn(3, 4, 5)), sph(torch.randn(3, 4, 5))
    e = sph(e - (e * z).sum((1, 2), keepdim=True) / 20 * z)  # orthogonal to z, on the same sphere
    a = torch.tensor([0.0, 90.0, 30.0])
    r = rotate_toward(z, e, a)
    assert torch.allclose(r[0], z[0], atol=1e-5) and torch.allclose(r[1], e[1], atol=1e-5)
    assert torch.allclose(r.flatten(1).norm(dim=1), z.flatten(1).norm(dim=1), atol=1e-4)
    cos = (r[2] * z[2]).sum() / (r[2].norm() * z[2].norm())
    assert abs(cos.item() - math.cos(math.radians(30))) < 1e-4


def test_build_cond_table_matches_basenames():
    names = np.array(["a", "b"])
    emb = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    tab, ok = build_cond_table(["/x/b/", "/x/c", "/y/a"], names, emb)
    assert ok.tolist() == [True, False, True]
    assert torch.equal(tab, torch.tensor([[3.0, 4.0], [0.0, 0.0], [1.0, 2.0]]))


def test_ema_decay_warms_up():
    assert math.isclose(ema_decay(0, 0.999), 0.1)
    assert ema_decay(10 ** 6, 0.999) == 0.999
    assert ema_decay(5, 0.0) == 0.0  # --ema 0: the EMA copy just follows the weights


def test_parse_args_best_recipe():
    a = parse_args(["--arch", "fourier", "--n_harm", "5", "--cond", "c.npz", "--inject", "--attn", "alt",
                    "--views", ",".join(map(str, range(27, 39))), "--batch", "8"])
    assert a.arch == "fourier" and a.n_harm == 5 and a.inject and a.attn == "alt" and a.batch == 8
    assert a.cond_drop == 0.1 and a.anchor_c == 70.0 and a.lat_con == 0.1 and a.gan_w == 0.0
