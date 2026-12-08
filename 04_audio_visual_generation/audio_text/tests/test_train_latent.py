"""Unit tests for train_latent.py: command-line parsing (get_args) and the Frozen SE2 wrapper (y / encode / decode).

main() is a multi-GPU DDP loop (NCCL, CUDA, the dataset and a trained SE2 checkpoint) and its helpers
batch() / evaluate() are closures inside it, so they are not unit-testable in isolation and are not tested here.
Frozen is tested with textse2.load_run monkeypatched to return a tiny fake SE2 (no checkpoint is loaded);
torch.autocast("cuda") inside encode/decode is a no-op on this CPU-only machine.
Usage: python -m pytest tests/test_train_latent.py -q   (run from audio_text/)
"""
import sys
import warnings

import pytest
import torch
import torch.nn as nn

import train_latent
from textse2 import ROOT

NCLS, TOK, CH, D = 5, 4, 3, 6


class FakeG1(nn.Module):
    """Tiny SE2 stand-in: encoder = mean over image -> latent, f = L2 normalise, decoder records its inputs."""
    def __init__(self):
        super().__init__()
        self.num_classes = NCLS
        self.calls = []

    def encoder(self, x, y):
        self.calls.append(("enc", x.detach().clone(), y))
        return x.mean((1, 2, 3))[:, None, None].expand(-1, TOK, CH) + torch.arange(TOK * CH).view(TOK, CH)

    def f(self, z):
        return z / z.flatten(1).norm(dim=1).view(-1, 1, 1)

    def _dec_angle(self, n, deg, device):
        return torch.full((n,), float(deg))

    def decoder(self, z, y, alpha=None, cond_embed=None):
        self.calls.append(("dec", z.detach().clone(), y, alpha, cond_embed))
        return torch.linspace(-2, 2, 2 * 3 * 4 * 4).view(2, 3, 4, 4)[: z.shape[0]]


class FakeTextSE2(nn.Module):
    def __init__(self):
        super().__init__()
        self.g1 = FakeG1()
        self.tc = nn.Module()
        self.tc.null = nn.Parameter(torch.arange(D, dtype=torch.float32))
        self.lin = nn.Linear(2, 2)


@pytest.fixture
def frozen(monkeypatch):
    """Frozen built on a fake model; records the arguments given to load_run."""
    seen = {}

    def fake_load_run(path, use_ema=True, device="cuda"):
        seen.update(path=path, use_ema=use_ema, device=device)
        return FakeTextSE2(), {}

    monkeypatch.setattr(train_latent, "load_run", fake_load_run)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fr = train_latent.Frozen("some/ckpt.pt", torch.device("cpu"))
    fr.seen = seen
    return fr


def test_get_args_defaults(monkeypatch):
    """get_args: --out is the only required flag; defaults point into ROOT and match the documented values."""
    monkeypatch.setattr(sys, "argv", ["train_latent.py", "--out", "/tmp/x"])
    a = train_latent.get_args()
    assert a.out == "/tmp/x" and a.data == f"{ROOT}/data1k"
    assert (a.bs, a.lr, a.warmup, a.ema, a.drop_text, a.shift) == (64, 1e-4, 2000, 0.9999, 0.1, 3.0)
    assert (a.hidden, a.depth, a.heads) == (768, 16, 12)
    assert a.epochs == 0 and a.max_hours == 20.0


def test_get_args_overrides_and_types(monkeypatch):
    """get_args parses overrides with the right types."""
    monkeypatch.setattr(sys, "argv", ["x", "--out", "o", "--bs", "8", "--epochs", "1.5", "--hidden", "32"])
    a = train_latent.get_args()
    assert a.bs == 8 and isinstance(a.bs, int) and a.epochs == 1.5 and a.hidden == 32


def test_get_args_requires_out(monkeypatch, capsys):
    """get_args exits with status 2 when --out is missing."""
    monkeypatch.setattr(sys, "argv", ["x"])
    with pytest.raises(SystemExit) as e:
        train_latent.get_args()
    assert e.value.code == 2


def test_frozen_loads_ema_and_freezes(frozen):
    """Frozen calls load_run with use_ema=True and leaves the model frozen and in eval mode."""
    assert frozen.seen == {"path": "some/ckpt.pt", "use_ema": True, "device": torch.device("cpu")}
    assert not frozen.m.training
    assert all(not p.requires_grad for p in frozen.m.parameters())
    assert frozen.g1 is frozen.m.g1


def test_frozen_y_is_null_class(frozen):
    """Frozen.y(B) gives B long labels equal to num_classes."""
    y = frozen.y(3)
    assert y.dtype == torch.long and y.tolist() == [NCLS] * 3


def test_frozen_encode_maps_01_to_pm1_and_spherifies(frozen):
    """encode feeds the encoder 2x - 1 and returns a float32 latent projected by f (unit norm per sample)."""
    img = torch.full((2, 3, 4, 4), 0.75)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        z = frozen.encode(img)
    kind, x_in, y = frozen.g1.calls[-1]
    assert kind == "enc" and torch.allclose(x_in, torch.full_like(img, 0.5)) and y.tolist() == [NCLS, NCLS]
    assert z.dtype == torch.float32 and z.shape == (2, TOK, CH)
    assert torch.allclose(z.flatten(1).norm(dim=1), torch.ones(2))


def test_frozen_decode_null_cond_angle0_and_range(frozen):
    """decode projects z with f, uses tc.null at angle 0 and maps the output to [0, 1] with clamping."""
    z = torch.randn(2, TOK, CH, generator=torch.Generator().manual_seed(0)) * 5
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = frozen.decode(z)
    kind, z_in, y, alpha, c = frozen.g1.calls[-1]
    assert kind == "dec"
    assert torch.allclose(z_in.flatten(1).norm(dim=1), torch.ones(2))
    assert alpha.tolist() == [0.0, 0.0]
    assert c.shape == (2, 1, D) and c.dtype == torch.bfloat16
    assert torch.allclose(c.float()[0, 0], torch.arange(D, dtype=torch.float32))
    assert out.shape == (2, 3, 4, 4) and out.min() == 0 and out.max() == 1
    raw = torch.linspace(-2, 2, 96).view(2, 3, 4, 4)
    assert torch.allclose(out, (raw * 0.5 + 0.5).clamp(0, 1))
