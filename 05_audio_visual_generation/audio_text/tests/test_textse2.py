"""Unit tests for textse2.py: released_args, TextCond, _patch_decoder, the TextSE2 wrapper (forward / null_y /
reconstruct / generate) and build / load_run.

The real 458M SE2 is never built: a tiny FakeG1 with the same interface (num_classes, decoder.y_embedder,
encoder, f, spherify, _dec_angle, max_angle_deg, latent_shape) stands in for it, sphere.builder.build_model is
monkeypatched to return it, and RELEASED points at a temporary dir with a stub cfg.json. No checkpoint is read
except tiny ones written to tmp_path.
Usage: python -m pytest tests/test_textse2.py -q   (run from audio_text/)
"""
import json

import pytest
import torch
import torch.nn as nn

import textse2
from textse2 import TextCond, TextSE2, _patch_decoder

D, TD, NCLS, TOK = 6, 10, 3, 4  # cond width, text dim, number of real classes, latent tokens


class FakeDecoder(nn.Module):
    """Records the cond_embed it receives; output = x + mean(cond) (so the conditioning is visible)."""
    def __init__(self):
        super().__init__()
        self.y_embedder = nn.Module()
        self.y_embedder.embedding_table = nn.Embedding(NCLS + 1, D)
        self.lin = nn.Linear(1, 1)
        self.seen = []

    def forward(self, x, y=None, alpha=None, cond_embed=None):
        self.seen.append(None if cond_embed is None else cond_embed.detach().clone())
        add = 0.0 if cond_embed is None else cond_embed.float().mean((1, 2)).view(-1, *[1] * (x.dim() - 1))
        return x + add


class FakeG1(nn.Module):
    """Minimal stand-in for sphere.model.G1 with the attributes TextSE2 uses."""
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.num_classes = NCLS
        self.decoder = FakeDecoder()
        self.latent_shape = [1, TOK, 2]
        self.max_angle_deg = 80.0
        self.enc_calls = 0

    def encoder(self, x, y):
        self.enc_calls += 1
        return x

    def f(self, z):
        return z

    def spherify(self, z, deg):
        return z, torch.full((z.shape[0],), float(deg))

    def _dec_angle(self, n, deg, device):
        return torch.full((n,), float(deg))

    def forward(self, x, y, ema_model=None):
        self.last_y = y
        return self.decoder(x, y)


@pytest.fixture
def model():
    return TextSE2(FakeG1(), text_dim=TD)


def test_textcond_init_equals_null_embedding():
    """At init TextCond outputs base (= null-class embedding) for every caption, shape [B, 1, D]."""
    torch.manual_seed(0)
    null = torch.randn(D)
    tc = TextCond(null, TD)
    c = tc(torch.randn(5, TD))
    assert c.shape == (5, 1, D)
    assert torch.allclose(c, null.expand(5, 1, D))
    assert torch.equal(tc.base.data, null) and torch.equal(tc.null.data, null)
    assert tc.base.data_ptr() != null.data_ptr()  # cloned, not aliased


def test_textcond_drop_rows_use_null():
    """Rows with drop=True get the null vector; others get base + MLP(temb)."""
    torch.manual_seed(0)
    tc = TextCond(torch.zeros(D), TD)
    with torch.no_grad():
        tc.mlp[2].weight.normal_(); tc.null.fill_(7.0)
    temb = torch.randn(3, TD)
    c = tc(temb, torch.tensor([False, True, False]))[:, 0]
    assert torch.allclose(c[1], torch.full((D,), 7.0))
    assert torch.allclose(c[[0, 2]], tc.base + tc.mlp(temb[[0, 2]]))


def test_released_args_overrides(tmp_path, monkeypatch):
    """released_args reads cfg.json from RELEASED and applies keyword overrides."""
    (tmp_path / "cfg.json").write_text(json.dumps({"a": 1, "freeze_encoder": True}))
    monkeypatch.setattr(textse2, "RELEASED", str(tmp_path))
    ns = textse2.released_args(freeze_encoder=False, b=2)
    assert vars(ns) == {"a": 1, "freeze_encoder": False, "b": 2}


def test_patch_decoder_injects_cond_and_casts_dtype():
    """The patched decoder uses dec._cond when cond_embed is None, cast to the input dtype; explicit cond wins."""
    dec = FakeDecoder()
    _patch_decoder(dec)
    x = torch.zeros(2, TOK, 2, dtype=torch.float64)
    dec(x)
    assert dec.seen[-1] is None  # nothing set -> unchanged behaviour
    dec._cond = torch.ones(2, 1, D)
    dec(x)
    assert dec.seen[-1].dtype == torch.float64 and torch.equal(dec.seen[-1], torch.ones(2, 1, D, dtype=torch.float64))
    explicit = torch.full((2, 1, D), 3.0)
    dec(x, cond_embed=explicit)
    assert torch.equal(dec.seen[-1], explicit)


def test_wrapper_init_freezes_class_table_and_uses_null_row(model):
    """TextSE2 takes the null-class row (index num_classes) as TextCond init and freezes the class table."""
    row = model.g1.decoder.y_embedder.embedding_table.weight[NCLS]
    assert torch.allclose(model.tc.base, row) and torch.allclose(model.tc.null, row)
    assert not model.g1.decoder.y_embedder.embedding_table.weight.requires_grad


def test_null_y(model):
    """null_y returns a long tensor [B] filled with num_classes."""
    y = model.null_y(4, torch.device("cpu"))
    assert y.dtype == torch.long and y.tolist() == [NCLS] * 4


def test_forward_passes_text_cond_and_clears(model):
    """forward routes the text conditioning into the decoder with null labels and clears _cond afterwards."""
    x = torch.zeros(2, TOK, 2)
    with torch.no_grad():
        model.tc.null.fill_(5.0)
    model(x, torch.randn(2, TD), torch.tensor([True, False]))
    seen = model.g1.decoder.seen[-1]
    assert torch.allclose(seen[0, 0], torch.full((D,), 5.0))
    assert model.g1.last_y.tolist() == [NCLS, NCLS]
    assert model.g1.decoder._cond is None


def test_forward_clears_cond_on_exception(model, monkeypatch):
    """_cond is reset even when the inner G1 forward raises."""
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(model.g1, "forward", boom)
    with pytest.raises(RuntimeError):
        model(torch.zeros(1, TOK, 2), torch.randn(1, TD), torch.tensor([False]))
    assert model.g1.decoder._cond is None


def test_reconstruct_uses_null_caption_and_maps_to_01(model):
    """reconstruct without temb conditions on tc.null and maps [-1, 1] output to [0, 1] (clamped)."""
    with torch.no_grad():
        model.tc.null.zero_()
    x = torch.tensor([-1.0, 0.0, 1.0, 3.0]).view(1, TOK, 1).expand(1, TOK, 2).contiguous()
    out = model.reconstruct(x)
    assert torch.allclose(model.g1.decoder.seen[-1], torch.zeros(1, 1, D))
    assert torch.allclose(out[0, :, 0], torch.tensor([0.0, 0.5, 1.0, 1.0]))


@pytest.mark.parametrize("steps,cfg_deg,expect_dec,expect_enc", [(1, 0.0, 1, 0), (3, 0.0, 3, 2)])
def test_generate_call_counts_and_range(model, steps, cfg_deg, expect_dec, expect_enc):
    """generate decodes once per step, encodes steps-1 times, returns [B, ...] in [0, 1]."""
    n0 = len(model.g1.decoder.seen)
    noise = torch.randn(2, TOK, 2, generator=torch.Generator().manual_seed(0))
    out = model.generate(torch.randn(2, TD), steps=steps, cfg_deg=cfg_deg, noise=noise)
    assert out.shape == (2, TOK, 2) and out.min() >= 0 and out.max() <= 1
    assert len(model.g1.decoder.seen) - n0 == expect_dec
    assert model.g1.enc_calls == expect_enc


def test_build_without_released_weights(tmp_path, monkeypatch):
    """build(load_released=False) wraps build_model's G1 and forces freeze_encoder=False."""
    (tmp_path / "cfg.json").write_text(json.dumps({"freeze_encoder": True}))
    monkeypatch.setattr(textse2, "RELEASED", str(tmp_path))
    got = {}
    monkeypatch.setattr(textse2, "build_model", lambda args, for_train: got.update(args=args, ft=for_train) or FakeG1())
    m, args = textse2.build(for_train=False, load_released=False, extra=1)
    assert isinstance(m, TextSE2) and args.freeze_encoder is False and args.extra == 1 and got["ft"] is False


@pytest.mark.parametrize("use_ema,key", [(True, "ema"), (False, "model")])
def test_load_run_picks_ema_or_model(tmp_path, monkeypatch, use_ema, key):
    """load_run loads ck['ema'] when use_ema (else ck['model']) and returns the model in eval mode."""
    (tmp_path / "cfg.json").write_text("{}")
    monkeypatch.setattr(textse2, "RELEASED", str(tmp_path))
    monkeypatch.setattr(textse2, "build_model", lambda args, for_train: FakeG1())
    ref = TextSE2(FakeG1(), text_dim=512)
    sds = {}
    for k, v in (("ema", 1.0), ("model", 2.0)):
        sd = {n: t.clone() for n, t in ref.state_dict().items()}
        sd["tc.null"].fill_(v)
        sds[k] = sd
    path = tmp_path / "ck.pt"
    torch.save({**sds, "step": 9}, path)
    m, ck = textse2.load_run(str(path), use_ema=use_ema, device="cpu")
    assert not m.training and ck["step"] == 9
    assert torch.allclose(m.tc.null, torch.full_like(m.tc.null, 1.0 if key == "ema" else 2.0))
