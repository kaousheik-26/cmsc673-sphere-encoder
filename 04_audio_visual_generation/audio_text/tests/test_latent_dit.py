"""Unit tests for latent_dit.py: sincos_2d, t_embed, shift_t, Block, LatentDiT (forward / cond / norm),
fm_loss and the Euler + CFG sampler, all on a tiny CPU model (hidden=32, depth=2, heads=2, 16 tokens x 8 chans).

Usage: python -m pytest tests/test_latent_dit.py -q   (run from audio_text/)
"""
import pytest
import torch

from latent_dit import Block, LatentDiT, fm_loss, sample, shift_t, sincos_2d, t_embed

TOK, CH, HID, TD = 16, 8, 32, 12  # tokens (4 x 4 grid), latent channels, hidden width, text-embedding dim


def tiny(seed=0, randomize_out=False):
    """Tiny LatentDiT; optionally give the zero-initialised gates/output random weights so it is not v = 0."""
    torch.manual_seed(seed)
    m = LatentDiT(tokens=TOK, chans=CH, hidden=HID, depth=2, heads=2, text_dim=TD)
    if randomize_out:
        with torch.no_grad():
            for p in list(m.ada_f.parameters()) + list(m.out.parameters()):
                p.normal_(0, 0.1)
            for b in m.blocks:
                for p in b.ada.parameters():
                    p.normal_(0, 0.1)
            m.null.normal_()
    return m.eval()


def test_sincos_2d_shape_and_values():
    """sincos_2d gives [1, n, dim], bounded by 1, token 0 = (sin 0, cos 0, sin 0, cos 0)."""
    pe = sincos_2d(16, 32)
    assert pe.shape == (1, 16, 32)
    assert pe.abs().max() <= 1.0
    q = 32 // 4
    assert torch.allclose(pe[0, 0], torch.cat([torch.zeros(q), torch.ones(q), torch.zeros(q), torch.ones(q)]))
    assert len({tuple(r.tolist()) for r in pe[0]}) == 16  # every grid position has a distinct embedding


def test_sincos_2d_requires_square_token_count():
    """A non-square token count is rejected."""
    with pytest.raises(AssertionError):
        sincos_2d(15, 32)


@pytest.mark.parametrize("dim", [8, 256])
def test_t_embed_shape_and_t0(dim):
    """t_embed gives [B, dim]; at t = 0 the cos half is 1 and the sin half is 0."""
    e = t_embed(torch.tensor([0.0, 0.3, 1.0]), dim)
    assert e.shape == (3, dim)
    assert torch.allclose(e[0, : dim // 2], torch.ones(dim // 2))
    assert torch.allclose(e[0, dim // 2:], torch.zeros(dim // 2))
    assert torch.allclose(e.pow(2)[:, :1] + e.pow(2)[:, dim // 2: dim // 2 + 1], torch.ones(3, 1))  # cos^2 + sin^2


@pytest.mark.parametrize("s", [1.0, 3.0, 0.5])
def test_shift_t_endpoints_and_monotonic(s):
    """shift_t maps 0 -> 0, 1 -> 1 and is strictly increasing on [0, 1]."""
    t = torch.linspace(0, 1, 101)
    u = shift_t(t, s)
    assert u[0] == 0 and u[-1] == pytest.approx(1.0)
    assert (u[1:] > u[:-1]).all()


def test_shift_t_identity_and_direction():
    """s = 1 is the identity; s > 1 pushes interior t towards 1 (more noise)."""
    t = torch.tensor([0.1, 0.5, 0.9])
    assert torch.allclose(shift_t(t, 1.0), t)
    assert (shift_t(t, 3.0) > t).all()
    assert shift_t(torch.tensor(0.5), 3.0).item() == pytest.approx(0.75)


def test_block_is_identity_at_init():
    """A freshly built adaLN-Zero Block returns its input unchanged."""
    torch.manual_seed(0)
    b = Block(HID, heads=2)
    x, c = torch.randn(2, TOK, HID), torch.randn(2, HID)
    assert torch.allclose(b(x, c), x)


def test_forward_shape_and_zero_velocity_at_init():
    """LatentDiT forward returns [B, tokens, chans] and is exactly 0 at init (zero-init output layer)."""
    m = tiny()
    x, t, temb = torch.randn(3, TOK, CH), torch.rand(3), torch.randn(3, TD)
    v = m(x, t, temb=temb)
    assert v.shape == (3, TOK, CH)
    assert torch.count_nonzero(v) == 0


def test_cond_drop_uses_null():
    """cond(): rows with drop=True equal the learned null vector, other rows equal the text MLP output."""
    m = tiny(randomize_out=True)
    temb = torch.randn(4, TD)
    drop = torch.tensor([True, False, True, False])
    c = m.cond(temb, drop)
    assert c.shape == (4, HID)
    assert torch.allclose(c[0], m.null) and torch.allclose(c[2], m.null)
    assert torch.allclose(c[[1, 3]], m.text(temb[[1, 3]]))
    assert torch.allclose(m.cond(temb), m.text(temb))  # drop=None -> no dropout


def test_forward_c_equals_temb_path_and_text_matters():
    """Passing precomputed c == cond(temb) gives the same output; a different caption changes the output."""
    m = tiny(randomize_out=True)
    x, t, temb = torch.randn(2, TOK, CH), torch.rand(2), torch.randn(2, TD)
    with torch.no_grad():
        v1 = m(x, t, temb=temb)
        v2 = m(x, t, c=m.cond(temb))
        v3 = m(x, t, temb=temb + 1.0)
        vd = m(x, t, temb=temb, drop=torch.tensor([True, True]))
        vd2 = m(x, t, temb=temb + 1.0, drop=torch.tensor([True, True]))
    assert torch.allclose(v1, v2)
    assert not torch.allclose(v1, v3)
    assert torch.allclose(vd, vd2)  # with all captions dropped the text no longer matters


def test_norm_denorm_inverse():
    """norm and denorm are inverses for non-trivial mu / sd buffers."""
    m = tiny()
    m.mu.copy_(torch.randn(CH)); m.sd.copy_(torch.rand(CH) + 0.5)
    z = torch.randn(2, TOK, CH)
    assert torch.allclose(m.denorm(m.norm(z)), z, atol=1e-6)
    assert torch.allclose(m.norm(m.denorm(z)), z, atol=1e-6)
    assert torch.allclose(m.norm(m.mu.expand(1, TOK, CH)), torch.zeros(1, TOK, CH))


def test_state_dict_has_stats_not_pos():
    """mu / sd are saved in the state dict; the fixed pos embedding is not."""
    sd = tiny().state_dict()
    assert "mu" in sd and "sd" in sd and "pos" not in sd


def test_fm_loss_finite_scalar_and_backprop():
    """fm_loss returns a finite scalar and gives gradients to the output layer."""
    m = tiny().train()
    torch.manual_seed(1)
    loss = fm_loss(m, torch.randn(4, TOK, CH), torch.randn(4, TD), torch.tensor([False, True, False, False]))
    assert loss.dim() == 0 and torch.isfinite(loss)
    loss.backward()
    assert m.out.weight.grad is not None and m.out.weight.grad.abs().sum() > 0


def test_fm_loss_at_init_equals_target_energy():
    """With v = 0 at init, fm_loss = mean((eps - x0)^2), i.e. ~2 for unit-Gaussian x0 and eps."""
    m = tiny()
    torch.manual_seed(2)
    loss = fm_loss(m, torch.randn(8, TOK, CH), torch.randn(8, TD), torch.zeros(8, dtype=torch.bool))
    assert loss.item() == pytest.approx(2.0, rel=0.15)


@pytest.mark.parametrize("cfg", [1.0, 3.0])
def test_sample_shape_and_finite(cfg):
    """sample() with steps=2 returns a finite [B, tokens, chans] latent, with and without CFG."""
    m = tiny(randomize_out=True)
    torch.manual_seed(3)
    x = sample(m, torch.randn(2, TD), steps=2, cfg=cfg)
    assert x.shape == (2, TOK, CH) and torch.isfinite(x).all()


def test_sample_zero_velocity_returns_noise():
    """With v = 0 (fresh model) the Euler sampler leaves the given start noise unchanged."""
    m = tiny()
    noise = torch.randn(2, TOK, CH)
    assert torch.allclose(sample(m, torch.randn(2, TD), steps=3, cfg=3.0, noise=noise), noise)


def test_sample_cfg1_single_forward_and_cfg0_is_unconditional():
    """cfg=1 makes one forward per step (batch B); cfg=0 reduces to the pure unconditional (null) prediction."""
    m = tiny(randomize_out=True)
    calls = []
    h = m.register_forward_hook(lambda mod, inp, out: calls.append(inp[0].shape[0]))
    noise, temb = torch.randn(2, TOK, CH), torch.randn(2, TD)
    sample(m, temb, steps=2, cfg=1.0, noise=noise)
    assert calls == [2, 2]
    calls.clear()
    x0 = sample(m, temb, steps=2, cfg=0.0, noise=noise)
    assert calls == [4, 4]  # cond + uncond batched together
    h.remove()
    # cfg = 0 -> v = vu (null conditioning only), so the result must not depend on the caption
    x1 = sample(m, temb + 5.0, steps=2, cfg=0.0, noise=noise)
    assert torch.allclose(x0, x1, atol=1e-5)
