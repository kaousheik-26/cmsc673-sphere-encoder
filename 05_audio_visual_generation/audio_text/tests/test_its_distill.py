"""Unit tests for its_distill.py: canvas tiling, 2-D position grid, CanvasDiT (tiny config) and the frozen-SE2
encode / decode wrappers (with a fake SE2 object; the real SE2 and text models are never loaded).

Usage: python -m pytest tests/test_its_distill.py -q   (from audio_text/)
"""
import types

import pytest
import torch

import its_distill as D

pytestmark = pytest.mark.filterwarnings("ignore:User provided device_type of 'cuda'")


@pytest.fixture
def canvas():
    torch.manual_seed(0)
    return torch.rand(2, 256, 1024)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return D.CanvasDiT(hidden=32, depth=1, heads=2).eval()


# ---------------------------------------------------------------- tiles / untile
def test_tiles_shape(canvas):
    """tiles(): [B, 256, 1024] -> [4B, 3, 256, 256]."""
    assert D.tiles(canvas).shape == (8, 3, 256, 256)


def test_tiles_order_left_to_right(canvas):
    """Tile index is fastest: tile 4b+k is columns 256k..256k+255 of canvas b."""
    t = D.tiles(canvas)
    for b in range(2):
        for k in range(4):
            assert torch.equal(t[4 * b + k, 0], canvas[b, :, 256 * k:256 * (k + 1)])


def test_tiles_grey_copied_to_rgb(canvas):
    """All 3 channels of a tile are the same grey values."""
    t = D.tiles(canvas)
    assert torch.equal(t[:, 0], t[:, 1]) and torch.equal(t[:, 1], t[:, 2])


def test_untile_inverts_tiles(canvas):
    """untile(tiles(c)) == c."""
    assert torch.allclose(D.untile(D.tiles(canvas)), canvas)


def test_untile_averages_rgb():
    """untile() turns RGB tiles into grey by the channel mean."""
    t = torch.zeros(4, 3, 256, 256); t[:, 0] = 0.3; t[:, 1] = 0.6; t[:, 2] = 0.9
    out = D.untile(t)
    assert out.shape == (1, 256, 1024) and torch.allclose(out, torch.full_like(out, 0.6))


# ---------------------------------------------------------------- pos_grid
@pytest.mark.parametrize("h,w,dim", [(16, 64, 32), (4, 8, 16), (2, 2, 8)])
def test_pos_grid_shape(h, w, dim):
    """pos_grid(h, w, dim) is [1, h*w, dim]."""
    assert D.pos_grid(h, w, dim).shape == (1, h * w, dim)


def test_pos_grid_row_major_values():
    """Token (y, x) row-major: first quarter is sin(x * om) with om[0] = 1, third quarter sin(y * om)."""
    g = D.pos_grid(3, 5, 8)[0]  # dim/4 = 2 frequencies
    y, x = 2, 4
    tok = g[y * 5 + x]
    assert torch.isclose(tok[0], torch.sin(torch.tensor(float(x))))
    assert torch.isclose(tok[2], torch.cos(torch.tensor(float(x))))
    assert torch.isclose(tok[4], torch.sin(torch.tensor(float(y))))
    assert torch.isclose(tok[6], torch.cos(torch.tensor(float(y))))


def test_pos_grid_origin():
    """At (0, 0) all sin terms are 0 and all cos terms 1."""
    tok = D.pos_grid(4, 4, 16)[0, 0]
    assert torch.allclose(tok, torch.tensor([0.] * 4 + [1.] * 4 + [0.] * 4 + [1.] * 4))


# ---------------------------------------------------------------- CanvasDiT
def test_canvasdit_tile_major_positions(tiny):
    """CanvasDiT.pos is the 16 x 64 canvas grid reordered tile-major: token (tile j, row r, col c) = canvas (r, 16j + c)."""
    g = D.pos_grid(16, 64, 32)[0]
    pos = tiny.pos[0]
    assert pos.shape == (1024, 32)
    for j, r, c in [(0, 0, 0), (1, 0, 0), (2, 5, 7), (3, 15, 15)]:
        assert torch.allclose(pos[j * 256 + r * 16 + c], g[r * 64 + 16 * j + c])


def test_canvasdit_forward_shape(tiny):
    """Forward on [B, 1024, 384] with a 1024-d condition returns [B, 1024, 384] (zero-init output -> zeros)."""
    torch.manual_seed(1)
    x = torch.randn(2, 1024, 384); t = torch.rand(2)
    c = tiny.make_cond(torch.randn(2, 512), torch.randn(2, 512))
    with torch.no_grad():
        v = tiny(x, t, temb=c)
    assert v.shape == (2, 1024, 384)
    assert torch.count_nonzero(v) == 0


def test_canvasdit_text_dim_1024(tiny):
    """The DiT text MLP takes 1024 inputs (CLAP 512 + CLIP 512); nulls are 512-d each."""
    assert tiny.text[0].in_features == 1024
    assert tiny.null_a.shape == (512,) and tiny.null_i.shape == (512,)


def test_make_cond_no_drop_is_concat(tiny):
    """make_cond(ea, ei) without drop masks is cat([ea, ei], -1)."""
    ea, ei = torch.randn(3, 512), torch.randn(3, 512)
    assert torch.equal(tiny.make_cond(ea, ei), torch.cat([ea, ei], -1))


@pytest.mark.parametrize("da,di", [([True, False], [False, True]), ([True, True], [True, True]), ([False, False], [False, False])])
def test_make_cond_drop_masks(tiny, da, di):
    """Rows with drop_a / drop_i True get null_a / null_i in that half; other rows keep their embedding."""
    m = D.CanvasDiT(hidden=32, depth=1, heads=2)
    with torch.no_grad():
        m.null_a.fill_(7.0); m.null_i.fill_(-7.0)
    ea, ei = torch.randn(2, 512), torch.randn(2, 512)
    out = m.make_cond(ea, ei, torch.tensor(da), torch.tensor(di))
    for b in range(2):
        assert torch.equal(out[b, :512], torch.full((512,), 7.0) if da[b] else ea[b])
        assert torch.equal(out[b, 512:], torch.full((512,), -7.0) if di[b] else ei[b])


# ---------------------------------------------------------------- enc / dec with a fake SE2
def _fake_se2():
    """Minimal stand-in for a TextSE2: g1.encoder/decoder/f/_dec_angle/num_classes and tc.null."""
    calls = {}

    def encoder(x, y):
        calls["enc_x"], calls["enc_y"] = x, y
        return x.mean((1, 2, 3))[:, None, None].expand(-1, 256, 384) * 1.0

    def decoder(z, y, alpha=None, cond_embed=None):
        calls["dec_y"], calls["alpha"], calls["cond"] = y, alpha, cond_embed
        return torch.full((z.shape[0], 3, 256, 256), 3.0)  # out of range on purpose: dec() must clamp

    g1 = types.SimpleNamespace(num_classes=1000, encoder=encoder, decoder=decoder, f=lambda z: z * 2,
                               _dec_angle=lambda B, ang, dev: torch.full((B,), ang))
    return types.SimpleNamespace(g1=g1, tc=types.SimpleNamespace(null=torch.ones(8))), calls


def test_enc_null_class_and_range():
    """enc(): maps [0, 1] input to [-1, 1], uses the null class id, applies g1.f, returns [B, 256, 384]."""
    m, calls = _fake_se2()
    x = torch.full((2, 3, 256, 256), 0.75)
    z = D.enc(m, x)
    assert z.shape == (2, 256, 384)
    assert torch.allclose(calls["enc_x"], torch.full_like(x, 0.5))
    assert torch.equal(calls["enc_y"], torch.full((2,), 1000))
    assert torch.allclose(z, torch.full_like(z, 1.0))  # f doubles the 0.5 mean


def test_dec_clamps_and_uses_null_caption():
    """dec(): angle 0, null class, null caption [B, 1, D]; output mapped to [0, 1] and clamped."""
    m, calls = _fake_se2()
    x = D.dec(m, torch.zeros(3, 256, 384))
    assert x.shape == (3, 3, 256, 256) and x.max() == 1.0
    assert torch.equal(calls["dec_y"], torch.full((3,), 1000))
    assert torch.equal(calls["alpha"], torch.zeros(3))
    assert calls["cond"].shape == (3, 1, 8)
